// 阶段四 · 力矩接口下的阻抗控制（恒力跟踪 5 N）。
//
// 场景：scenes/panda_pin_plate_torque.xml（臂关节力矩电机 + 真实摩擦 + mocap 平板 + 球形销尖）。
// 控制律（文档）：
//   e = [p_d - p; rotvec(R_d R^T)]
//   w_cmd = K * e + D * (v_d - v_T)
//   tau_cmd = J_T^T * w_cmd + h_hat(q, qd)
// 其中 h_hat 为速度相关偏置项：用阶段三辨识的 77 参数刚体模型（qacc=0 回归得 C(q,qd)qd+g(q)）
// 加辨识摩擦模型（库仑+黏性），不读取仿真真实参数。
// 为跟踪 5 N 恒力，期望轨迹在接触法向压入 F_d/K 的偏置：p_d = p_nom - (F_d/K) * n_up。
// 实验：flat / slope / undulation 三种地形，先下降接触并稳定，再切向沿 +y 走 40 mm 直线。
// 另做偏置补偿核对：对比辨识重力模型与 MuJoCo qfrc_bias，并验证自由空间保持漂移。
//
// 运行：build\bin\panda_impedance_contact.exe
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/console.h"
#include "control/contact.h"
#include "control/dynamics.h"
#include "control/kinematics.h"
#include "simulation/scene.h"

namespace {

using panda::ArmVector;
using panda::ContactScenario;
using panda::ContactTerrain;
using panda::DynamicsModelInfo;
using panda::FrictionParams;
using panda::Jacobian;
using panda::Twist;

constexpr double kPi = 3.14159265358979323846;
constexpr double kTargetForce = 5.0;
constexpr double kT = 6.7;

std::string fix(double v, int prec)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

struct ImpGains {
    double kp = 400.0;  // N/m
    double dp = 80.0;   // N·s/m
    double kr = 10.0;   // N·m/rad
    double dr = 0.5;    // N·m·s/rad
};

struct RunMetrics {
    double first_contact = -1.0;
    double peak_force = 0.0;
    double steady_mae = 0.0;
    double contact_loss = 0.0;
    double steady_mean = 0.0;
    double steady_min = 0.0;
    double steady_max = 0.0;
};

struct LogRow {
    double t = 0.0;
    double fn = 0.0;
    Eigen::Vector3d tip = Eigen::Vector3d::Zero();
    bool contact = false;
};

int phase_of(double t)
{
    if (t < 0.8) return 0;
    if (t < 2.0) return 1;
    if (t < 2.4) return 2;
    if (t < 6.4) return 3;
    return 4;
}

struct BiasCheck {
    double gravity_model_rms_nm = 0.0;
    double free_hold_drift_mm = 0.0;
    double free_hold_max_qd = 0.0;
    bool motors_direct_torque = false;
};

BiasCheck run_bias_check(panda::PandaScene& scene, mjData* scratch, const DynamicsModelInfo& info,
                         const Eigen::Matrix<double, panda::kDynParamDim, 1>& pi_dyn,
                         const FrictionParams& fp)
{
    const mjModel* m = scene.model;
    mjData* d = scene.data;
    BiasCheck out;
    // 1) 执行器核对：7 个臂执行器均为直接力矩电机（无内置位置/重力补偿）
    out.motors_direct_torque = true;
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const int aid = scene.arm_ctrl_adr[static_cast<size_t>(k)];
        if (m->actuator_biastype[aid] != mjBIAS_NONE) out.motors_direct_torque = false;
    }
    // 2) 辨识动力学模型重力项 vs MuJoCo qfrc_bias(q, qd=0)（仅评测核对，不用于控制）
    scene.reset();
    const ArmVector q = scene.arm_q();
    const ArmVector zero = ArmVector::Zero();
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        scratch->qpos[info.qpos_adr[i]] = q[i];
        scratch->qvel[info.dof_adr[i]] = 0.0;
    }
    mj_forward(m, scratch);
    const ArmVector g_model =
        panda::dynamics_regressor(m, scratch, info, zero, zero) * pi_dyn;
    double sq = 0.0;
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const double g_sim = scratch->qfrc_bias[info.dof_adr[static_cast<size_t>(k)]];
        const double e = g_model[k] - g_sim;
        sq += e * e;
    }
    out.gravity_model_rms_nm = std::sqrt(sq / panda::kNumArmJoints);

    // 3) 自由空间保持：只施加 h_hat，无任务力矩，观察销尖漂移
    scene.reset();
    mj_forward(m, d);
    const Eigen::Vector3d p0 =
        Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * scene.tool_site_id);
    const int ticks = static_cast<int>(std::lround(0.5 / scene.control_period));
    double max_drift = 0.0, max_qd = 0.0;
    for (int tick = 0; tick < ticks; ++tick) {
        mj_forward(m, d);
        const ArmVector qa = scene.arm_q();
        const ArmVector qda = scene.arm_qd();
        const ArmVector tau =
            panda::bias_hat(m, scratch, info, pi_dyn, fp, qa, qda);
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            const int aid = scene.arm_ctrl_adr[i];
            const double lim = 0.98 * m->actuator_forcerange[2 * aid + 1];
            d->ctrl[aid] = std::clamp(tau[k], -lim, lim);
        }
        scene.step(scene.substeps);
        const Eigen::Vector3d p =
            Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * scene.tool_site_id);
        max_drift = std::max(max_drift, (p - p0).norm());
        max_qd = std::max(max_qd, scene.arm_qd().cwiseAbs().maxCoeff());
    }
    out.free_hold_drift_mm = max_drift * 1000.0;
    out.free_hold_max_qd = max_qd;
    return out;
}

RunMetrics run_case(panda::PandaScene& scene, mjData* scratch, const DynamicsModelInfo& info,
                    const Eigen::Matrix<double, panda::kDynParamDim, 1>& pi_dyn,
                    const FrictionParams& fp, const ContactScenario& scenario, const ImpGains& g,
                    const Eigen::Vector3d& p_home, const Eigen::Matrix3d& R_home,
                    const std::filesystem::path& run_dir)
{
    const mjModel* m = scene.model;
    mjData* d = scene.data;
    const int site = scene.tool_site_id;
    const int pin_geom = mj_name2id(m, mjOBJ_GEOM, "pin_tip_sphere");
    if (pin_geom < 0) throw std::runtime_error("场景缺少 pin_tip_sphere 接触几何");

    scene.reset();
    panda::reset_plate_pose(m, d, scenario);
    mj_forward(m, d);

    const Eigen::Vector3d n_up = panda::terrain_normal(scenario);
    const Eigen::Matrix3d R_des = panda::terrain_tool_rotation(scenario, R_home);
    // 期望压入偏置：阻抗刚度 K 与平板接触等效刚度 K_c（静态压入标定约 2000 N/m）串联，
    // 稳态力 F ≈ K_eff * delta，K_eff = K*K_c/(K+K_c)，故 delta = F_d/K + F_d/K_c
    constexpr double kContactStiffness = 2000.0;
    const double delta = kTargetForce / g.kp + kTargetForce / kContactStiffness;

    panda::ContactTrajectoryConfig traj;
    traj.z_end = panda::terrain_contact_height(scenario);
    traj.z_mid = 0.335;
    traj.t_desc1 = 0.8;
    traj.t_desc2 = 2.0;
    traj.t_y_start = 2.4;
    traj.y_max = 0.04;
    traj.speed = 0.01;

    std::vector<LogRow> log;
    const int ticks = static_cast<int>(std::lround(kT / scene.control_period));
    log.reserve(static_cast<size_t>(ticks));

    for (int tick = 0; tick < ticks; ++tick) {
        const double t = tick * scene.control_period;
        const auto sample = panda::sample_tip_trajectory(t, p_home, traj);
        if (scenario.terrain == ContactTerrain::Undulation) {
            panda::update_plate_for_undulation(m, d, scenario, sample.y_nom);
        }
        mj_kinematics(m, d);  // 只刷新运动学，保留上一步接触力读数

        const Eigen::Vector3d p =
            Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * site);
        const Eigen::Matrix3d R =
            Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(d->site_xmat + 9 * site);
        const ArmVector q = scene.arm_q();
        const ArmVector qd = scene.arm_qd();
        const Jacobian J = panda::geometric_jacobian(scene);
        const Twist vT = J * qd;
        const double f_n = panda::contact_normal_force(m, d, pin_geom, n_up);

        const Eigen::Vector3d p_d = sample.p - delta * n_up;
        const Eigen::Vector3d ep = p_d - p;
        const Eigen::Vector3d er = panda::rotation_vector(R_des * R.transpose());
        Twist w;
        w.head<3>() = g.kp * ep + g.dp * (sample.v - vT.head<3>());
        w.tail<3>() = g.kr * er - g.dr * vT.tail<3>();

        ArmVector tau = J.transpose() * w + panda::bias_hat(m, scratch, info, pi_dyn, fp, q, qd);
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            const int aid = scene.arm_ctrl_adr[i];
            const double lim = 0.98 * m->actuator_forcerange[2 * aid + 1];
            tau[k] = std::clamp(tau[k], -lim, lim);
            d->ctrl[aid] = tau[k];
        }

        LogRow row;
        row.t = t;
        row.fn = f_n;
        row.tip = p;
        row.contact = f_n > 0.1;
        log.push_back(row);

        scene.step(scene.substeps);
    }

    RunMetrics met;
    double sum_err = 0.0, sum_f = 0.0;
    int n_steady = 0, n_lost = 0;
    double fmin = 1e9, fmax = -1e9;
    const double t_steady = traj.t_y_start + 0.5;
    for (const LogRow& r : log) {
        if (met.first_contact < 0.0 && r.fn > 0.1) met.first_contact = r.t;
        if (r.t >= 1.0) met.peak_force = std::max(met.peak_force, r.fn);
        if (r.t >= t_steady) {
            sum_err += std::abs(r.fn - kTargetForce);
            sum_f += r.fn;
            fmin = std::min(fmin, r.fn);
            fmax = std::max(fmax, r.fn);
            if (r.fn < 0.1) ++n_lost;
            ++n_steady;
        }
    }
    if (n_steady > 0) {
        met.steady_mae = sum_err / n_steady;
        met.steady_mean = sum_f / n_steady;
        met.steady_min = fmin;
        met.steady_max = fmax;
    }
    met.contact_loss = n_lost * scene.control_period;

    {
        std::ofstream out(run_dir / ("impedance_" + scenario.name() + ".csv"));
        out << "t_s,phase,force_n_n,f_des_n,force_err_n,tip_x_m,tip_y_m,tip_z_m,contact\n";
        out << std::fixed << std::setprecision(6);
        for (const LogRow& r : log) {
            out << r.t << "," << phase_of(r.t) << "," << r.fn << "," << kTargetForce << ","
                << (r.fn - kTargetForce) << "," << r.tip.x() << "," << r.tip.y() << "," << r.tip.z()
                << "," << (r.contact ? 1 : 0) << "\n";
        }
    }
    return met;
}

}  // namespace

int main()
{
    init_console_utf8();
    try {
        const std::filesystem::path pkg_root(PANDA_ASSEMBLY_ROOT);
        const std::filesystem::path phase3_dir = pkg_root / "runs" / "phase3";
        const std::filesystem::path run_dir = pkg_root / "runs" / "phase4" / "impedance_contact";
        std::filesystem::create_directories(run_dir);

        panda::PandaScene scene;
        scene.load("scenes/panda_pin_plate_torque.xml");
        const mjModel* m = scene.model;
        const DynamicsModelInfo info = panda::make_dynamics_model_info(m);

        Eigen::Matrix<double, panda::kDynParamDim, 1> pi_dyn;
        FrictionParams fp;
        if (!panda::load_dynamics_params_csv(
                (phase3_dir / "identify_dynamics" / "identified_dynamics.csv").string(), pi_dyn)) {
            throw std::runtime_error("找不到阶段三动态辨识参数，请先运行 panda_identify_dynamics");
        }
        if (!panda::load_friction_params_csv(
                (phase3_dir / "identify_friction" / "identified_friction.csv").string(), fp)) {
            throw std::runtime_error("找不到阶段三摩擦辨识参数，请先运行 panda_identify_friction");
        }
        mjData* scratch = mj_makeData(m);
        mj_resetDataKeyframe(m, scratch, 0);

        scene.reset();
        const Eigen::Vector3d p_home =
            Eigen::Map<const Eigen::Vector3d>(scene.data->site_xpos + 3 * scene.tool_site_id);
        const Eigen::Matrix3d R_home =
            Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
                scene.data->site_xmat + 9 * scene.tool_site_id);

        const BiasCheck bc = run_bias_check(scene, scratch, info, pi_dyn, fp);

        ImpGains gains;
        std::cout << "== 阶段四 · 力矩接口阻抗控制（恒力 5 N）==\n";
        std::cout << "场景: scenes/panda_pin_plate_torque.xml；h_hat 来自阶段三辨识动力学(77 参数)+摩擦\n";
        std::cout << "偏置核对: 臂执行器均为直接力矩电机=" << (bc.motors_direct_torque ? "是" : "否")
                  << "，辨识重力 vs MuJoCo qfrc_bias RMS=" << fix(bc.gravity_model_rms_nm, 5)
                  << " N·m，自由空间保持 0.5 s 销尖漂移=" << fix(bc.free_hold_drift_mm, 4)
                  << " mm（max|qd|=" << fix(bc.free_hold_max_qd, 4) << " rad/s）\n";
        std::cout << "阻抗增益: K=" << fix(gains.kp, 0) << " N/m, D=" << fix(gains.dp, 0)
                  << " N·s/m, K_r=" << fix(gains.kr, 0) << ", D_r=" << fix(gains.dr, 1)
                  << "；压入偏置 F_d/K + F_d/K_c="
                  << fix((kTargetForce / gains.kp + kTargetForce / 2000.0) * 1000.0, 1)
                  << " mm（K_c≈2000 N/m）\n\n";

        const std::array<ContactScenario, 3> scenarios{
            ContactScenario{ContactTerrain::Flat}, ContactScenario{ContactTerrain::Slope},
            ContactScenario{ContactTerrain::Undulation}};
        std::vector<RunMetrics> results;
        for (const ContactScenario& sc : scenarios) {
            const RunMetrics met =
                run_case(scene, scratch, info, pi_dyn, fp, sc, gains, p_home, R_home, run_dir);
            results.push_back(met);
            std::cout << "[" << std::setw(10) << sc.name() << "] 首次接触 "
                      << (met.first_contact >= 0 ? fix(met.first_contact, 3) + " s" : "未接触")
                      << "，冲击峰值 " << fix(met.peak_force, 2) << " N，稳态 MAE "
                      << fix(met.steady_mae, 3) << " N，稳态均值 " << fix(met.steady_mean, 2)
                      << " N，丢失接触 " << fix(met.contact_loss, 3) << " s\n";
        }

        {
            std::ofstream js(run_dir / "summary.json");
            js << "{\n";
            js << "  \"experiment\": \"torque_interface_impedance_control\",\n";
            js << "  \"scene\": \"scenes/panda_pin_plate_torque.xml\",\n";
            js << "  \"feedforward\": \"identified 77-param rigid-body bias (C*qd+g) + identified friction\",\n";
            js << "  \"target_force_n\": " << panda::json_num(kTargetForce) << ",\n";
            js << "  \"gains\": {\"K_p\": 400, \"D_p\": 80, \"K_r\": 10, \"D_r\": 0.5, "
                  "\"contact_stiffness_n_m\": 2000, \"normal_offset_m\": 0.015},\n";
            js << "  \"bias_check\": {\n";
            js << "    \"motors_direct_torque\": " << (bc.motors_direct_torque ? "true" : "false")
               << ",\n";
            js << "    \"gravity_model_rms_nm\": " << panda::json_num(bc.gravity_model_rms_nm)
               << ",\n";
            js << "    \"free_space_hold_drift_mm\": " << panda::json_num(bc.free_hold_drift_mm)
               << ",\n";
            js << "    \"free_space_hold_max_qd_rad_s\": " << panda::json_num(bc.free_hold_max_qd)
               << "\n  },\n";
            js << "  \"runs\": [\n";
            for (size_t i = 0; i < scenarios.size(); ++i) {
                const RunMetrics& mt = results[i];
                js << "    {\"name\": \"" << scenarios[i].name() << "\""
                   << ", \"first_contact_s\": " << panda::json_num(mt.first_contact)
                   << ", \"peak_force_n\": " << panda::json_num(mt.peak_force)
                   << ", \"steady_mae_n\": " << panda::json_num(mt.steady_mae)
                   << ", \"contact_loss_s\": " << panda::json_num(mt.contact_loss)
                   << ", \"steady_mean_n\": " << panda::json_num(mt.steady_mean)
                   << ", \"steady_min_n\": " << panda::json_num(mt.steady_min)
                   << ", \"steady_max_n\": " << panda::json_num(mt.steady_max) << "}"
                   << (i + 1 < scenarios.size() ? "," : "") << "\n";
            }
            js << "  ]\n}\n";
        }

        std::cout << "\n输出目录: " << run_dir.string() << "\n";
        const std::filesystem::path plotter =
            pkg_root / "Function" / "impedance_contact" / "plot_impedance.py";
        if (std::filesystem::exists(plotter)) {
            std::cout << std::flush;
            const std::string cmd = "py \"" + plotter.string() + "\" \"" + run_dir.string() + "\"";
            if (std::system(cmd.c_str()) != 0) {
                std::cout << "[warn] 自动绘图失败，可手动运行: py \"" << plotter.string() << "\"\n";
            }
        }

        mj_deleteData(scratch);

        const bool ok = results[0].steady_mae < 1.2 && results[1].steady_mae < 1.2 &&
                        results[2].steady_mae < 1.8 && results[0].peak_force < 12.0 &&
                        results[2].contact_loss < 0.2 && bc.motors_direct_torque &&
                        bc.free_hold_drift_mm < 2.0 && bc.gravity_model_rms_nm < 0.05;
        std::cout << (ok ? "\n[PASS] 力矩接口阻抗控制完成，恒力跟踪与偏置补偿核对达标\n"
                         : "\n[FAIL] 阻抗控制力跟踪或偏置核对未达标\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}

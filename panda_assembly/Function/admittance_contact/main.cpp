// 阶段四 · 位置接口下的导纳控制（恒力跟踪 5 N）。
//
// 场景：scenes/panda_pin_plate_pos.xml（位置伺服 + 真实关节摩擦 + mocap 平板 + 球形销尖接触头）。
// 控制结构：
//   - 内层位置伺服接收关节目标 q_cmd（由名义销尖轨迹 + 导纳位移修正经 IK 得到）；
//   - 外层导纳：M_d * s'' + D_d * s' + K_d * s = F_d - F_n，
//     s 为沿接触法向向下的压入修正量，F_n 为实测法向接触反力；
//     接触力偏大时 s 减小（抬离），偏小时 s 增大（压入），s 限幅 [s_min, s_max]；
//   - 位置伺服前馈：用阶段三辨识的重力（28 参数）与摩擦（7 组 fc/fv）经 qfrc_applied 补偿，
//     使位置接口在重力/摩擦下仍能准确跟踪（相当于带重力/摩擦前馈的位置伺服）。
// 实验：
//   flat / slope / undulation 三种地形（水平 / 3° 缓坡 / 1.5 mm 高度起伏），
//   先下降到名义高度并跟踪 5 N，再切向沿 +y 走 40 mm 直线；
//   另外在 flat 上对比 K_d = 200 N/m（弹簧项稳态误差）与 s_max = 1 mm（位移限幅导致失接触）。
// 指标：法向力曲线、接触冲击峰值、稳态平均绝对误差、丢失接触时长。
//
// 运行：build\bin\panda_admittance_contact.exe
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
#include "simulation/scene.h"

namespace {

using panda::ArmVector;
using panda::ContactScenario;
using panda::ContactTerrain;
using panda::DynamicsModelInfo;
using panda::FrictionParams;

constexpr double kPi = 3.14159265358979323846;
constexpr double kTargetForce = 5.0;   // N
constexpr double kForceRamp = 1.0;     // s
constexpr double kH0 = 0.002;          // 名义轨迹相对接触面的抬升 m
constexpr double kT = 6.7;             // 单次仿真总时长 s
constexpr double kYStart = 2.7;        // 切向运动开始时刻 s
constexpr double kSteadyMargin = 0.5;  // 稳态统计窗口相对切向开始的后移 s

std::string fix(double v, int prec)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

struct RunConfig {
    std::string name;
    ContactScenario scenario;
    double kd = 0.0;      // 导纳弹簧项 K_d N/m
    double smax = 0.008;  // 压入位移限幅 m
};

struct RunMetrics {
    double first_contact = -1.0;
    double peak_force = 0.0;
    double steady_mae = 0.0;
    double contact_loss = 0.0;
    double steady_mean = 0.0;
    double steady_min = 0.0;
    double steady_max = 0.0;
    double steady_s_mean_mm = 0.0;
};

struct LogRow {
    double t = 0.0;
    double fn = 0.0;
    double f_des = 0.0;
    double s = 0.0;
    double sd = 0.0;
    Eigen::Vector3d tip = Eigen::Vector3d::Zero();
    bool contact = false;
};

int phase_of(double t, double t_desc, double t_y_start)
{
    if (t < t_desc) return 0;
    if (t < t_desc + kForceRamp) return 1;
    if (t < t_y_start) return 2;
    if (t < t_y_start + 4.0) return 3;
    return 4;
}

RunMetrics run_case(panda::PandaScene& scene, mjData* grav_scratch, mjData* ik_scratch,
                    const DynamicsModelInfo& info, const Eigen::Matrix<double, 28, 1>& pi_g,
                    const FrictionParams& fp, const RunConfig& cfg,
                    const Eigen::Vector3d& p_home, const Eigen::Matrix3d& R_home,
                    const std::filesystem::path& run_dir)
{
    const mjModel* m = scene.model;
    mjData* d = scene.data;
    const int site = scene.tool_site_id;
    const int pin_geom = mj_name2id(m, mjOBJ_GEOM, "pin_tip_sphere");
    if (pin_geom < 0) throw std::runtime_error("场景缺少 pin_tip_sphere 接触几何");

    scene.reset();
    panda::reset_plate_pose(m, d, cfg.scenario);
    mj_forward(m, d);

    const Eigen::Vector3d n_up = panda::terrain_normal(cfg.scenario);
    const Eigen::Matrix3d R_des = panda::terrain_tool_rotation(cfg.scenario, R_home);
    panda::ContactTrajectoryConfig traj;
    traj.z_end = panda::terrain_contact_height(cfg.scenario) + kH0;
    traj.z_mid = traj.z_end;
    traj.t_desc1 = 1.2;
    traj.t_desc2 = 1.2;  // 单段余弦下降
    traj.t_y_start = kYStart;
    traj.y_max = 0.04;
    traj.speed = 0.01;
    const double t_desc = traj.t_desc1;

    constexpr double kMd = 1.5;
    constexpr double kDd = 150.0;
    constexpr double kSmin = -0.003;

    ArmVector q_cmd = scene.home_q;
    double s = 0.0, sd = 0.0;
    std::vector<LogRow> log;
    const int ticks = static_cast<int>(std::lround(kT / scene.control_period));
    log.reserve(static_cast<size_t>(ticks));

    for (int tick = 0; tick < ticks; ++tick) {
        const double t = tick * scene.control_period;
        const auto sample = panda::sample_tip_trajectory(t, p_home, traj);
        if (cfg.scenario.terrain == ContactTerrain::Undulation) {
            panda::update_plate_for_undulation(m, d, cfg.scenario, sample.y_nom);
        }

        double f_n = panda::contact_normal_force(m, d, pin_geom, n_up);
        const double f_des = (t < t_desc)
                                 ? 0.0
                                 : (t < t_desc + kForceRamp
                                        ? kTargetForce * 0.5 *
                                              (1.0 - std::cos(kPi * (t - t_desc) / kForceRamp))
                                        : kTargetForce);
        if (t >= t_desc) {
            const double a_s = (f_des - f_n - kDd * sd - cfg.kd * s) / kMd;
            sd += a_s * scene.control_period;
            s += sd * scene.control_period;
            if (s > cfg.smax) {
                s = cfg.smax;
                if (sd > 0.0) sd = 0.0;
            }
            if (s < kSmin) {
                s = kSmin;
                if (sd < 0.0) sd = 0.0;
            }
        }

        const Eigen::Vector3d p_cmd = sample.p - s * n_up;
        q_cmd = panda::solve_tool_ik(m, ik_scratch, scene.arm_qpos_adr, scene.arm_dof_adr, site,
                                     p_cmd, R_des, q_cmd, scene.arm_q_min, scene.arm_q_max, 3,
                                     0.05);
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            d->ctrl[scene.arm_ctrl_adr[i]] = q_cmd[k];
        }

        // 位置接口前馈：辨识重力 + 辨识摩擦（经 qfrc_applied 施加）
        const ArmVector q_act = scene.arm_q();
        const ArmVector qd_act = scene.arm_qd();
        const ArmVector tau_ff = panda::gravity_hat(m, grav_scratch, info, pi_g, q_act) +
                                 panda::friction_compensation(fp, qd_act);
        for (int i = 0; i < m->nv; ++i) d->qfrc_applied[i] = 0.0;
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            d->qfrc_applied[scene.arm_dof_adr[i]] = tau_ff[k];
        }

        LogRow row;
        row.t = t;
        row.fn = f_n;
        row.f_des = f_des;
        row.s = s;
        row.sd = sd;
        row.tip = Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * site);
        row.contact = f_n > 0.1;
        log.push_back(row);

        scene.step(scene.substeps);
    }

    // 指标
    RunMetrics met;
    double sum_err = 0.0, sum_f = 0.0, sum_s = 0.0;
    int n_steady = 0, n_lost = 0;
    double fmin = 1e9, fmax = -1e9;
    const double t_steady = kYStart + kSteadyMargin;
    for (const LogRow& r : log) {
        if (met.first_contact < 0.0 && r.fn > 0.1) met.first_contact = r.t;
        if (r.t >= t_desc) met.peak_force = std::max(met.peak_force, r.fn);
        if (r.t >= t_steady) {
            sum_err += std::abs(r.fn - kTargetForce);
            sum_f += r.fn;
            sum_s += r.s;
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
        met.steady_s_mean_mm = sum_s / n_steady * 1000.0;
    }
    met.contact_loss = n_lost * scene.control_period;

    // 时序 CSV
    {
        std::ofstream out(run_dir / ("admittance_" + cfg.name + ".csv"));
        out << "t_s,phase,force_n_n,f_des_n,force_err_n,s_m,s_dot_m_s,tip_x_m,tip_y_m,tip_z_m,"
               "contact\n";
        out << std::fixed << std::setprecision(6);
        for (const LogRow& r : log) {
            out << r.t << "," << phase_of(r.t, t_desc, kYStart) << "," << r.fn << "," << r.f_des
                << "," << (r.fn - r.f_des) << "," << r.s << "," << r.sd << "," << r.tip.x() << ","
                << r.tip.y() << "," << r.tip.z() << "," << (r.contact ? 1 : 0) << "\n";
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
        const std::filesystem::path run_dir = pkg_root / "runs" / "phase4" / "admittance_contact";
        std::filesystem::create_directories(run_dir);

        panda::PandaScene scene;
        scene.load("scenes/panda_pin_plate_pos.xml");
        const mjModel* m = scene.model;

        const DynamicsModelInfo info = panda::make_dynamics_model_info(m);
        Eigen::Matrix<double, panda::kGravityParamDim, 1> pi_g;
        FrictionParams fp;
        if (!panda::load_gravity_params_csv(
                (phase3_dir / "identify_gravity" / "gravity_params.csv").string(), pi_g)) {
            throw std::runtime_error("找不到阶段三重力辨识参数，请先运行 panda_identify_gravity");
        }
        if (!panda::load_friction_params_csv(
                (phase3_dir / "identify_friction" / "identified_friction.csv").string(), fp)) {
            throw std::runtime_error("找不到阶段三摩擦辨识参数，请先运行 panda_identify_friction");
        }
        mjData* grav_scratch = mj_makeData(m);
        mjData* ik_scratch = mj_makeData(m);
        mj_resetDataKeyframe(m, grav_scratch, 0);
        mj_resetDataKeyframe(m, ik_scratch, 0);

        scene.reset();
        const Eigen::Vector3d p_home =
            Eigen::Map<const Eigen::Vector3d>(scene.data->site_xpos + 3 * scene.tool_site_id);
        const Eigen::Matrix3d R_home =
            Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
                scene.data->site_xmat + 9 * scene.tool_site_id);

        std::cout << "== 阶段四 · 位置接口导纳控制（恒力 5 N）==\n";
        std::cout << "场景: scenes/panda_pin_plate_pos.xml，前馈使用阶段三辨识重力/摩擦参数\n";
        std::cout << "导纳: M_d=1.5 kg, D_d=150 N·s/m, 目标力 " << fix(kTargetForce, 1)
                  << " N，位移限幅默认 ±8/-3 mm\n\n";

        std::vector<RunConfig> configs;
        configs.push_back({"flat", ContactScenario{ContactTerrain::Flat}, 0.0, 0.008});
        configs.push_back({"slope", ContactScenario{ContactTerrain::Slope}, 0.0, 0.008});
        configs.push_back({"undulation", ContactScenario{ContactTerrain::Undulation}, 0.0, 0.008});
        configs.push_back({"flat_spring", ContactScenario{ContactTerrain::Flat}, 200.0, 0.008});
        configs.push_back({"flat_clamp", ContactScenario{ContactTerrain::Flat}, 0.0, 0.001});

        struct RunOut {
            RunConfig cfg;
            RunMetrics met;
        };
        std::vector<RunOut> results;
        for (const RunConfig& cfg : configs) {
            const RunMetrics met =
                run_case(scene, grav_scratch, ik_scratch, info, pi_g, fp, cfg, p_home, R_home,
                         run_dir);
            results.push_back({cfg, met});
            std::cout << "[" << std::setw(13) << cfg.name << "] 首次接触 "
                      << (met.first_contact >= 0 ? fix(met.first_contact, 3) + " s" : "未接触")
                      << "，冲击峰值 " << fix(met.peak_force, 2) << " N，稳态 MAE "
                      << fix(met.steady_mae, 3) << " N，稳态均值 " << fix(met.steady_mean, 2)
                      << " N，丢失接触 " << fix(met.contact_loss, 3) << " s\n";
        }

        const RunMetrics& base = results[0].met;
        const RunMetrics& spring = results[3].met;
        const RunMetrics& clamp = results[4].met;

        {
            std::ofstream js(run_dir / "summary.json");
            js << "{\n";
            js << "  \"experiment\": \"position_interface_admittance_control\",\n";
            js << "  \"scene\": \"scenes/panda_pin_plate_pos.xml\",\n";
            js << "  \"feedforward\": \"identified gravity (28 params) + identified friction via qfrc_applied\",\n";
            js << "  \"target_force_n\": " << panda::json_num(kTargetForce) << ",\n";
            js << "  \"gains\": {\"M_d\": 1.5, \"D_d\": 150.0, \"s_min_m\": -0.003, \"h0_m\": 0.002, "
                  "\"force_ramp_s\": 1.0},\n";
            js << "  \"runs\": [\n";
            for (size_t i = 0; i < results.size(); ++i) {
                const RunConfig& c = results[i].cfg;
                const RunMetrics& mt = results[i].met;
                js << "    {\"name\": \"" << c.name << "\", \"terrain\": \"" << c.scenario.name()
                   << "\", \"kd_n_m\": " << panda::json_num(c.kd)
                   << ", \"s_max_m\": " << panda::json_num(c.smax)
                   << ", \"first_contact_s\": " << panda::json_num(mt.first_contact)
                   << ", \"peak_force_n\": " << panda::json_num(mt.peak_force)
                   << ", \"steady_mae_n\": " << panda::json_num(mt.steady_mae)
                   << ", \"contact_loss_s\": " << panda::json_num(mt.contact_loss)
                   << ", \"steady_mean_n\": " << panda::json_num(mt.steady_mean)
                   << ", \"steady_min_n\": " << panda::json_num(mt.steady_min)
                   << ", \"steady_max_n\": " << panda::json_num(mt.steady_max)
                   << ", \"steady_s_mean_mm\": " << panda::json_num(mt.steady_s_mean_mm) << "}"
                   << (i + 1 < results.size() ? "," : "") << "\n";
            }
            js << "  ],\n";
            js << "  \"checks\": {\n";
            js << "    \"baseline_flat_mae_n\": " << panda::json_num(base.steady_mae) << ",\n";
            js << "    \"spring_flat_mae_n\": " << panda::json_num(spring.steady_mae) << ",\n";
            js << "    \"spring_flat_mean_n\": " << panda::json_num(spring.steady_mean) << ",\n";
            js << "    \"clamp_flat_peak_force_n\": " << panda::json_num(clamp.peak_force) << ",\n";
            js << "    \"clamp_flat_contact_loss_s\": " << panda::json_num(clamp.contact_loss) << "\n";
            js << "  }\n}\n";
        }

        std::cout << "\n输出目录: " << run_dir.string() << "\n";
        const std::filesystem::path plotter =
            pkg_root / "Function" / "admittance_contact" / "plot_admittance.py";
        if (std::filesystem::exists(plotter)) {
            std::cout << std::flush;
            const std::string cmd = "py \"" + plotter.string() + "\" \"" + run_dir.string() + "\"";
            if (std::system(cmd.c_str()) != 0) {
                std::cout << "[warn] 自动绘图失败，可手动运行: py \"" << plotter.string() << "\"\n";
            }
        }

        mj_deleteData(grav_scratch);
        mj_deleteData(ik_scratch);

        const bool ok = base.steady_mae < 0.6 && results[1].met.steady_mae < 0.6 &&
                        results[2].met.steady_mae < 0.8 && base.peak_force < 10.0 &&
                        base.contact_loss < 0.15 && spring.steady_mean < 4.8 &&
                        spring.steady_mae > base.steady_mae && clamp.peak_force < 0.5 &&
                        clamp.contact_loss > 2.0;
        std::cout << (ok ? "\n[PASS] 位置接口导纳控制完成，恒力跟踪与弹簧/限幅对比符合预期\n"
                         : "\n[FAIL] 导纳控制力跟踪或对比检查未达标\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}

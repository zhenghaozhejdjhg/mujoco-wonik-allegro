// 阶段二 · 冗余逆解与约束对比（第 2～3 周）。
//
// 在相同初始姿态、目标轨迹、控制周期（2 ms）与任务行归一化尺度下，比较五种速度级逆解：
//   COD 最小范数最小二乘 / 固定阻尼 DLS / 自适应 DLS / 零空间控制 / 带约束速度级 QP
// 四类测试场景：正常姿态、逐渐伸直（近奇异）、接近关节限位、短时不可达目标。
//
// 输出（panda_assembly/runs/phase2/compare_solvers/）：
//   trials.csv              每个 场景×方法 的汇总指标
//   logs/<场景>__<方法>.csv 逐控制周期记录
//   summary.json            配置、场景与全部指标
//   *.png                   由同目录 plot_compare.py（Matplotlib）绘制
//
// 运行：
//     build\bin\panda_compare_solvers.exe
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/console.h"
#include "control/ik_solvers.h"
#include "control/kinematics.h"
#include "control/scenarios.h"
#include "simulation/scene.h"

namespace {

using panda::ArmVector;
using panda::Jacobian;
using panda::PandaScene;
using panda::PoseError;
using panda::Scenario;
using panda::SolverConfig;
using panda::SolverOutput;
using panda::SolverStatus;
using panda::ToolPose;
using panda::Twist;

constexpr double kPi = 3.14159265358979323846;
constexpr double kKpPos = 40.0;  // 外环位置反馈增益 1/s（与阶段一一致）
constexpr double kKpRot = 20.0;  // 外环姿态反馈增益 1/s（与阶段一一致）

enum class Method { Cod, Dls, AdaptiveDls, Nullspace, Qp };

struct MethodInfo {
    Method method;
    std::string name;
    std::string label;
};

const std::array<MethodInfo, 5> kMethods{{
    {Method::Cod, "cod", "COD"},
    {Method::Dls, "dls", "DLS"},
    {Method::AdaptiveDls, "adaptive_dls", "Adaptive DLS"},
    {Method::Nullspace, "nullspace", "Null-space"},
    {Method::Qp, "qp", "QP"},
}};

void reset_to_state(PandaScene& scene, const ArmVector& q)
{
    scene.reset();
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        scene.data->qpos[scene.arm_qpos_adr[i]] = q[k];
        scene.data->qvel[scene.arm_dof_adr[i]] = 0.0;
        scene.data->ctrl[scene.arm_ctrl_adr[i]] = q[k];
    }
    mj_forward(scene.model, scene.data);
}

SolverOutput run_solver(Method method, const Jacobian& J, const Twist& twist,
                        const ArmVector& q, const ArmVector& q_min, const ArmVector& q_max,
                        const ArmVector& x_prev, double dt, const SolverConfig& cfg)
{
    switch (method) {
        case Method::Cod:
            return panda::solve_cod(J, twist, cfg);
        case Method::Dls:
            return panda::solve_dls(J, twist, cfg);
        case Method::AdaptiveDls:
            return panda::solve_adaptive_dls(J, twist, cfg);
        case Method::Nullspace:
            return panda::solve_nullspace(J, twist, q, q_min, q_max, cfg);
        case Method::Qp:
            return panda::solve_qp(J, twist, q, q_min, q_max, x_prev, dt, cfg);
    }
    return SolverOutput{};
}

struct TrialMetrics {
    std::string scenario;
    std::string method;
    std::string description;
    int control_cycles = 0;
    int recorded_samples = 0;
    double duration_s = 0.0;
    double rms_pos_err_mm = 0.0;
    double max_pos_err_mm = 0.0;
    double rms_ori_err_deg = 0.0;
    double max_ori_err_deg = 0.0;
    double peak_abs_dq_rad_s = 0.0;
    double peak_abs_qd_rad_s = 0.0;
    std::array<double, panda::kNumArmJoints> peak_abs_dq_per_joint{};
    double min_sigma = 0.0;
    double min_cmd_limit_margin_rad = 0.0;
    double min_meas_limit_margin_rad = 0.0;
    int cmd_limit_violation_cycles = 0;
    int meas_limit_violation_cycles = 0;
    int cmd_vel_violation_cycles = 0;
    int cmd_accel_violation_cycles = 0;
    double peak_accel_rad_s2 = 0.0;
    double mean_solver_us = 0.0;
    double max_solver_us = 0.0;
    double mean_iterations = 0.0;
    int failed = 0;
    std::string failure_reason;
    int failure_cycle = -1;
};

void write_log_row(std::ofstream& out, double t, double pos_mm, double ori_deg, double sigma,
                   const SolverOutput& sol, const ArmVector& qd, const ArmVector& q_ref,
                   double cmd_margin, double accel, int status)
{
    out << t << "," << pos_mm << "," << ori_deg << "," << sigma << "," << sol.damping_used << ","
        << sol.solve_time_us << "," << sol.iterations << ",";
    for (int i = 0; i < panda::kNumArmJoints; ++i) out << sol.dq[i] << ",";
    for (int i = 0; i < panda::kNumArmJoints; ++i) out << qd[i] << ",";
    for (int i = 0; i < panda::kNumArmJoints; ++i) out << q_ref[i] << ",";
    out << cmd_margin << "," << accel << "," << status << "\n";
}

TrialMetrics run_trial(PandaScene& scene, const Scenario& sc, const MethodInfo& mi,
                       const SolverConfig& cfg, const std::filesystem::path& log_dir)
{
    TrialMetrics tm;
    tm.scenario = sc.name;
    tm.method = mi.name;
    tm.description = sc.description;
    tm.duration_s = sc.duration;
    tm.peak_abs_dq_per_joint.fill(0.0);

    reset_to_state(scene, sc.q_start);
    const double dt = scene.control_period;
    const int n_cycles = static_cast<int>(std::lround(sc.duration / dt));
    tm.control_cycles = n_cycles + 1;

    std::ofstream log_out(log_dir / (sc.name + "__" + mi.name + ".csv"));
    log_out << "t_s,pos_err_mm,ori_err_deg,sigma_min,damping_used,solver_us,iterations,"
               "dq_j1,dq_j2,dq_j3,dq_j4,dq_j5,dq_j6,dq_j7,"
               "qd_j1,qd_j2,qd_j3,qd_j4,qd_j5,qd_j6,qd_j7,"
               "q_ref_j1,q_ref_j2,q_ref_j3,q_ref_j4,q_ref_j5,q_ref_j6,q_ref_j7,"
               "cmd_min_margin_rad,accel_rad_s2,status\n";
    log_out << std::fixed << std::setprecision(8);

    ArmVector q_ref = sc.q_start;
    ArmVector x_prev = ArmVector::Zero();

    double sum_pos2 = 0.0, sum_ori2 = 0.0, sum_solver_us = 0.0, sum_iter = 0.0;
    double min_sigma = 1e30, min_cmd_margin = 1e30, min_meas_margin = 1e30;

    for (int k = 0; k <= n_cycles; ++k) {
        const double t = k * dt;

        Eigen::Vector3d p_des, v_des, w_des;
        Eigen::Matrix3d R_des;
        sc.eval(t, p_des, v_des, R_des, w_des);

        const ToolPose cur = scene.tool_pose();
        const PoseError err = panda::pose_error(p_des, R_des, cur.p, cur.R);

        Twist twist;
        twist.head<3>() = v_des + kKpPos * err.pos;
        twist.tail<3>() = w_des + kKpRot * err.rot;

        const Jacobian J = panda::geometric_jacobian(scene);
        const ArmVector q = scene.arm_q();
        const ArmVector qd = scene.arm_qd();

        // QP 的位置预测约束作用在当前下发位置目标 q_ref 上（保证指令不越限）；
        // 零空间次要任务使用实测关节角 q。
        const ArmVector q_for_solver = (mi.method == Method::Qp) ? q_ref : q;
        const SolverOutput sol =
            run_solver(mi.method, J, twist, q_for_solver, scene.arm_q_min, scene.arm_q_max,
                       x_prev, dt, cfg);
        const double sigma = panda::min_singular_value(J, cfg);

        const double pos_mm = err.pos.norm() * 1000.0;
        const double ori_deg = err.rot.norm() * 180.0 / kPi;
        sum_pos2 += pos_mm * pos_mm;
        sum_ori2 += ori_deg * ori_deg;
        tm.max_pos_err_mm = std::max(tm.max_pos_err_mm, pos_mm);
        tm.max_ori_err_deg = std::max(tm.max_ori_err_deg, ori_deg);
        min_sigma = std::min(min_sigma, sigma);
        tm.max_solver_us = std::max(tm.max_solver_us, sol.solve_time_us);
        sum_solver_us += sol.solve_time_us;
        sum_iter += static_cast<double>(sol.iterations);
        ++tm.recorded_samples;

        if (sol.status != SolverStatus::Ok) {
            tm.failed = 1;
            tm.failure_reason = panda::status_name(sol.status);
            tm.failure_cycle = k;
            write_log_row(log_out, t, pos_mm, ori_deg, sigma, sol, qd, q_ref, 0.0, 0.0,
                          static_cast<int>(sol.status));
            break;
        }

        // 位置接口：积分关节位置目标并写入 ctrl（非 QP 方法不裁剪，便于观察越限）
        q_ref = q_ref + sol.dq * dt;
        for (int i = 0; i < panda::kNumArmJoints; ++i) {
            scene.data->ctrl[scene.arm_ctrl_adr[static_cast<size_t>(i)]] = q_ref[i];
            tm.peak_abs_dq_per_joint[static_cast<size_t>(i)] =
                std::max(tm.peak_abs_dq_per_joint[static_cast<size_t>(i)], std::abs(sol.dq[i]));
        }
        tm.peak_abs_dq_rad_s = std::max(tm.peak_abs_dq_rad_s, sol.dq.cwiseAbs().maxCoeff());
        tm.peak_abs_qd_rad_s = std::max(tm.peak_abs_qd_rad_s, qd.cwiseAbs().maxCoeff());

        const double accel = (sol.dq - x_prev).cwiseAbs().maxCoeff() / dt;
        tm.peak_accel_rad_s2 = std::max(tm.peak_accel_rad_s2, accel);
        if (accel > cfg.qp_a_max + 1e-6) ++tm.cmd_accel_violation_cycles;
        if (sol.dq.cwiseAbs().maxCoeff() > cfg.qp_qd_max + 1e-6) ++tm.cmd_vel_violation_cycles;

        double cmd_margin = 1e30;
        double meas_margin = 1e30;
        for (int i = 0; i < panda::kNumArmJoints; ++i) {
            cmd_margin = std::min({cmd_margin, q_ref[i] - scene.arm_q_min[i],
                                   scene.arm_q_max[i] - q_ref[i]});
            meas_margin = std::min({meas_margin, q[i] - scene.arm_q_min[i],
                                    scene.arm_q_max[i] - q[i]});
        }
        if (cmd_margin < -1e-6) ++tm.cmd_limit_violation_cycles;
        if (meas_margin < -1e-6) ++tm.meas_limit_violation_cycles;
        min_cmd_margin = std::min(min_cmd_margin, cmd_margin);
        min_meas_margin = std::min(min_meas_margin, meas_margin);

        write_log_row(log_out, t, pos_mm, ori_deg, sigma, sol, qd, q_ref, cmd_margin, accel, 0);

        x_prev = sol.dq;
        if (k < n_cycles) {
            scene.step(scene.substeps);
        }
    }

    if (tm.recorded_samples > 0) {
        const double n = static_cast<double>(tm.recorded_samples);
        tm.rms_pos_err_mm = std::sqrt(sum_pos2 / n);
        tm.rms_ori_err_deg = std::sqrt(sum_ori2 / n);
        tm.mean_solver_us = sum_solver_us / n;
        tm.mean_iterations = sum_iter / n;
    }
    tm.min_sigma = min_sigma;
    tm.min_cmd_limit_margin_rad = min_cmd_margin;
    tm.min_meas_limit_margin_rad = min_meas_margin;
    return tm;
}

std::string fix(double v, int prec)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string sci(double v, int prec = 2)
{
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(prec) << v;
    return oss.str();
}

std::string json_num(double v, int prec = 8)
{
    std::ostringstream oss;
    oss << std::setprecision(prec) << std::defaultfloat << v;
    return oss.str();
}

template <typename Derived>
std::string json_eigen(const Eigen::MatrixBase<Derived>& v, int prec = 6)
{
    std::ostringstream oss;
    oss << "[";
    for (int i = 0; i < v.size(); ++i) {
        oss << (i ? ", " : "") << json_num(v[i], prec);
    }
    oss << "]";
    return oss.str();
}

}  // namespace

int main()
{
    init_console_utf8();

    PandaScene scene;
    try {
        scene.load();
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }

    SolverConfig cfg;  // 默认参数见 control/ik_solvers.h
    const std::vector<Scenario> scenarios = panda::build_scenarios(scene);

    const std::filesystem::path pkg_root(PANDA_ASSEMBLY_ROOT);
    const std::filesystem::path run_dir = pkg_root / "runs" / "phase2" / "compare_solvers";
    const std::filesystem::path log_dir = run_dir / "logs";
    std::filesystem::create_directories(log_dir);

    std::vector<TrialMetrics> all_trials;
    try {
        for (const Scenario& sc : scenarios) {
            for (const MethodInfo& mi : kMethods) {
                all_trials.push_back(run_trial(scene, sc, mi, cfg, log_dir));
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }

    // ---- 汇总 CSV ----
    const std::filesystem::path trials_csv = run_dir / "trials.csv";
    {
        std::ofstream out(trials_csv);
        out << "scenario,method,control_cycles,recorded_samples,duration_s,"
               "rms_pos_err_mm,max_pos_err_mm,rms_ori_err_deg,max_ori_err_deg,"
               "peak_abs_dq_rad_s,peak_abs_qd_rad_s,min_sigma,"
               "min_cmd_limit_margin_rad,min_meas_limit_margin_rad,"
               "cmd_limit_violation_cycles,meas_limit_violation_cycles,"
               "cmd_vel_violation_cycles,cmd_accel_violation_cycles,peak_accel_rad_s2,"
               "mean_solver_us,max_solver_us,mean_iterations,failed,failure_reason,failure_cycle\n";
        out << std::setprecision(10) << std::defaultfloat;
        for (const TrialMetrics& m : all_trials) {
            out << m.scenario << "," << m.method << "," << m.control_cycles << ","
                << m.recorded_samples << "," << m.duration_s << "," << m.rms_pos_err_mm << ","
                << m.max_pos_err_mm << "," << m.rms_ori_err_deg << "," << m.max_ori_err_deg << ","
                << m.peak_abs_dq_rad_s << "," << m.peak_abs_qd_rad_s << "," << m.min_sigma << ","
                << m.min_cmd_limit_margin_rad << "," << m.min_meas_limit_margin_rad << ","
                << m.cmd_limit_violation_cycles << "," << m.meas_limit_violation_cycles << ","
                << m.cmd_vel_violation_cycles << "," << m.cmd_accel_violation_cycles << ","
                << m.peak_accel_rad_s2 << "," << m.mean_solver_us << "," << m.max_solver_us << ","
                << m.mean_iterations << "," << m.failed << ",\"" << m.failure_reason << "\","
                << m.failure_cycle << "\n";
        }
    }

    // ---- 汇总 JSON ----
    {
        std::ofstream js(run_dir / "summary.json");
        js << "{\n";
        js << "  \"scene\": \"scenes/panda_pin.xml\",\n";
        js << "  \"tool_site\": \"" << scene.tool_site_name << "\",\n";
        js << "  \"physics_step_s\": " << json_num(scene.timestep) << ",\n";
        js << "  \"control_period_s\": " << json_num(scene.control_period) << ",\n";
        js << "  \"substeps_per_control\": " << scene.substeps << ",\n";
        js << "  \"outer_loop\": {\"kp_pos_1_s\": " << json_num(kKpPos)
           << ", \"kp_rot_1_s\": " << json_num(kKpRot) << "},\n";
        js << "  \"solver_config\": {\n";
        js << "    \"lin_scale_m_s\": " << json_num(cfg.lin_scale) << ",\n";
        js << "    \"ang_scale_rad_s\": " << json_num(cfg.ang_scale) << ",\n";
        js << "    \"dls_lambda\": " << json_num(cfg.dls_lambda) << ",\n";
        js << "    \"adaptive_lambda_max\": " << json_num(cfg.adaptive_lambda_max) << ",\n";
        js << "    \"adaptive_sigma_thresh\": " << json_num(cfg.adaptive_sigma_thresh) << ",\n";
        js << "    \"adaptive_power\": " << json_num(cfg.adaptive_power) << ",\n";
        js << "    \"nullspace_gain\": " << json_num(cfg.nullspace_gain) << ",\n";
        js << "    \"nullspace_eps\": " << json_num(cfg.nullspace_eps) << ",\n";
        js << "    \"qp_lambda\": " << json_num(cfg.qp_lambda) << ",\n";
        js << "    \"qp_mu\": " << json_num(cfg.qp_mu) << ",\n";
        js << "    \"qp_qd_max_rad_s\": " << json_num(cfg.qp_qd_max) << ",\n";
        js << "    \"qp_a_max_rad_s2\": " << json_num(cfg.qp_a_max) << ",\n";
        js << "    \"qp_margin_rad\": " << json_num(cfg.qp_margin) << ",\n";
        js << "    \"qp_max_iter\": " << cfg.qp_max_iter << ",\n";
        js << "    \"qp_tol\": " << json_num(cfg.qp_tol) << "\n";
        js << "  },\n";
        js << "  \"scenarios\": [\n";
        for (size_t i = 0; i < scenarios.size(); ++i) {
            const Scenario& sc = scenarios[i];
            js << "    {\"name\": \"" << sc.name << "\", \"description\": \"" << sc.description
               << "\", \"duration_s\": " << json_num(sc.duration)
               << ", \"q_start\": " << json_eigen(sc.q_start) << "}"
               << (i + 1 < scenarios.size() ? "," : "") << "\n";
        }
        js << "  ],\n";
        js << "  \"methods\": [";
        for (size_t i = 0; i < kMethods.size(); ++i) {
            js << (i ? ", " : "") << "{\"name\": \"" << kMethods[i].name << "\", \"label\": \""
               << kMethods[i].label << "\"}";
        }
        js << "],\n";
        js << "  \"trials\": [\n";
        for (size_t i = 0; i < all_trials.size(); ++i) {
            const TrialMetrics& m = all_trials[i];
            js << "    {\n";
            js << "      \"scenario\": \"" << m.scenario << "\", \"method\": \"" << m.method
               << "\",\n";
            js << "      \"description\": \"" << m.description << "\",\n";
            js << "      \"control_cycles\": " << m.control_cycles
               << ", \"recorded_samples\": " << m.recorded_samples
               << ", \"duration_s\": " << json_num(m.duration_s) << ",\n";
            js << "      \"rms_pos_err_mm\": " << json_num(m.rms_pos_err_mm)
               << ", \"max_pos_err_mm\": " << json_num(m.max_pos_err_mm)
               << ", \"rms_ori_err_deg\": " << json_num(m.rms_ori_err_deg)
               << ", \"max_ori_err_deg\": " << json_num(m.max_ori_err_deg) << ",\n";
            js << "      \"peak_abs_dq_rad_s\": " << json_num(m.peak_abs_dq_rad_s)
               << ", \"peak_abs_qd_rad_s\": " << json_num(m.peak_abs_qd_rad_s)
               << ", \"min_sigma\": " << json_num(m.min_sigma) << ",\n";
            js << "      \"peak_abs_dq_per_joint_rad_s\": [";
            for (int k = 0; k < panda::kNumArmJoints; ++k) {
                js << (k ? ", " : "") << json_num(m.peak_abs_dq_per_joint[static_cast<size_t>(k)], 4);
            }
            js << "],\n";
            js << "      \"min_cmd_limit_margin_rad\": " << json_num(m.min_cmd_limit_margin_rad)
               << ", \"min_meas_limit_margin_rad\": " << json_num(m.min_meas_limit_margin_rad)
               << ",\n";
            js << "      \"cmd_limit_violation_cycles\": " << m.cmd_limit_violation_cycles
               << ", \"meas_limit_violation_cycles\": " << m.meas_limit_violation_cycles
               << ", \"cmd_vel_violation_cycles\": " << m.cmd_vel_violation_cycles
               << ", \"cmd_accel_violation_cycles\": " << m.cmd_accel_violation_cycles << ",\n";
            js << "      \"peak_accel_rad_s2\": " << json_num(m.peak_accel_rad_s2)
               << ", \"mean_solver_us\": " << json_num(m.mean_solver_us)
               << ", \"max_solver_us\": " << json_num(m.max_solver_us)
               << ", \"mean_iterations\": " << json_num(m.mean_iterations) << ",\n";
            js << "      \"failed\": " << m.failed << ", \"failure_reason\": \"" << m.failure_reason
               << "\", \"failure_cycle\": " << m.failure_cycle << "\n";
            js << "    }" << (i + 1 < all_trials.size() ? "," : "") << "\n";
        }
        js << "  ]\n";
        js << "}\n";
    }

    // ---- 控制台输出 ----
    std::cout << "== 阶段二 · 冗余逆解与约束对比（控制周期 2 ms / 物理步 0.5 ms）==\n";
    std::cout << "归一化尺度: 线速度 " << cfg.lin_scale << " m/s，角速度 " << cfg.ang_scale
              << " rad/s；DLS lambda=" << cfg.dls_lambda << "；自适应 lambda_max="
              << cfg.adaptive_lambda_max << " sigma_thresh=" << cfg.adaptive_sigma_thresh
              << "；QP lambda=" << cfg.qp_lambda << " mu=" << cfg.qp_mu << " qd_max="
              << cfg.qp_qd_max << " a_max=" << cfg.qp_a_max << " margin=" << cfg.qp_margin
              << "\n\n";

    for (const Scenario& sc : scenarios) {
        std::cout << "[" << sc.name << "] " << sc.description << "\n";
        std::cout << "  " << std::left << std::setw(14) << "method" << std::right << std::setw(11)
                  << "rms_pos" << std::setw(10) << "max_pos" << std::setw(11) << "rms_ori"
                  << std::setw(10) << "peak|dq|" << std::setw(10) << "peak|qd|" << std::setw(11)
                  << "min_sigma" << std::setw(11) << "cmd_marg" << std::setw(8) << "lim"
                  << std::setw(7) << "vel" << std::setw(7) << "acc" << std::setw(11)
                  << "mean_us" << std::setw(7) << "fail" << "\n";
        for (const MethodInfo& mi : kMethods) {
            for (const TrialMetrics& m : all_trials) {
                if (m.scenario != sc.name || m.method != mi.name) continue;
                std::cout << "  " << std::left << std::setw(14) << mi.label << std::right
                          << std::setw(11) << fix(m.rms_pos_err_mm, 3) << std::setw(10)
                          << fix(m.max_pos_err_mm, 2) << std::setw(11)
                          << fix(m.rms_ori_err_deg, 4) << std::setw(10)
                          << fix(m.peak_abs_dq_rad_s, 3) << std::setw(10)
                          << fix(m.peak_abs_qd_rad_s, 3) << std::setw(11) << fix(m.min_sigma, 4)
                          << std::setw(11) << fix(m.min_cmd_limit_margin_rad, 3) << std::setw(8)
                          << (m.cmd_limit_violation_cycles + m.meas_limit_violation_cycles)
                          << std::setw(7) << m.cmd_vel_violation_cycles << std::setw(7)
                          << m.cmd_accel_violation_cycles << std::setw(11)
                          << fix(m.mean_solver_us, 1) << std::setw(7) << m.failed << "\n";
            }
        }
        std::cout << "\n";
    }

    // ---- 调用 Matplotlib 绘图脚本 ----
    const std::filesystem::path plotter =
        pkg_root / "Function" / "compare_solvers" / "plot_compare.py";
    if (std::filesystem::exists(plotter)) {
        std::cout << std::flush;
        const std::string cmd = "py \"" + plotter.string() + "\" \"" + run_dir.string() + "\"";
        const int rc = std::system(cmd.c_str());
        if (rc != 0) {
            std::cout << "[warn] 自动绘图失败，可手动执行: py \"" << plotter.string() << "\"\n";
        }
    } else {
        std::cout << "[warn] 未找到绘图脚本: " << plotter.string() << "\n";
    }

    std::cout << "\n输出目录: " << run_dir.string() << "\n";
    std::cout << "  trials.csv, summary.json, logs/, comparison_bars.png, scenario_*.png\n";

    // ---- 判定：全部试验完成，且 QP 保持约束 ----
    bool ok = true;
    for (const TrialMetrics& m : all_trials) {
        if (m.failed) ok = false;
        if (m.method == "qp") {
            if (m.cmd_limit_violation_cycles != 0 || m.meas_limit_violation_cycles != 0 ||
                m.cmd_vel_violation_cycles != 0 || m.cmd_accel_violation_cycles != 0) {
                ok = false;
            }
        }
    }
    std::cout << (ok ? "\n[PASS] 全部场景×方法对比完成，QP 全程 0 越限\n"
                     : "\n[FAIL] 存在求解失败或 QP 越限\n");
    return ok ? 0 : 1;
}

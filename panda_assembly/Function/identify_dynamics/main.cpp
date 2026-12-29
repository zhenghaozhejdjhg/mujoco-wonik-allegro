// 阶段三 · 动态参数辨识（进阶）。
//
// 流程：
//   1) 在力矩控制场景（scenes/panda_pin_torque.xml）下，用多正弦激励轨迹驱动 7 个关节：
//      每个关节叠加 3 个不同频率/相位/幅值的正弦，PD + 重力前馈 + 摩擦前馈跟踪；
//      每 2 ms 记录同步的位置 q、速度 qd、加速度 qacc 与力矩 tau；
//   2) 用刚体逆动力学回归矩阵 Y_rbd（7×77：7 组刚体参数 [m, h(3), I_o(6)] + 7 个电枢惯量）
//      做截断 SVD 最小二乘：Y_rbd * pi ≈ tau - tau_f_hat(qd)，
//      其中 tau_f_hat 来自 identify_friction 的辨识参数；逐关节剔除 |qd| < 0.03 的近零速样本；
//   3) 在未参与拟合的另一组多正弦轨迹上验证：tau_pred = Y_rbd * pi_hat + tau_f_hat(qd)，
//      统计每关节与总体的力矩预测误差。
//
// 真实参数与辨识参数分开保存：
//   runs/phase3/true_params.json                          （仿真真实参数）
//   runs/phase3/identify_dynamics/identified_dynamics.csv （控制器估计参数，77 个）
//
// 运行：build\bin\panda_identify_dynamics.exe
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/console.h"
#include "control/dynamics.h"
#include "simulation/scene.h"

namespace {

using panda::ArmVector;
using panda::DynamicsModelInfo;
using panda::FrictionParams;

constexpr double kPi = 3.14159265358979323846;
constexpr double kKp = 500.0;  // N·m/rad
constexpr double kKd = 50.0;   // N·m·s/rad
constexpr double kDuration = 6.0;
constexpr double kSkipInitial = 0.20;  // 跳过起始瞬态 s
constexpr double kMinAbsQd = 0.03;     // rad/s，低于此值的关节行不参与回归

std::string fix(double v, int prec)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

// 多正弦激励轨迹：q(t) = q0 + sum_k A_k sin(2*pi*f_k*t + phi_k)
struct MultiSine {
    ArmVector q0 = ArmVector::Zero();
    std::array<std::array<double, 3>, panda::kNumArmJoints> amp{};
    std::array<std::array<double, 3>, panda::kNumArmJoints> freq{};
    std::array<std::array<double, 3>, panda::kNumArmJoints> phase{};

    ArmVector q(double t) const
    {
        ArmVector out = q0;
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            const size_t jj = static_cast<size_t>(j);
            for (int k = 0; k < 3; ++k) {
                out[j] += amp[jj][static_cast<size_t>(k)] *
                          std::sin(2.0 * kPi * freq[jj][static_cast<size_t>(k)] * t +
                                   phase[jj][static_cast<size_t>(k)]);
            }
        }
        return out;
    }

    ArmVector qd(double t) const
    {
        ArmVector out = ArmVector::Zero();
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            const size_t jj = static_cast<size_t>(j);
            for (int k = 0; k < 3; ++k) {
                const double w = 2.0 * kPi * freq[jj][static_cast<size_t>(k)];
                out[j] += amp[jj][static_cast<size_t>(k)] * w *
                          std::cos(w * t + phase[jj][static_cast<size_t>(k)]);
            }
        }
        return out;
    }
};

MultiSine make_trajectory(const ArmVector& q0, bool heldout)
{
    MultiSine t;
    t.q0 = q0;

    // 幅值基准（rad），3 个正弦按权重 0.50/0.35/0.25 分配
    const double base_train[7] = {0.25, 0.15, 0.22, 0.15, 0.22, 0.22, 0.30};
    const double base_held[7] = {0.22, 0.13, 0.20, 0.13, 0.20, 0.20, 0.28};
    const double* base = heldout ? base_held : base_train;
    const double w[3] = {0.50, 0.35, 0.25};
    const double f_train[7][3] = {
        {0.15, 0.35, 0.55}, {0.20, 0.40, 0.60}, {0.25, 0.45, 0.65}, {0.15, 0.40, 0.70},
        {0.20, 0.45, 0.75}, {0.25, 0.50, 0.72}, {0.18, 0.42, 0.68}};
    const double f_held[7][3] = {
        {0.18, 0.38, 0.58}, {0.22, 0.42, 0.62}, {0.28, 0.48, 0.68}, {0.18, 0.43, 0.73},
        {0.22, 0.47, 0.73}, {0.28, 0.53, 0.70}, {0.20, 0.44, 0.70}};

    std::mt19937 rng(heldout ? 987654321u : 20261229u);
    std::uniform_real_distribution<double> ph(0.0, 2.0 * kPi);
    for (int j = 0; j < panda::kNumArmJoints; ++j) {
        const size_t jj = static_cast<size_t>(j);
        for (int k = 0; k < 3; ++k) {
            const size_t kk = static_cast<size_t>(k);
            t.amp[jj][kk] = base[j] * w[k];
            t.freq[jj][kk] = heldout ? f_held[j][k] : f_train[j][k];
            t.phase[jj][kk] = ph(rng);
        }
    }
    return t;
}

Eigen::Matrix<double, panda::kGravityParamDim, 1>
load_gravity_params(const std::filesystem::path& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("找不到重力辨识参数 " + path.string() +
                                 "，请先运行 panda_identify_gravity");
    }
    std::string line;
    std::getline(in, line);
    std::stringstream ss(line);
    std::string tok;
    Eigen::Matrix<double, panda::kGravityParamDim, 1> pi =
        Eigen::Matrix<double, panda::kGravityParamDim, 1>::Zero();
    int idx = 0;
    while (std::getline(ss, tok, ',')) {
        if (idx >= panda::kGravityParamDim) break;
        pi[idx++] = std::stod(tok);
    }
    if (idx != panda::kGravityParamDim) {
        throw std::runtime_error("重力参数文件格式错误: " + path.string());
    }
    return pi;
}

FrictionParams load_friction_params(const std::filesystem::path& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("找不到摩擦辨识参数 " + path.string() +
                                 "，请先运行 panda_identify_friction");
    }
    FrictionParams fp;
    std::string line;
    std::getline(in, line);  // 表头
    int count = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> cols;
        while (std::getline(ss, tok, ',')) cols.push_back(tok);
        if (cols.size() < 3) continue;
        const int j = std::stoi(cols[0]) - 1;
        if (j < 0 || j >= panda::kNumArmJoints) continue;
        fp.fc[static_cast<size_t>(j)] = std::stod(cols[1]);
        fp.fv[static_cast<size_t>(j)] = std::stod(cols[2]);
        ++count;
    }
    if (count != panda::kNumArmJoints) {
        throw std::runtime_error("摩擦参数文件应包含 7 个关节: " + path.string());
    }
    return fp;
}

struct GravityEval {
    const mjModel* m = nullptr;
    mjData* scratch = nullptr;
    DynamicsModelInfo info;
    Eigen::Matrix<double, panda::kGravityParamDim, 1> pi;

    ArmVector at(const ArmVector& q) const
    {
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            scratch->qpos[info.qpos_adr[i]] = q[i];
            scratch->qvel[info.dof_adr[i]] = 0.0;
        }
        mj_forward(m, scratch);
        return panda::gravity_regressor(m, scratch, info) * pi;
    }
};

struct LogSample {
    double t = 0.0;
    ArmVector q = ArmVector::Zero();
    ArmVector qd = ArmVector::Zero();
    ArmVector qacc = ArmVector::Zero();
    ArmVector tau = ArmVector::Zero();
};

// 运行一条多正弦轨迹，返回逐控制周期同步日志（q, qd, qacc, tau）
void run_trajectory(panda::PandaScene& scene, const GravityEval& grav, const FrictionParams& fp,
                    const MultiSine& traj, std::vector<LogSample>& log)
{
    const double dt = scene.control_period;
    const int ticks = static_cast<int>(std::lround(kDuration / dt));
    log.clear();
    log.reserve(static_cast<size_t>(ticks));

    scene.reset();
    const mjModel* m = scene.model;
    mjData* d = scene.data;
    for (int aid : scene.gripper_ctrl_adr) {
        d->ctrl[aid] = scene.home_ctrl[static_cast<size_t>(aid)];
    }
    const ArmVector q_init = traj.q(0.0);
    const ArmVector qd_init = traj.qd(0.0);
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        d->qpos[scene.arm_qpos_adr[i]] = q_init[i];
        d->qvel[scene.arm_dof_adr[i]] = qd_init[i];
    }
    mj_forward(m, d);

    for (int tick = 0; tick < ticks; ++tick) {
        const double t = tick * dt;
        const ArmVector q_ref = traj.q(t);
        const ArmVector qd_ref = traj.qd(t);
        const ArmVector q = scene.arm_q();
        const ArmVector qd = scene.arm_qd();
        const ArmVector tau_g = grav.at(q);
        ArmVector tau = tau_g + panda::friction_compensation(fp, qd_ref) +
                        kKp * (q_ref - q) + kKd * (qd_ref - qd);
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            const int aid = scene.arm_ctrl_adr[i];
            const double lim = 0.98 * m->actuator_forcerange[2 * aid + 1];
            tau[k] = std::clamp(tau[k], -lim, lim);
            d->ctrl[aid] = tau[k];
        }
        scene.step(scene.substeps);
        if (d->ncon != 0) {
            throw std::runtime_error("多正弦激励过程中出现接触，轨迹不安全");
        }

        LogSample s;
        s.t = (tick + 1) * dt;
        s.q = scene.arm_q();
        s.qd = scene.arm_qd();
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            s.qacc[k] = d->qacc[scene.arm_dof_adr[static_cast<size_t>(k)]];
        }
        s.tau = tau;
        log.push_back(s);
    }
}

}  // namespace

int main()
{
    init_console_utf8();
    try {
        const std::filesystem::path pkg_root(PANDA_ASSEMBLY_ROOT);
        const std::filesystem::path phase3_dir = pkg_root / "runs" / "phase3";
        const std::filesystem::path grav_dir = phase3_dir / "identify_gravity";
        const std::filesystem::path fric_dir = phase3_dir / "identify_friction";
        const std::filesystem::path run_dir = phase3_dir / "identify_dynamics";
        std::filesystem::create_directories(run_dir);

        const auto pi_g = load_gravity_params(grav_dir / "gravity_params.csv");
        const FrictionParams fp = load_friction_params(fric_dir / "identified_friction.csv");

        panda::PandaScene scene;
        scene.load("scenes/panda_pin_torque.xml");
        const mjModel* m = scene.model;

        GravityEval grav;
        grav.m = m;
        grav.scratch = mj_makeData(m);
        grav.info = panda::make_dynamics_model_info(m);
        grav.pi = pi_g;
        mj_resetDataKeyframe(m, grav.scratch, 0);

        std::cout << "== 阶段三 · 动态参数辨识（多正弦激励）==\n";
        std::cout << "场景: scenes/panda_pin_torque.xml，重力前馈/摩擦前馈来自前两步辨识参数\n";

        // ---- 1) 训练轨迹：采集同步数据并回归 ----
        const MultiSine traj_train = make_trajectory(scene.home_q, false);
        std::vector<LogSample> train_log;
        run_trajectory(scene, grav, fp, traj_train, train_log);
        std::cout << "训练轨迹 " << fix(kDuration, 1) << " s，采样 " << train_log.size()
                  << " 个控制周期（" << fix(scene.control_period * 1000.0, 1) << " ms）\n";

        const int max_rows = static_cast<int>(train_log.size()) * panda::kNumArmJoints;
        Eigen::MatrixXd A(max_rows, panda::kDynParamDim);
        Eigen::VectorXd b(max_rows);
        int row = 0;
        for (const LogSample& s : train_log) {
            if (s.t < kSkipInitial) continue;
            for (int k = 0; k < panda::kNumArmJoints; ++k) {
                const size_t i = static_cast<size_t>(k);
                if (std::abs(s.qd[i]) < kMinAbsQd) continue;
                for (int q = 0; q < panda::kNumArmJoints; ++q) {
                    const size_t qi = static_cast<size_t>(q);
                    grav.scratch->qpos[grav.info.qpos_adr[qi]] = s.q[qi];
                    grav.scratch->qvel[grav.info.dof_adr[qi]] = s.qd[qi];
                }
                mj_forward(m, grav.scratch);
                const Eigen::Matrix<double, panda::kNumArmJoints, panda::kDynParamDim> Y =
                    panda::dynamics_regressor(m, grav.scratch, grav.info, s.qd, s.qacc);
                const ArmVector tau_f = panda::friction_torque(fp, s.qd);
                A.row(row) = Y.row(k);
                b[row] = s.tau[i] - tau_f[i];
                ++row;
            }
        }
        A.conservativeResize(row, panda::kDynParamDim);
        b.conservativeResize(row);
        const panda::LeastSquaresResult ls = panda::solve_truncated_svd(A, b, 1e-6);
        const Eigen::Matrix<double, panda::kDynParamDim, 1> pi_hat = ls.x;

        // 保存辨识参数（纯参数 CSV，77 个）
        {
            std::ofstream out(run_dir / "identified_dynamics.csv");
            out << std::setprecision(12);
            for (int i = 0; i < panda::kDynParamDim; ++i) {
                out << (i ? "," : "") << pi_hat[i];
            }
            out << "\n";
        }
        // 分组可读版本
        {
            std::ofstream out(run_dir / "identified_dynamics.json");
            out << "{\n";
            out << "  \"note\": \"identified rigid-body dynamics parameters (controller estimate)\",\n";
            out << "  \"param_dim\": " << panda::kDynParamDim << ", \"rank\": " << ls.rank
                << ", \"condition\": " << panda::json_num(ls.condition) << ",\n";
            out << "  \"layout\": \"7 groups (link1..link6, link7+hand+fingers+pin) x [m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz] in body frame about body origin, then 7 armature inertias\",\n";
            out << "  \"groups\": [\n";
            for (int g = 0; g < panda::kNumArmJoints; ++g) {
                const int c = g * 10;
                out << "    {\"group\": " << (g + 1) << ", \"mass_kg\": " << panda::json_num(pi_hat[c])
                    << ", \"first_moment_kgm\": " << panda::json_eigen3(pi_hat.segment<3>(c + 1))
                    << ", \"inertia_origin_6\": " << panda::json_eigen(pi_hat.segment<6>(c + 4)) << "}"
                    << (g < 6 ? "," : "") << "\n";
            }
            out << "  ],\n";
            out << "  \"armature_kgm2\": " << panda::json_eigen(pi_hat.segment<7>(panda::kRbdParamDim)) << "\n";
            out << "}\n";
        }

        // 训练日志（10 ms 抽稀）
        {
            std::ofstream out(run_dir / "train_log.csv");
            out << "t_s";
            for (int j = 0; j < 7; ++j) out << ",q" << (j + 1);
            for (int j = 0; j < 7; ++j) out << ",qd" << (j + 1);
            for (int j = 0; j < 7; ++j) out << ",qacc" << (j + 1);
            for (int j = 0; j < 7; ++j) out << ",tau" << (j + 1);
            out << "\n" << std::fixed << std::setprecision(6);
            for (size_t k = 0; k < train_log.size(); k += 5) {
                const LogSample& s = train_log[k];
                out << s.t;
                for (int j = 0; j < 7; ++j) out << "," << s.q[j];
                for (int j = 0; j < 7; ++j) out << "," << s.qd[j];
                for (int j = 0; j < 7; ++j) out << "," << s.qacc[j];
                for (int j = 0; j < 7; ++j) out << "," << s.tau[j];
                out << "\n";
            }
        }

        // ---- 2) 留出轨迹验证 ----
        const MultiSine traj_held = make_trajectory(scene.home_q, true);
        std::vector<LogSample> held_log;
        run_trajectory(scene, grav, fp, traj_held, held_log);

        std::array<double, panda::kNumArmJoints> joint_sq{};
        std::array<double, panda::kNumArmJoints> joint_max{};
        std::array<double, panda::kNumArmJoints> joint_tau_sq{};
        std::array<int, panda::kNumArmJoints> joint_cnt{};
        double sum_sq = 0.0, max_abs = 0.0, tau_sq_all = 0.0;
        int cnt_all = 0;
        double all_sum_sq = 0.0, all_max_abs = 0.0;
        int all_cnt = 0;

        {
            std::ofstream val_csv(run_dir / "validation.csv");
            val_csv << "t_s,joint,q_rad,qd_rad_s,qacc_rad_s2,tau_meas_nm,tau_pred_nm,err_nm\n";
            val_csv << std::fixed << std::setprecision(6);
            size_t log_idx = 0;
            for (const LogSample& s : held_log) {
                for (int q = 0; q < panda::kNumArmJoints; ++q) {
                    const size_t qi = static_cast<size_t>(q);
                    grav.scratch->qpos[grav.info.qpos_adr[qi]] = s.q[qi];
                    grav.scratch->qvel[grav.info.dof_adr[qi]] = s.qd[qi];
                }
                mj_forward(m, grav.scratch);
                const Eigen::Matrix<double, panda::kNumArmJoints, panda::kDynParamDim> Y =
                    panda::dynamics_regressor(m, grav.scratch, grav.info, s.qd, s.qacc);
                const ArmVector tau_pred = Y * pi_hat + panda::friction_torque(fp, s.qd);
                const bool write_row = (log_idx % 5 == 0);
                for (int k = 0; k < panda::kNumArmJoints; ++k) {
                    const size_t i = static_cast<size_t>(k);
                    const double err = tau_pred[i] - s.tau[i];
                    // 全部样本（含零速附近）
                    all_sum_sq += err * err;
                    all_max_abs = std::max(all_max_abs, std::abs(err));
                    ++all_cnt;
                    // 与拟合一致：剔除 |qd| < 0.03 rad/s 的摩擦符号不确定样本
                    if (std::abs(s.qd[i]) >= kMinAbsQd) {
                        sum_sq += err * err;
                        max_abs = std::max(max_abs, std::abs(err));
                        joint_sq[i] += err * err;
                        joint_max[i] = std::max(joint_max[i], std::abs(err));
                        joint_tau_sq[i] += s.tau[i] * s.tau[i];
                        joint_cnt[i] += 1;
                        tau_sq_all += s.tau[i] * s.tau[i];
                        ++cnt_all;
                    }
                    if (write_row) {
                        val_csv << s.t << "," << (k + 1) << "," << s.q[i] << "," << s.qd[i] << ","
                                << s.qacc[i] << "," << s.tau[i] << "," << tau_pred[i] << ","
                                << err << "\n";
                    }
                }
                ++log_idx;
            }
        }
        const double val_rms = std::sqrt(sum_sq / std::max(cnt_all, 1));
        const double tau_rms_all = std::sqrt(tau_sq_all / std::max(cnt_all, 1));
        const double all_rms = std::sqrt(all_sum_sq / std::max(all_cnt, 1));

        // ---- 3) 汇总与输出 ----
        std::array<double, panda::kNumArmJoints> arm_est{};
        std::array<double, panda::kNumArmJoints> arm_true{};
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            const size_t i = static_cast<size_t>(j);
            arm_est[i] = pi_hat[panda::kRbdParamDim + j];
            arm_true[i] = m->dof_armature[static_cast<size_t>(grav.info.dof_adr[i])];
        }

        {
            std::ofstream js(run_dir / "summary.json");
            js << "{\n";
            js << "  \"experiment\": \"rigid_body_dynamics_identification\",\n";
            js << "  \"scene\": \"scenes/panda_pin_torque.xml\",\n";
            js << "  \"duration_s\": " << panda::json_num(kDuration) << ",\n";
            js << "  \"regression_rows\": " << row << ", \"param_dim\": " << panda::kDynParamDim
               << ", \"rank\": " << ls.rank << ", \"condition\": " << panda::json_num(ls.condition)
               << ",\n";
            js << "  \"train_residual_rms_nm\": " << panda::json_num(ls.residual_rms) << ",\n";
            js << "  \"heldout_metric_note\": \"metrics exclude |qd|<0.03 rad/s samples where Coulomb sign flip causes 2*fc spikes; all-sample metrics reported separately\",\n";
            js << "  \"heldout_rms_nm\": " << panda::json_num(val_rms) << ",\n";
            js << "  \"heldout_max_abs_nm\": " << panda::json_num(max_abs) << ",\n";
            js << "  \"heldout_relative_rms\": " << panda::json_num(val_rms / tau_rms_all) << ",\n";
            js << "  \"heldout_all_samples_rms_nm\": " << panda::json_num(all_rms) << ",\n";
            js << "  \"heldout_all_samples_max_abs_nm\": " << panda::json_num(all_max_abs) << ",\n";
            js << "  \"heldout_masked_fraction\": "
               << panda::json_num(static_cast<double>(cnt_all) / std::max(all_cnt, 1)) << ",\n";
            js << "  \"heldout_per_joint_rms_nm\": [";
            for (int j = 0; j < 7; ++j) {
                const double r = joint_cnt[j] > 0 ? std::sqrt(joint_sq[j] / joint_cnt[j]) : 0.0;
                js << (j ? ", " : "") << panda::json_num(r);
            }
            js << "],\n  \"heldout_per_joint_max_nm\": [";
            for (int j = 0; j < 7; ++j) js << (j ? ", " : "") << panda::json_num(joint_max[j]);
            js << "],\n  \"heldout_per_joint_relative_rms\": [";
            for (int j = 0; j < 7; ++j) {
                const double r = joint_cnt[j] > 0 ? std::sqrt(joint_sq[j] / joint_cnt[j]) : 0.0;
                const double t = joint_cnt[j] > 0 ? std::sqrt(joint_tau_sq[j] / joint_cnt[j]) : 1.0;
                js << (j ? ", " : "") << panda::json_num(r / t);
            }
            js << "],\n  \"armature_est_kgm2\": [";
            for (int j = 0; j < 7; ++j) js << (j ? ", " : "") << panda::json_num(arm_est[j]);
            js << "],\n  \"armature_true_kgm2\": [";
            for (int j = 0; j < 7; ++j) js << (j ? ", " : "") << panda::json_num(arm_true[j]);
            js << "]\n}\n";
        }

        // ---- 4) 控制台输出 ----
        std::cout << "回归矩阵 " << A.rows() << "x" << A.cols() << "，数值秩 " << ls.rank
                  << "，条件数 " << fix(ls.condition, 2) << "\n";
        std::cout << "训练残差 RMS: " << fix(ls.residual_rms, 4) << " N·m\n";
        std::cout << "留出轨迹预测（剔除 |qd|<0.03 rad/s 样本）: RMS " << fix(val_rms, 4)
                  << " N·m（相对 " << fix(val_rms / tau_rms_all * 100.0, 2) << "%），最大 "
                  << fix(max_abs, 4) << " N·m\n";
        std::cout << "  （含零速换向样本的原始误差: RMS " << fix(all_rms, 4) << " N·m，最大 "
                  << fix(all_max_abs, 4) << " N·m，零速附近误差约 2*fc）\n";
        std::cout << "  关节:      ";
        for (int j = 0; j < 7; ++j) std::cout << std::setw(10) << ("J" + std::to_string(j + 1));
        std::cout << "\n  RMS[N·m]:  ";
        for (int j = 0; j < 7; ++j) {
            const double r = joint_cnt[j] > 0 ? std::sqrt(joint_sq[j] / joint_cnt[j]) : 0.0;
            std::cout << std::setw(10) << fix(r, 4);
        }
        std::cout << "\n  max[N·m]:  ";
        for (int j = 0; j < 7; ++j) std::cout << std::setw(10) << fix(joint_max[j], 4);
        std::cout << "\n  电枢惯量估计: ";
        for (int j = 0; j < 7; ++j) std::cout << fix(arm_est[j], 3) << " ";
        std::cout << "（真实均为 0.1 kg·m²）\n";
        std::cout << "输出目录: " << run_dir.string() << "\n";

        const std::filesystem::path plotter =
            pkg_root / "Function" / "identify_dynamics" / "plot_dynamics.py";
        if (std::filesystem::exists(plotter)) {
            std::cout << std::flush;
            const std::string cmd = "py \"" + plotter.string() + "\" \"" + run_dir.string() + "\"";
            if (std::system(cmd.c_str()) != 0) {
                std::cout << "[warn] 自动绘图失败，可手动运行: py \"" << plotter.string() << "\"\n";
            }
        }

        mj_deleteData(grav.scratch);

        const bool ok = std::isfinite(val_rms) && val_rms < 0.05 && max_abs < 0.5 &&
                        ls.rank >= 30;
        std::cout << (ok ? "\n[PASS] 动态参数辨识完成，留出轨迹力矩预测误差达标\n"
                         : "\n[FAIL] 动态参数辨识留出预测误差过大或回归秩不足\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}

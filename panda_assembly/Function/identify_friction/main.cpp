// 阶段三 · 摩擦辨识。
//
// 流程：
//   1) 在力矩控制场景（scenes/panda_pin_torque.xml，含真实关节摩擦与阻尼）下，
//      逐关节做单轴正反向、多速度恒速扫动；控制器为 PD + 重力前馈（用上一步辨识的
//      28 参数重力模型，不读取仿真真实参数）；
//   2) 匀速巡航稳态段采样：tau_f_meas = tau_cmd - g_hat(q)。巡航段 qdd=0，且单关节
//      匀速转动时该关节自身惯性/科氏/离心项为零，故扣除重力后即摩擦（含关节阻尼）；
//   3) 对每个关节拟合库仑 + 黏性摩擦  tau_f = fc * sign(qd) + fv * qd ；
//   4) 检查低速残差（最低速段）与换向残差（单轴正反连续换向，记录零速附近的残差与粘滞时长）。
//
// 真实参数与辨识参数分开保存：
//   runs/phase3/true_params.json                          （仿真真实参数）
//   runs/phase3/identify_friction/identified_friction.csv （控制器估计参数）
//
// 运行：build\bin\panda_identify_friction.exe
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
#include "control/dynamics.h"
#include "simulation/scene.h"

namespace {

using panda::ArmVector;
using panda::DynamicsModelInfo;
using panda::FrictionParams;

constexpr double kPi = 3.14159265358979323846;
constexpr std::array<double, 4> kSpeeds{0.05, 0.1, 0.2, 0.4};  // rad/s
constexpr double kSweepAmp = 0.15;      // 巡航段最小角位移 rad
constexpr double kMinCruiseTime = 1.20; // 巡航最短时长 s（高速段保证充分稳定）
constexpr double kRampTime = 1.00;      // 速度斜坡 s（余弦平滑，起止加速度为零）
constexpr double kHoldTime = 0.15;      // 起始稳定 s
constexpr double kKp = 500.0;           // N·m/rad
constexpr double kKd = 50.0;            // N·m·s/rad
constexpr double kReversalSpeed = 0.1;  // 换向试验速度 rad/s
constexpr double kReversalAmp = 0.06;   // 换向试验单程角位移 rad

struct SweepSample {
    int joint = 0;
    int direction = 0;
    double speed = 0.0;
    double qd = 0.0;
    double tau_cmd = 0.0;
    double tau_g = 0.0;
    double tau_f = 0.0;
};

struct ReversalSample {
    int joint = 0;
    double t_rel = 0.0;  // 相对换向斜坡起点的时刻 s
    double qd = 0.0;
    double tau_f = 0.0;
    double tau_pred = 0.0;
    double err = 0.0;
};

std::string fix(double v, int prec)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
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

// 重力前馈估计：g_hat(q) = Y_g(q) * pi_g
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

double torque_limit(const panda::PandaScene& scene, int k)
{
    const int aid = scene.arm_ctrl_adr[static_cast<size_t>(k)];
    return 0.98 * scene.model->actuator_forcerange[2 * aid + 1];
}

void apply_tau(panda::PandaScene& scene, const ArmVector& tau)
{
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        scene.data->ctrl[scene.arm_ctrl_adr[static_cast<size_t>(k)]] = tau[k];
    }
}

// 一步控制：tau = g_hat(q) + Kp*(q_ref-q) + Kd*(qd_ref-qd)，限幅后下发并推进一个控制周期
struct StepOut {
    ArmVector q;
    ArmVector qd;
    ArmVector tau;
    ArmVector tau_g;
};

StepOut control_step(panda::PandaScene& scene, const GravityEval& grav,
                     const ArmVector& q_ref, const ArmVector& qd_ref)
{
    StepOut out;
    out.q = scene.arm_q();
    out.qd = scene.arm_qd();
    out.tau_g = grav.at(out.q);
    out.tau = out.tau_g + kKp * (q_ref - out.q) + kKd * (qd_ref - out.qd);
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const double lim = torque_limit(scene, k);
        out.tau[k] = std::clamp(out.tau[k], -lim, lim);
    }
    apply_tau(scene, out.tau);
    scene.step(scene.substeps);
    if (scene.data->ncon != 0) {
        throw std::runtime_error("力矩控制扫动过程中出现接触，当前姿态不安全");
    }
    return out;
}

void reset_home(panda::PandaScene& scene)
{
    scene.reset();
    for (int aid : scene.gripper_ctrl_adr) {
        scene.data->ctrl[aid] = scene.home_ctrl[static_cast<size_t>(aid)];
    }
}

// 单关节恒速扫动：稳定 -> 斜坡 -> 巡航，返回巡航稳态段采样
void run_sweep(panda::PandaScene& scene, const GravityEval& grav, int joint, int dir,
               double speed, std::vector<SweepSample>& out)
{
    const double dt = scene.control_period;
    reset_home(scene);
    ArmVector q_ref = scene.home_q;
    ArmVector qd_ref = ArmVector::Zero();

    const int hold_ticks = static_cast<int>(std::lround(kHoldTime / dt));
    for (int t = 0; t < hold_ticks; ++t) {
        control_step(scene, grav, q_ref, qd_ref);
    }

    // 速度斜坡 0 -> dir*speed（余弦平滑：两端速度斜率即加速度为零，减小激励）
    const int ramp_ticks = static_cast<int>(std::lround(kRampTime / dt));
    for (int t = 0; t < ramp_ticks; ++t) {
        const double s = static_cast<double>(t + 1) / static_cast<double>(ramp_ticks);
        qd_ref[joint] = dir * speed * 0.5 * (1.0 - std::cos(kPi * s));
        q_ref[joint] += qd_ref[joint] * dt;
        control_step(scene, grav, q_ref, qd_ref);
    }

    // 匀速巡航（高速段保证足够巡航时长，使 PD 瞬态完全衰减后再采样）
    const double cruise_time = std::max(kSweepAmp / speed, kMinCruiseTime);
    const int cruise_ticks = static_cast<int>(std::lround(cruise_time / dt));
    const double settle_time = std::clamp(0.45 * cruise_time, 0.12, 0.60);
    const int settle_ticks = static_cast<int>(std::lround(settle_time / dt));
    qd_ref[joint] = dir * speed;
    for (int t = 0; t < cruise_ticks; ++t) {
        q_ref[joint] += qd_ref[joint] * dt;
        const StepOut st = control_step(scene, grav, q_ref, qd_ref);
        if (t >= settle_ticks) {
            SweepSample s;
            s.joint = joint;
            s.direction = dir;
            s.speed = speed;
            s.qd = st.qd[joint];
            s.tau_cmd = st.tau[joint];
            s.tau_g = st.tau_g[joint];
            s.tau_f = st.tau[joint] - st.tau_g[joint];
            out.push_back(s);
        }
    }
}

// 换向试验：+v 匀速 -> 线性反向到 -v -> -v 匀速；记录换向前后窗口
void run_reversal(panda::PandaScene& scene, const GravityEval& grav, int joint,
                  std::vector<ReversalSample>& out)
{
    const double dt = scene.control_period;
    const double v = kReversalSpeed;
    reset_home(scene);
    ArmVector q_ref = scene.home_q;
    ArmVector qd_ref = ArmVector::Zero();

    const int hold_ticks = static_cast<int>(std::lround(kHoldTime / dt));
    for (int t = 0; t < hold_ticks; ++t) {
        control_step(scene, grav, q_ref, qd_ref);
    }

    const int ramp_ticks = static_cast<int>(std::lround(kRampTime / dt));
    for (int t = 0; t < ramp_ticks; ++t) {
        const double s = static_cast<double>(t + 1) / static_cast<double>(ramp_ticks);
        qd_ref[joint] = v * s;
        q_ref[joint] += qd_ref[joint] * dt;
        control_step(scene, grav, q_ref, qd_ref);
    }

    const int cruise_ticks = static_cast<int>(std::lround(kReversalAmp / v / dt));
    qd_ref[joint] = v;
    for (int t = 0; t < cruise_ticks; ++t) {
        q_ref[joint] += qd_ref[joint] * dt;
        control_step(scene, grav, q_ref, qd_ref);
    }

    // 换向窗口：反向斜坡前 0.04 s 开始记录，直到反向巡航 0.25 s
    const int pre_ticks = static_cast<int>(std::lround(0.04 / dt));
    const int post_ticks = static_cast<int>(std::lround(0.25 / dt));
    double t_rel = -pre_ticks * dt;

    // 反向斜坡 +v -> -v（余弦平滑，0.1 s 内完成）
    for (int t = 0; t < ramp_ticks; ++t) {
        const double s = static_cast<double>(t + 1) / static_cast<double>(ramp_ticks);
        qd_ref[joint] = v * std::cos(kPi * s);
        q_ref[joint] += qd_ref[joint] * dt;
        const StepOut st = control_step(scene, grav, q_ref, qd_ref);
        ReversalSample r;
        r.joint = joint;
        r.t_rel = t_rel;
        r.qd = st.qd[joint];
        r.tau_f = st.tau[joint] - st.tau_g[joint];
        out.push_back(r);
        t_rel += dt;
    }
    qd_ref[joint] = -v;
    for (int t = 0; t < post_ticks; ++t) {
        q_ref[joint] += qd_ref[joint] * dt;
        const StepOut st = control_step(scene, grav, q_ref, qd_ref);
        ReversalSample r;
        r.joint = joint;
        r.t_rel = t_rel;
        r.qd = st.qd[joint];
        r.tau_f = st.tau[joint] - st.tau_g[joint];
        out.push_back(r);
        t_rel += dt;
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
        const std::filesystem::path run_dir = phase3_dir / "identify_friction";
        std::filesystem::create_directories(run_dir);

        const auto pi_g = load_gravity_params(grav_dir / "gravity_params.csv");

        panda::PandaScene scene;
        scene.load("scenes/panda_pin_torque.xml");
        const mjModel* m = scene.model;

        GravityEval grav;
        grav.m = m;
        grav.scratch = mj_makeData(m);
        grav.info = panda::make_dynamics_model_info(m);
        grav.pi = pi_g;
        mj_resetDataKeyframe(m, grav.scratch, 0);

        std::cout << "== 阶段三 · 摩擦辨识 ==\n";
        std::cout << "场景: scenes/panda_pin_torque.xml（力矩控制），重力前馈来自 "
                     "identify_gravity/gravity_params.csv\n";
        std::cout << "单轴正反向恒速扫动：速度 {";
        for (size_t i = 0; i < kSpeeds.size(); ++i) {
            std::cout << (i ? ", " : "") << fix(kSpeeds[i], 2);
        }
        std::cout << "} rad/s，巡航幅值 " << fix(kSweepAmp, 2) << " rad，斜坡 "
                  << fix(kRampTime, 2) << " s\n";

        // ---- 1) 多速度正反向扫动采样 ----
        std::vector<SweepSample> samples;
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            for (double v : kSpeeds) {
                for (int dir : {1, -1}) {
                    run_sweep(scene, grav, j, dir, v, samples);
                }
            }
        }

        // ---- 2) 逐关节拟合 tau_f = fc*sign(qd) + fv*qd ----
        // 每个 (速度, 方向) 稳态段先取均值作为一个回归条件（共 8 个条件），等权拟合；
        // 再在全部采样点上统计残差。
        FrictionParams fit;
        std::array<double, panda::kNumArmJoints> fit_rms{};
        std::array<double, panda::kNumArmJoints> fit_cond_rms{};
        std::array<double, panda::kNumArmJoints> low_speed_rms{};
        std::array<double, panda::kNumArmJoints> low_speed_max{};
        std::array<double, panda::kNumArmJoints> fc_true{};
        std::array<double, panda::kNumArmJoints> fv_true{};
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            const size_t i = static_cast<size_t>(j);
            std::vector<const SweepSample*> rows;
            for (const SweepSample& s : samples) {
                if (s.joint == j) rows.push_back(&s);
            }
            const int n = static_cast<int>(rows.size());

            const int n_cond = static_cast<int>(kSpeeds.size()) * 2;
            Eigen::MatrixXd A(n_cond, 2);
            Eigen::VectorXd b(n_cond);
            for (int ci = 0; ci < n_cond; ++ci) {
                const double v = kSpeeds[static_cast<size_t>(ci / 2)];
                const int dir = (ci % 2 == 0) ? 1 : -1;
                double sum_qd = 0.0, sum_tf = 0.0;
                int cnt = 0;
                for (const SweepSample* s : rows) {
                    if (std::abs(s->speed - v) < 1e-12 && s->direction == dir) {
                        sum_qd += s->qd;
                        sum_tf += s->tau_f;
                        ++cnt;
                    }
                }
                A(ci, 0) = static_cast<double>(dir);
                A(ci, 1) = cnt > 0 ? sum_qd / cnt : dir * v;
                b[ci] = cnt > 0 ? sum_tf / cnt : 0.0;
            }
            const panda::LeastSquaresResult ls = panda::solve_truncated_svd(A, b, 1e-9);
            fit.fc[i] = ls.x[0];
            fit.fv[i] = ls.x[1];
            fit_cond_rms[i] = ls.residual_rms;

            double sq_all = 0.0, low_sq = 0.0, low_max = 0.0;
            int low_cnt = 0;
            for (const SweepSample* s : rows) {
                const double pred = fit.fc[i] * (s->qd > 0.0 ? 1.0 : -1.0) + fit.fv[i] * s->qd;
                const double e = s->tau_f - pred;
                sq_all += e * e;
                if (std::abs(s->speed - kSpeeds[0]) < 1e-12) {
                    low_sq += e * e;
                    low_max = std::max(low_max, std::abs(e));
                    ++low_cnt;
                }
            }
            fit_rms[i] = n > 0 ? std::sqrt(sq_all / n) : 0.0;
            low_speed_rms[i] = low_cnt > 0 ? std::sqrt(low_sq / low_cnt) : 0.0;
            low_speed_max[i] = low_max;

            fc_true[i] = m->dof_frictionloss[static_cast<size_t>(grav.info.dof_adr[i])];
            fv_true[i] = m->dof_damping[static_cast<size_t>(grav.info.dof_adr[i])];
        }

        // ---- 3) 换向试验（每关节一次 +v -> -v 连续换向）----
        std::vector<ReversalSample> rev_samples;
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            const size_t jj = static_cast<size_t>(j);
            const size_t start = rev_samples.size();
            run_reversal(scene, grav, j, rev_samples);
            const size_t end = rev_samples.size();
            // 模型预测
            for (size_t k = start; k < end; ++k) {
                const double qd = rev_samples[k].qd;
                const double sgn = qd > 1e-9 ? 1.0 : (qd < -1e-9 ? -1.0 : 0.0);
                rev_samples[k].tau_pred = fit.fc[jj] * sgn + fit.fv[jj] * qd;
                rev_samples[k].err = rev_samples[k].tau_f - rev_samples[k].tau_pred;
            }
        }

        struct RevMetrics {
            double rms = 0.0;
            double max_abs = 0.0;
            double stick_ms = 0.0;
            double zero_t = 0.0;
        };
        std::array<RevMetrics, panda::kNumArmJoints> rev{};
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            std::vector<const ReversalSample*> js;
            for (const ReversalSample& r : rev_samples) {
                if (r.joint == j) js.push_back(&r);
            }
            // 找 qd 首次由正变负的时刻
            double zero_t = js.front()->t_rel;
            for (size_t k = 1; k < js.size(); ++k) {
                if (js[k - 1]->qd > 0.0 && js[k]->qd <= 0.0) {
                    zero_t = js[k]->t_rel;
                    break;
                }
            }
            rev[j].zero_t = zero_t;
            const double half_win = 0.1;  // 零速前后 ±0.1 s
            double sq = 0.0, mx = 0.0;
            int cnt = 0;
            for (const ReversalSample* r : js) {
                if (std::abs(r->t_rel - zero_t) <= half_win) {
                    sq += r->err * r->err;
                    mx = std::max(mx, std::abs(r->err));
                    ++cnt;
                }
            }
            rev[j].rms = cnt > 0 ? std::sqrt(sq / cnt) : 0.0;
            rev[j].max_abs = mx;
            // 粘滞时长：|qd| < 5e-3 rad/s 且位于零速附近（零速前后各 0.1 s 内）的连续时长
            double stick_start = -1.0, stick_end = -1.0;
            for (const ReversalSample* r : js) {
                if (std::abs(r->t_rel - zero_t) <= half_win && std::abs(r->qd) < 5e-3) {
                    if (stick_start < 0.0) stick_start = r->t_rel;
                    stick_end = r->t_rel;
                }
            }
            rev[j].stick_ms = (stick_start >= 0.0) ? (stick_end - stick_start) * 1000.0 : 0.0;
        }

        // ---- 4) 输出 ----
        {
            std::ofstream out(run_dir / "identified_friction.csv");
            out << "joint,fc_nm,fv_nms_rad\n";
            out << std::setprecision(12);
            for (int j = 0; j < panda::kNumArmJoints; ++j) {
                out << (j + 1) << "," << fit.fc[static_cast<size_t>(j)] << ","
                    << fit.fv[static_cast<size_t>(j)] << "\n";
            }
        }
        {
            std::ofstream out(run_dir / "sweep_samples.csv");
            out << "joint,direction,speed_rad_s,qd_rad_s,tau_cmd_nm,tau_grav_hat_nm,tau_f_nm\n";
            out << std::fixed << std::setprecision(8);
            for (const SweepSample& s : samples) {
                out << (s.joint + 1) << "," << s.direction << "," << s.speed << "," << s.qd << ","
                    << s.tau_cmd << "," << s.tau_g << "," << s.tau_f << "\n";
            }
        }
        {
            std::ofstream out(run_dir / "reversal_samples.csv");
            out << "joint,t_rel_s,qd_rad_s,tau_f_nm,tau_pred_nm,err_nm\n";
            out << std::fixed << std::setprecision(8);
            for (const ReversalSample& r : rev_samples) {
                out << (r.joint + 1) << "," << r.t_rel << "," << r.qd << "," << r.tau_f << ","
                    << r.tau_pred << "," << r.err << "\n";
            }
        }

        double fc_err_max = 0.0, fv_err_max = 0.0;
        double fit_rms_all = 0.0, low_rms_all = 0.0;
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            fc_err_max = std::max(fc_err_max, std::abs(fit.fc[static_cast<size_t>(j)] - fc_true[j]));
            fv_err_max = std::max(fv_err_max, std::abs(fit.fv[static_cast<size_t>(j)] - fv_true[j]));
            fit_rms_all = std::max(fit_rms_all, fit_rms[j]);
            low_rms_all = std::max(low_rms_all, low_speed_rms[j]);
        }
        double rev_rms_max = 0.0, rev_max_max = 0.0;
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            rev_rms_max = std::max(rev_rms_max, rev[j].rms);
            rev_max_max = std::max(rev_max_max, rev[j].max_abs);
        }

        {
            std::ofstream js(run_dir / "summary.json");
            js << "{\n";
            js << "  \"experiment\": \"friction_identification\",\n";
            js << "  \"scene\": \"scenes/panda_pin_torque.xml\",\n";
            js << "  \"gravity_params_source\": \"runs/phase3/identify_gravity/gravity_params.csv\",\n";
            js << "  \"speeds_rad_s\": [0.05, 0.1, 0.2, 0.4],\n";
            js << "  \"sweep_amplitude_rad\": " << panda::json_num(kSweepAmp) << ",\n";
            js << "  \"sweep_samples\": " << samples.size() << ",\n";
            js << "  \"fc_est_nm\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(fit.fc[static_cast<size_t>(j)]);
            js << "],\n  \"fc_true_nm\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(fc_true[j]);
            js << "],\n  \"fv_est_nms_rad\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(fit.fv[static_cast<size_t>(j)]);
            js << "],\n  \"fv_true_nms_rad\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(fv_true[j]);
            js << "],\n  \"fit_rms_nm\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(fit_rms[j]);
            js << "],\n  \"low_speed_rms_nm\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(low_speed_rms[j]);
            js << "],\n  \"low_speed_max_nm\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(low_speed_max[j]);
            js << "],\n  \"reversal\": {\n";
            js << "    \"speed_rad_s\": " << panda::json_num(kReversalSpeed) << ",\n";
            js << "    \"window_half_width_s\": 0.1,\n";
            js << "    \"rms_nm\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(rev[j].rms);
            js << "],\n    \"max_abs_nm\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(rev[j].max_abs);
            js << "],\n    \"stick_ms\": [";
            for (int j = 0; j < panda::kNumArmJoints; ++j)
                js << (j ? ", " : "") << panda::json_num(rev[j].stick_ms);
            js << "]\n  },\n";
            js << "  \"fc_max_abs_err_nm\": " << panda::json_num(fc_err_max) << ",\n";
            js << "  \"fv_max_abs_err_nms_rad\": " << panda::json_num(fv_err_max) << ",\n";
            js << "  \"fit_rms_max_nm\": " << panda::json_num(fit_rms_all) << ",\n";
            js << "  \"low_speed_rms_max_nm\": " << panda::json_num(low_rms_all) << ",\n";
            js << "  \"reversal_rms_max_nm\": " << panda::json_num(rev_rms_max) << ",\n";
            js << "  \"reversal_max_abs_nm\": " << panda::json_num(rev_max_max) << "\n";
            js << "}\n";
        }

        // ---- 5) 控制台输出 ----
        std::cout << "扫动采样 " << samples.size() << " 个（巡航稳态段）\n";
        std::cout << "关节    fc估计   fc真实   误差 |  fv估计  fv真实   误差 | 拟合RMS  低速RMS  换向RMS  换向峰值  粘滞ms\n";
        for (int j = 0; j < panda::kNumArmJoints; ++j) {
            const size_t i = static_cast<size_t>(j);
            std::cout << " J" << (j + 1) << "   " << std::setw(8) << fix(fit.fc[i], 4) << " "
                      << std::setw(8) << fix(fc_true[j], 4) << " " << std::setw(8)
                      << fix(fit.fc[i] - fc_true[j], 4) << " | " << std::setw(8)
                      << fix(fit.fv[i], 4) << " " << std::setw(8) << fix(fv_true[j], 4) << " "
                      << std::setw(8) << fix(fit.fv[i] - fv_true[j], 4) << " | " << std::setw(8)
                      << fix(fit_rms[i], 4) << " " << std::setw(8) << fix(low_speed_rms[i], 4)
                      << " " << std::setw(8) << fix(rev[j].rms, 4) << " " << std::setw(8)
                      << fix(rev[j].max_abs, 4) << " " << std::setw(7) << fix(rev[j].stick_ms, 1)
                      << "\n";
        }
        std::cout << "fc 最大误差 " << fix(fc_err_max, 4) << " N·m，fv 最大误差 "
                  << fix(fv_err_max, 4) << " N·m·s/rad，拟合 RMS 最大 " << fix(fit_rms_all, 4)
                  << " N·m，低速 RMS 最大 " << fix(low_rms_all, 4) << " N·m\n";
        std::cout << "换向残差（零速前后 ±0.1 s）RMS 最大 " << fix(rev_rms_max, 4)
                  << " N·m，峰值 " << fix(rev_max_max, 4) << " N·m\n";
        std::cout << "输出目录: " << run_dir.string() << "\n";

        const std::filesystem::path plotter =
            pkg_root / "Function" / "identify_friction" / "plot_friction.py";
        if (std::filesystem::exists(plotter)) {
            std::cout << std::flush;
            const std::string cmd = "py \"" + plotter.string() + "\" \"" + run_dir.string() + "\"";
            if (std::system(cmd.c_str()) != 0) {
                std::cout << "[warn] 自动绘图失败，可手动运行: py \"" << plotter.string() << "\"\n";
            }
        }

        mj_deleteData(grav.scratch);

        const bool ok = std::isfinite(fc_err_max) && fc_err_max < 0.1 && fv_err_max < 0.1 &&
                        fit_rms_all < 0.05 && low_rms_all < 0.1;
        std::cout << (ok ? "\n[PASS] 摩擦辨识完成，库仑/黏性参数与拟合残差达标\n"
                         : "\n[FAIL] 摩擦辨识误差过大\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}

// 阶段三 · 拖动与释放。
//
// 在力矩控制场景（scenes/panda_pin_torque.xml）下，用辨识得到的重力/摩擦参数构造拖动基线：
//   tau_cmd = g_hat(q) + alpha * tau_f_hat(qd) - D * qd
// 在销尖施加可重复的梯形外力脉冲（沿 -z 向下，F0=3.5 N：0.15 s 上升、0.40 s 保持、
// 0.10 s 下降，随后 0.60 s 释放观察），比较 4 组 (alpha, D) 配置：
//   gravity_only       (0.0, 0)   仅重力补偿
//   friction_half      (0.5, 0)   50% 摩擦补偿
//   friction_full      (1.0, 0)   100% 摩擦补偿（无阻尼）
//   friction_damping   (1.0, 15)  100% 摩擦补偿 + 阻尼 D=15 N·m·s/rad
// 记录：起动外力（销尖速度首次超过 2 mm/s 时的外力）、保持末段稳态速度、
//       撤力后漂移、撤力后最大速度/残余速度/稳定时间/速度反向次数（振荡指标）。
//
// 真实参数与辨识参数分开保存：本指令只读取 identify_gravity / identify_friction 的估计参数。
//
// 运行：build\bin\panda_drag_test.exe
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

constexpr double kForceN = 3.5;          // 外力幅值 N（方向 -z）
constexpr double kRampUp = 0.15;         // 力上升 s
constexpr double kHold = 0.40;           // 力保持 s
constexpr double kRampDown = 0.10;       // 力下降 s
constexpr double kPost = 0.60;           // 撤力后观察 s
constexpr double kBreakawaySpeed = 0.002;  // 起动判定销尖速度阈值 m/s
constexpr double kSettleSpeed = 0.002;     // 稳定判定销尖速度阈值 m/s
constexpr double kTipMinZ = 0.08;          // 安全保护：销尖最低高度 m
constexpr double kJointLimitMargin = 0.05; // 安全保护：关节限位余量 rad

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

FrictionParams load_friction_params(const std::filesystem::path& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("找不到摩擦辨识参数 " + path.string() +
                                 "，请先运行 panda_identify_friction");
    }
    FrictionParams fp;
    std::string line;
    std::getline(in, line);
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

struct DragConfig {
    std::string name;
    double alpha = 0.0;
    double damping = 0.0;
};

double force_profile(double t)
{
    if (t < kRampUp) return kForceN * (t / kRampUp);
    if (t < kRampUp + kHold) return kForceN;
    if (t < kRampUp + kHold + kRampDown) {
        return kForceN * (1.0 - (t - kRampUp - kHold) / kRampDown);
    }
    return 0.0;
}

struct DragRow {
    double t = 0.0;
    double force = 0.0;
    Eigen::Vector3d tip_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d tip_vel = Eigen::Vector3d::Zero();
    ArmVector q = ArmVector::Zero();
    ArmVector qd = ArmVector::Zero();
    ArmVector tau = ArmVector::Zero();
};

struct DragMetrics {
    double breakaway_force = 0.0;
    double steady_tip_speed = 0.0;
    double release_tip_speed = 0.0;
    double post_drift = 0.0;
    double post_max_speed = 0.0;
    double post_end_speed = 0.0;
    double settle_time = -1.0;  // -1 表示观察窗内未稳定
    int velocity_reversals = 0;
    bool safety_stopped = false;
    std::string safety_reason;
    double final_tip_z = 0.0;
};

DragMetrics analyze(const std::vector<DragRow>& rows, double t_release)
{
    DragMetrics m;
    const Eigen::Vector3d fdir(0.0, 0.0, -1.0);

    // 起动外力：销尖速度首次超过阈值
    for (const DragRow& r : rows) {
        if (r.tip_vel.norm() > kBreakawaySpeed) {
            m.breakaway_force = r.force;
            break;
        }
    }

    // 稳态速度：保持段最后 0.15 s 平均销尖速度
    double sum_v = 0.0;
    int cnt_v = 0;
    const double t_steady_start = kRampUp + kHold - 0.15;
    const double t_hold_end = kRampUp + kHold;
    Eigen::Vector3d p_release = rows.back().tip_pos;
    double v_release = 0.0;
    for (const DragRow& r : rows) {
        if (r.t >= t_steady_start && r.t <= t_hold_end) {
            sum_v += r.tip_vel.norm();
            ++cnt_v;
        }
        if (r.t <= t_release) {
            p_release = r.tip_pos;
            v_release = r.tip_vel.norm();
        }
    }
    m.steady_tip_speed = cnt_v > 0 ? sum_v / cnt_v : 0.0;
    m.release_tip_speed = v_release;

    // 撤力后指标
    bool first = true;
    double prev_vz = 0.0;
    double settle_candidate = -1.0;
    bool settled = false;
    for (const DragRow& r : rows) {
        if (r.t < t_release) continue;
        const double v = r.tip_vel.norm();
        m.post_max_speed = std::max(m.post_max_speed, v);
        m.post_end_speed = v;
        const double vz = r.tip_vel.dot(fdir);
        if (!first) {
            if ((prev_vz > 1e-3 && vz < -1e-3) || (prev_vz < -1e-3 && vz > 1e-3)) {
                ++m.velocity_reversals;
            }
        }
        prev_vz = vz;
        first = false;
        if (v < kSettleSpeed) {
            if (settle_candidate < 0.0) settle_candidate = r.t;
            // 连续保持 0.05 s 低于阈值则视为稳定
            if (r.t - settle_candidate >= 0.05) {
                settled = true;
                m.settle_time = settle_candidate - t_release;
                break;
            }
        } else {
            settle_candidate = -1.0;
        }
    }
    if (!settled) m.settle_time = -1.0;

    m.post_drift = (rows.back().tip_pos - p_release).norm();
    m.final_tip_z = rows.back().tip_pos.z();
    return m;
}

}  // namespace

int main()
{
    init_console_utf8();
    try {
        const std::filesystem::path pkg_root(PANDA_ASSEMBLY_ROOT);
        const std::filesystem::path phase3_dir = pkg_root / "runs" / "phase3";
        const auto pi_g = load_gravity_params(phase3_dir / "identify_gravity" / "gravity_params.csv");
        const FrictionParams fp =
            load_friction_params(phase3_dir / "identify_friction" / "identified_friction.csv");
        const std::filesystem::path run_dir = phase3_dir / "drag_test";
        std::filesystem::create_directories(run_dir);

        panda::PandaScene scene;
        scene.load("scenes/panda_pin_torque.xml");
        const mjModel* m = scene.model;

        GravityEval grav;
        grav.m = m;
        grav.scratch = mj_makeData(m);
        grav.info = panda::make_dynamics_model_info(m);
        grav.pi = pi_g;
        mj_resetDataKeyframe(m, grav.scratch, 0);

        const int pin_body_id = mj_name2id(m, mjOBJ_BODY, "pin");
        if (pin_body_id < 0) throw std::runtime_error("模型中找不到 pin 刚体");
        const int site_id = scene.tool_site_id;

        const std::array<DragConfig, 4> configs{{
            {"gravity_only", 0.0, 0.0},
            {"friction_half", 0.5, 0.0},
            {"friction_full", 1.0, 0.0},
            {"friction_damping", 1.0, 15.0},
        }};
        const double t_release = kRampUp + kHold + kRampDown;
        const double t_total = t_release + kPost;

        std::cout << "== 阶段三 · 拖动与释放 ==\n";
        std::cout << "场景: scenes/panda_pin_torque.xml；tau_cmd = g_hat(q) + alpha*tau_f_hat(qd) - D*qd\n";
        std::cout << "销尖外力脉冲: F0=" << fix(kForceN, 2) << " N 沿 -z，上升 " << fix(kRampUp, 2)
                  << " s / 保持 " << fix(kHold, 2) << " s / 下降 " << fix(kRampDown, 2)
                  << " s，撤力后观察 " << fix(kPost, 2) << " s\n\n";

        struct ConfigResult {
            DragConfig cfg;
            DragMetrics metrics;
        };
        std::vector<ConfigResult> results;

        for (const DragConfig& cfg : configs) {
            scene.reset();
            mjData* d = scene.data;
            for (int aid : scene.gripper_ctrl_adr) {
                d->ctrl[aid] = scene.home_ctrl[static_cast<size_t>(aid)];
            }
            // 初始重力补偿（此时速度为 0，摩擦/阻尼补偿均为 0）
            {
                const ArmVector tg = grav.at(scene.arm_q());
                for (int k = 0; k < panda::kNumArmJoints; ++k) {
                    const int aid = scene.arm_ctrl_adr[static_cast<size_t>(k)];
                    const double lim = 0.98 * m->actuator_forcerange[2 * aid + 1];
                    d->ctrl[aid] = std::clamp(tg[k], -lim, lim);
                }
            }
            mj_forward(m, d);

            std::vector<DragRow> rows;
            const int ticks = static_cast<int>(std::lround(t_total / scene.control_period));
            rows.reserve(static_cast<size_t>(ticks));
            DragMetrics extra;
            bool safety_stopped = false;
            std::vector<double> jacp_full(3 * static_cast<size_t>(m->nv), 0.0);
            std::vector<double> jacr_full(3 * static_cast<size_t>(m->nv), 0.0);

            for (int tick = 0; tick < ticks; ++tick) {
                const double t = tick * scene.control_period;
                mj_forward(m, d);  // 刷新运动学，供外力施加与销尖速度计算

                // 外力脉冲：销尖沿 -z，施加在 pin 刚体的 pin_tip 点上
                for (int i = 0; i < m->nv; ++i) d->qfrc_applied[i] = 0.0;
                const double f_mag = force_profile(t);
                if (f_mag > 0.0) {
                    const double fvec[3] = {0.0, 0.0, -f_mag};
                    const double tq0[3] = {0.0, 0.0, 0.0};
                    const double point[3] = {d->site_xpos[3 * site_id + 0],
                                             d->site_xpos[3 * site_id + 1],
                                             d->site_xpos[3 * site_id + 2]};
                    mj_applyFT(m, d, fvec, tq0, point, pin_body_id, d->qfrc_applied);
                }

                const ArmVector q = scene.arm_q();
                const ArmVector qd = scene.arm_qd();
                const ArmVector tau_g = grav.at(q);
                ArmVector tau = tau_g + cfg.alpha * panda::friction_compensation(fp, qd) -
                                cfg.damping * qd;
                for (int k = 0; k < panda::kNumArmJoints; ++k) {
                    const size_t i = static_cast<size_t>(k);
                    const int aid = scene.arm_ctrl_adr[i];
                    const double lim = 0.98 * m->actuator_forcerange[2 * aid + 1];
                    tau[k] = std::clamp(tau[k], -lim, lim);
                    d->ctrl[aid] = tau[k];
                }

                // 记录当前控制时刻状态（与所施加力矩/外力对应）
                DragRow row;
                row.t = t;
                row.force = f_mag;
                row.tip_pos = Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * site_id);
                // 销尖速度：site 雅可比 * 广义速度
                mj_jacSite(m, d, jacp_full.data(), jacr_full.data(), site_id);
                Eigen::Vector3d v = Eigen::Vector3d::Zero();
                for (int i = 0; i < m->nv; ++i) {
                    v.x() += jacp_full[static_cast<size_t>(i)] * d->qvel[i];
                    v.y() += jacp_full[static_cast<size_t>(m->nv + i)] * d->qvel[i];
                    v.z() += jacp_full[static_cast<size_t>(2 * m->nv + i)] * d->qvel[i];
                }
                row.tip_vel = v;
                row.q = q;
                row.qd = qd;
                row.tau = tau;
                rows.push_back(row);

                scene.step(scene.substeps);

                // 安全保护
                if (d->ncon != 0) {
                    safety_stopped = true;
                    extra.safety_reason = "contact";
                    break;
                }
                if (d->site_xpos[3 * site_id + 2] < kTipMinZ) {
                    safety_stopped = true;
                    extra.safety_reason = "tip_below_min_z";
                    break;
                }
                bool near_limit = false;
                for (int k = 0; k < panda::kNumArmJoints; ++k) {
                    const size_t i = static_cast<size_t>(k);
                    const double qk = d->qpos[scene.arm_qpos_adr[i]];
                    if (qk < scene.arm_q_min[i] + kJointLimitMargin ||
                        qk > scene.arm_q_max[i] - kJointLimitMargin) {
                        near_limit = true;
                        break;
                    }
                }
                if (near_limit) {
                    safety_stopped = true;
                    extra.safety_reason = "joint_limit";
                    break;
                }
            }

            DragMetrics met = analyze(rows, t_release);
            met.safety_stopped = safety_stopped;
            met.safety_reason = extra.safety_reason;

            // 每配置时序 CSV
            const std::string csv_name = "drag_" + cfg.name + ".csv";
            {
                std::ofstream out(run_dir / csv_name);
                out << "t_s,force_n,tip_x_m,tip_y_m,tip_z_m,tip_vx_m_s,tip_vy_m_s,tip_vz_m_s,"
                       "tip_speed_m_s";
                for (int j = 0; j < 7; ++j) out << ",q" << (j + 1);
                for (int j = 0; j < 7; ++j) out << ",qd" << (j + 1);
                for (int j = 0; j < 7; ++j) out << ",tau" << (j + 1);
                out << "\n" << std::fixed << std::setprecision(6);
                for (const DragRow& r : rows) {
                    out << r.t << "," << r.force << "," << r.tip_pos.x() << "," << r.tip_pos.y()
                        << "," << r.tip_pos.z() << "," << r.tip_vel.x() << "," << r.tip_vel.y()
                        << "," << r.tip_vel.z() << "," << r.tip_vel.norm();
                    for (int j = 0; j < 7; ++j) out << "," << r.q[j];
                    for (int j = 0; j < 7; ++j) out << "," << r.qd[j];
                    for (int j = 0; j < 7; ++j) out << "," << r.tau[j];
                    out << "\n";
                }
            }

            results.push_back({cfg, met});
            std::cout << "[" << cfg.name << "] alpha=" << fix(cfg.alpha, 1)
                      << " D=" << fix(cfg.damping, 1) << " N·m·s/rad\n";
            std::cout << "  起动外力 " << fix(met.breakaway_force, 3) << " N，稳态销尖速度 "
                      << fix(met.steady_tip_speed, 4) << " m/s，撤力后漂移 "
                      << fix(met.post_drift, 4) << " m，最大速度 "
                      << fix(met.post_max_speed, 4) << " m/s，末端速度 "
                      << fix(met.post_end_speed, 4) << " m/s，稳定时间 "
                      << (met.settle_time >= 0.0 ? fix(met.settle_time, 3) + " s" : std::string("窗内未稳定"))
                      << "，速度反向 " << met.velocity_reversals << " 次";
            if (met.safety_stopped) {
                std::cout << "，安全保护停止(" << met.safety_reason << ")";
            }
            std::cout << "\n";
        }

        // 汇总 JSON
        {
            std::ofstream js(run_dir / "summary.json");
            js << "{\n";
            js << "  \"experiment\": \"drag_and_release\",\n";
            js << "  \"scene\": \"scenes/panda_pin_torque.xml\",\n";
            js << "  \"force\": {\"magnitude_n\": " << panda::json_num(kForceN)
               << ", \"direction\": [0, 0, -1], \"ramp_up_s\": " << panda::json_num(kRampUp)
               << ", \"hold_s\": " << panda::json_num(kHold)
               << ", \"ramp_down_s\": " << panda::json_num(kRampDown)
               << ", \"release_time_s\": " << panda::json_num(t_release)
               << ", \"post_window_s\": " << panda::json_num(kPost) << "},\n";
            js << "  \"configs\": [\n";
            for (size_t ci = 0; ci < results.size(); ++ci) {
                const DragConfig& c = results[ci].cfg;
                const DragMetrics& mt = results[ci].metrics;
                js << "    {\"name\": \"" << c.name << "\", \"alpha\": " << panda::json_num(c.alpha)
                   << ", \"damping_nms_rad\": " << panda::json_num(c.damping)
                   << ", \"csv\": \"drag_" << c.name << ".csv\""
                   << ", \"breakaway_force_n\": " << panda::json_num(mt.breakaway_force)
                   << ", \"steady_tip_speed_m_s\": " << panda::json_num(mt.steady_tip_speed)
                   << ", \"release_tip_speed_m_s\": " << panda::json_num(mt.release_tip_speed)
                   << ", \"post_release_drift_m\": " << panda::json_num(mt.post_drift)
                   << ", \"post_release_max_speed_m_s\": " << panda::json_num(mt.post_max_speed)
                   << ", \"post_release_end_speed_m_s\": " << panda::json_num(mt.post_end_speed)
                   << ", \"post_release_settle_time_s\": " << panda::json_num(mt.settle_time)
                   << ", \"post_release_velocity_reversals\": " << mt.velocity_reversals
                   << ", \"safety_stopped\": " << (mt.safety_stopped ? "true" : "false")
                   << ", \"safety_reason\": \"" << mt.safety_reason << "\""
                   << ", \"final_tip_z_m\": " << panda::json_num(mt.final_tip_z) << "}"
                   << (ci + 1 < results.size() ? "," : "") << "\n";
            }
            js << "  ]\n}\n";
        }

        std::cout << "\n输出目录: " << run_dir.string() << "\n";
        const std::filesystem::path plotter = pkg_root / "Function" / "drag_test" / "plot_drag.py";
        if (std::filesystem::exists(plotter)) {
            std::cout << std::flush;
            const std::string cmd = "py \"" + plotter.string() + "\" \"" + run_dir.string() + "\"";
            if (std::system(cmd.c_str()) != 0) {
                std::cout << "[warn] 自动绘图失败，可手动运行: py \"" << plotter.string() << "\"\n";
            }
        }

        mj_deleteData(grav.scratch);

        // 判定：仅重力补偿时应能起动并在撤力后停止；全摩擦补偿无阻尼时应持续漂移；
        // 加入阻尼后漂移显著减小且能稳定。
        bool ok = true;
        std::string fail_reason;
        if (results.size() == 4) {
            const DragMetrics& g = results[0].metrics;
            const DragMetrics& f = results[2].metrics;
            const DragMetrics& fd = results[3].metrics;
            if (g.steady_tip_speed <= kBreakawaySpeed) {
                ok = false;
                fail_reason = "仅重力补偿时未产生明显拖动";
            } else if (g.post_end_speed > kBreakawaySpeed) {
                ok = false;
                fail_reason = "仅重力补偿时撤力后未停止";
            } else if (!(f.post_drift > g.post_drift * 1.5)) {
                ok = false;
                fail_reason = "全摩擦补偿无阻尼时未体现更大漂移";
            } else if (!(fd.post_drift < f.post_drift * 0.5)) {
                ok = false;
                fail_reason = "加入阻尼后漂移未明显减小";
            }
        }
        std::cout << (ok ? "\n[PASS] 拖动与释放测试完成，各组响应差异符合预期\n"
                         : "\n[FAIL] " + fail_reason + "\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}

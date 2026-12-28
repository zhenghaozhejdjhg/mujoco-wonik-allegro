// 阶段一 · 自由空间轨迹跟踪：直线 / 圆形 / 8 字（销尖工具系）。
//
// 控制回路（对应开发文档 3.2 每个控制周期）：
// 1. 读取同一仿真时刻的关节状态、销尖位姿；
// 2. 计算期望轨迹位姿与误差，用阻尼最小二乘（DLS）得到关节速度指令；
// 3. 积分得到关节位置目标，经位置执行器接口写入 ctrl；
// 4. 推进 4 个 0.5 ms 物理步（控制周期 2 ms）。
//
// 输出（panda_assembly/runs/phase1/trajectories/）：
// - <name>_log.csv   逐控制周期记录（C++ 直接写出）
// - summary.json     各轨迹统计指标
// - <name>.png       由同目录 plot_logs.py（Matplotlib）根据 CSV 生成
//
// 运行：
//     build\bin\panda_track_trajectories.exe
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
#include "control/kinematics.h"
#include "simulation/scene.h"

namespace {

using panda::ArmVector;
using panda::Jacobian;
using panda::PandaScene;
using panda::PoseError;
using panda::ToolPose;
using panda::Twist;

constexpr double kPi = 3.14159265358979323846;

// 控制增益（阶段一基线，阶段二再做逆解方法对比）
constexpr double kKpPos = 40.0;     // 1/s
constexpr double kKpRot = 20.0;     // 1/s
constexpr double kDlsDamping = 0.05;
constexpr double kDqMaxRadS = 1.5;  // 关节速度指令限幅 rad/s

struct Trajectory {
    std::string name;
    std::string label;
    double duration = 0.0;
    // 输入时间 t，输出期望销尖位置、线速度与姿态
    std::function<void(double, Eigen::Vector3d&, Eigen::Vector3d&, Eigen::Matrix3d&)> eval;
};

struct Sample {
    double t = 0.0;
    Eigen::Vector3d p_des = Eigen::Vector3d::Zero();
    Eigen::Vector3d p_act = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_des = Eigen::Vector3d::Zero();
    Eigen::Vector3d e_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d e_rot = Eigen::Vector3d::Zero();
    ArmVector q = ArmVector::Zero();
    ArmVector q_ref = ArmVector::Zero();
    ArmVector qd = ArmVector::Zero();
    int clipped = 0;
};

struct Metrics {
    std::string name;
    std::string label;
    double duration_s = 0.0;
    int control_cycles = 0;
    double rms_pos_err_mm = 0.0;
    double max_pos_err_mm = 0.0;
    double p95_pos_err_mm = 0.0;
    double rms_ori_err_deg = 0.0;
    double max_ori_err_deg = 0.0;
    double peak_abs_qd_rad_s = 0.0;
    std::array<double, panda::kNumArmJoints> peak_abs_qd_per_joint{};
    int joint_limit_violations_cmd = 0;
    int joint_limit_violations_measured = 0;
    int velocity_clip_cycles = 0;
};

// 五次平滑起停：返回 (s, ds/dtau)，tau 截断到 [0, 1]
void smoothstep(double tau, double& s, double& ds)
{
    tau = std::clamp(tau, 0.0, 1.0);
    s = tau * tau * (3.0 - 2.0 * tau);
    ds = 6.0 * tau * (1.0 - tau);
}

std::vector<Trajectory> build_trajectories(const Eigen::Vector3d& p0, const Eigen::Matrix3d& R0)
{
    std::vector<Trajectory> trajs;

    // 1) 直线：沿 +x 平移 0.12 m，4.0 s
    {
        const Eigen::Vector3d delta(0.12, 0.0, 0.0);
        const double T = 4.0;
        Trajectory traj;
        traj.name = "line";
        traj.label = "Line: +0.12 m along x, 4.0 s";
        traj.duration = T;
        traj.eval = [p0, R0, delta, T](double t, Eigen::Vector3d& p, Eigen::Vector3d& v,
                                       Eigen::Matrix3d& R) {
            double s = 0.0, ds = 0.0;
            smoothstep(t / T, s, ds);
            p = p0 + s * delta;
            v = delta * (ds / T);
            R = R0;
        };
        trajs.push_back(traj);
    }

    // 2) 圆形：水平面半径 0.08 m 整圆，平移圆心使起点为 p0，4.0 s
    {
        const double r = 0.08;
        const Eigen::Vector3d center = p0 - Eigen::Vector3d(r, 0.0, 0.0);
        const double T = 4.0;
        Trajectory traj;
        traj.name = "circle";
        traj.label = "Circle: r=0.08 m horizontal, 4.0 s";
        traj.duration = T;
        traj.eval = [R0, r, center, T](double t, Eigen::Vector3d& p, Eigen::Vector3d& v,
                                       Eigen::Matrix3d& R) {
            double s = 0.0, ds = 0.0;
            smoothstep(t / T, s, ds);
            const double phi = 2.0 * kPi * s;
            const double dphi = 2.0 * kPi * ds / T;
            p = center + r * Eigen::Vector3d(std::cos(phi), std::sin(phi), 0.0);
            v = r * dphi * Eigen::Vector3d(-std::sin(phi), std::cos(phi), 0.0);
            R = R0;
        };
        trajs.push_back(traj);
    }

    // 3) 8 字（Gerono 双纽线）：x = A sin(theta), y = B sin(2 theta)，6.0 s
    {
        const double A = 0.07;
        const double B = 0.035;
        const double T = 6.0;
        Trajectory traj;
        traj.name = "fig8";
        traj.label = "Figure-8: A=0.07 m, B=0.035 m, 6.0 s";
        traj.duration = T;
        traj.eval = [p0, R0, A, B, T](double t, Eigen::Vector3d& p, Eigen::Vector3d& v,
                                      Eigen::Matrix3d& R) {
            double s = 0.0, ds = 0.0;
            smoothstep(t / T, s, ds);
            const double theta = 2.0 * kPi * s;
            const double dtheta = 2.0 * kPi * ds / T;
            p = p0 + Eigen::Vector3d(A * std::sin(theta), B * std::sin(2.0 * theta), 0.0);
            v = Eigen::Vector3d(A * std::cos(theta), 2.0 * B * std::cos(2.0 * theta), 0.0) * dtheta;
            R = R0;
        };
        trajs.push_back(traj);
    }

    return trajs;
}

double percentile(std::vector<double> values, double q)
{
    std::sort(values.begin(), values.end());
    const double pos = q * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

void write_log_csv(const std::filesystem::path& path, const std::vector<Sample>& log)
{
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("无法写入 " + path.string());
    }
    out << "t_s,"
           "p_des_x,p_des_y,p_des_z,"
           "p_act_x,p_act_y,p_act_z,"
           "v_des_x,v_des_y,v_des_z,"
           "e_pos_x,e_pos_y,e_pos_z,"
           "e_rot_x,e_rot_y,e_rot_z,"
           "q_j1,q_j2,q_j3,q_j4,q_j5,q_j6,q_j7,"
           "q_ref_j1,q_ref_j2,q_ref_j3,q_ref_j4,q_ref_j5,q_ref_j6,q_ref_j7,"
           "qd_j1,qd_j2,qd_j3,qd_j4,qd_j5,qd_j6,qd_j7,"
           "vel_clipped\n";
    out << std::fixed << std::setprecision(8);
    for (const Sample& s : log) {
        out << s.t << ","
            << s.p_des.x() << "," << s.p_des.y() << "," << s.p_des.z() << ","
            << s.p_act.x() << "," << s.p_act.y() << "," << s.p_act.z() << ","
            << s.v_des.x() << "," << s.v_des.y() << "," << s.v_des.z() << ","
            << s.e_pos.x() << "," << s.e_pos.y() << "," << s.e_pos.z() << ","
            << s.e_rot.x() << "," << s.e_rot.y() << "," << s.e_rot.z() << ",";
        for (int i = 0; i < panda::kNumArmJoints; ++i) out << s.q[i] << ",";
        for (int i = 0; i < panda::kNumArmJoints; ++i) out << s.q_ref[i] << ",";
        for (int i = 0; i < panda::kNumArmJoints; ++i) out << s.qd[i] << ",";
        out << s.clipped << "\n";
    }
}

Metrics run_trajectory(PandaScene& scene, const Trajectory& traj, const std::filesystem::path& run_dir)
{
    scene.reset();
    const ToolPose home = scene.tool_pose();
    const double dt = scene.control_period;
    const int n_cycles = static_cast<int>(std::lround(traj.duration / dt));
    ArmVector q_ref = scene.home_q;

    // 轨迹起点必须与 home 销尖位置一致
    {
        Eigen::Vector3d p_start, v_dummy;
        Eigen::Matrix3d R_dummy;
        traj.eval(0.0, p_start, v_dummy, R_dummy);
        if ((p_start - home.p).norm() > 1e-9) {
            throw std::runtime_error("轨迹 " + traj.name + " 起点与 home 销尖位置不一致");
        }
    }

    std::vector<Sample> log;
    log.reserve(static_cast<size_t>(n_cycles + 1));

    for (int k = 0; k <= n_cycles; ++k) {
        const double t = k * dt;
        Eigen::Vector3d p_des, v_des;
        Eigen::Matrix3d R_des;
        traj.eval(t, p_des, v_des, R_des);

        const ToolPose cur = scene.tool_pose();
        const PoseError err = panda::pose_error(p_des, R_des, cur.p, cur.R);

        const Jacobian J = panda::geometric_jacobian(scene);
        Twist twist;
        twist.head<3>() = v_des + kKpPos * err.pos;
        twist.tail<3>() = kKpRot * err.rot;

        Eigen::Matrix<double, panda::kNumArmJoints, 1> dq =
            panda::dls_velocity(J, twist, kDlsDamping);
        const double dq_norm = dq.norm();
        int clipped = 0;
        if (dq_norm > kDqMaxRadS) {
            dq *= kDqMaxRadS / dq_norm;
            clipped = 1;
        }

        q_ref = q_ref + dq * dt;
        for (int i = 0; i < panda::kNumArmJoints; ++i) {
            q_ref[i] = std::clamp(q_ref[i], scene.arm_q_min[i], scene.arm_q_max[i]);
        }
        for (int i = 0; i < panda::kNumArmJoints; ++i) {
            scene.data->ctrl[scene.arm_ctrl_adr[static_cast<size_t>(i)]] = q_ref[i];
        }

        Sample s;
        s.t = t;
        s.p_des = p_des;
        s.p_act = cur.p;
        s.v_des = v_des;
        s.e_pos = err.pos;
        s.e_rot = err.rot;
        s.q = scene.arm_q();
        s.q_ref = q_ref;
        s.qd = scene.arm_qd();
        s.clipped = clipped;
        log.push_back(s);

        if (k < n_cycles) {
            scene.step(scene.substeps);
        }
    }

    write_log_csv(run_dir / (traj.name + "_log.csv"), log);

    // ---- 统计指标 ----
    std::vector<double> pos_err_mm;
    std::vector<double> ori_err_deg;
    pos_err_mm.reserve(log.size());
    ori_err_deg.reserve(log.size());

    Metrics m;
    m.name = traj.name;
    m.label = traj.label;
    m.duration_s = traj.duration;
    m.control_cycles = n_cycles + 1;
    m.peak_abs_qd_per_joint.fill(0.0);

    const double tol = 1e-6;
    for (const Sample& s : log) {
        pos_err_mm.push_back(s.e_pos.norm() * 1000.0);
        ori_err_deg.push_back(s.e_rot.norm() * 180.0 / kPi);
        m.velocity_clip_cycles += s.clipped;
        for (int i = 0; i < panda::kNumArmJoints; ++i) {
            const double abs_qd = std::abs(s.qd[i]);
            m.peak_abs_qd_per_joint[static_cast<size_t>(i)] =
                std::max(m.peak_abs_qd_per_joint[static_cast<size_t>(i)], abs_qd);
            m.peak_abs_qd_rad_s = std::max(m.peak_abs_qd_rad_s, abs_qd);
            if (s.q_ref[i] < scene.arm_q_min[i] - tol || s.q_ref[i] > scene.arm_q_max[i] + tol) {
                ++m.joint_limit_violations_cmd;
            }
            if (s.q[i] < scene.arm_q_min[i] - tol || s.q[i] > scene.arm_q_max[i] + tol) {
                ++m.joint_limit_violations_measured;
            }
        }
    }

    double sum_pos_sq = 0.0, sum_ori_sq = 0.0;
    for (size_t i = 0; i < pos_err_mm.size(); ++i) {
        sum_pos_sq += pos_err_mm[i] * pos_err_mm[i];
        sum_ori_sq += ori_err_deg[i] * ori_err_deg[i];
        m.max_pos_err_mm = std::max(m.max_pos_err_mm, pos_err_mm[i]);
        m.max_ori_err_deg = std::max(m.max_ori_err_deg, ori_err_deg[i]);
    }
    const double n = static_cast<double>(pos_err_mm.size());
    m.rms_pos_err_mm = std::sqrt(sum_pos_sq / n);
    m.rms_ori_err_deg = std::sqrt(sum_ori_sq / n);
    m.p95_pos_err_mm = percentile(pos_err_mm, 0.95);
    return m;
}

std::string sci(double v, int prec = 3)
{
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(prec) << v;
    return oss.str();
}

std::string fix(double v, int prec)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string json_num(double v, int prec = 8)
{
    std::ostringstream oss;
    oss << std::setprecision(prec) << std::defaultfloat << v;
    return oss.str();
}

template <typename Derived>
std::string json_eigen(const Eigen::MatrixBase<Derived>& v, int prec = 8)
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

    scene.reset();
    const ToolPose home = scene.tool_pose();
    const Eigen::Vector3d p0 = home.p;
    const Eigen::Matrix3d R0 = home.R;
    const std::vector<Trajectory> trajectories = build_trajectories(p0, R0);

    const std::filesystem::path pkg_root(PANDA_ASSEMBLY_ROOT);
    const std::filesystem::path run_dir = pkg_root / "runs" / "phase1" / "trajectories";
    std::filesystem::create_directories(run_dir);

    std::vector<Metrics> all_metrics;
    try {
        for (const Trajectory& traj : trajectories) {
            all_metrics.push_back(run_trajectory(scene, traj, run_dir));
        }
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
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
        js << "  \"controller\": {\n";
        js << "    \"type\": \"resolved-rate DLS + position servo\",\n";
        js << "    \"kp_pos_1_s\": " << json_num(kKpPos) << ",\n";
        js << "    \"kp_rot_1_s\": " << json_num(kKpRot) << ",\n";
        js << "    \"dls_damping\": " << json_num(kDlsDamping) << ",\n";
        js << "    \"dq_max_rad_s\": " << json_num(kDqMaxRadS) << "\n";
        js << "  },\n";
        js << "  \"home_tip_pos_m\": " << json_eigen(p0, 6) << ",\n";
        js << "  \"home_tip_z_axis\": " << json_eigen(R0.col(2), 6) << ",\n";
        js << "  \"trajectories\": {\n";
        for (size_t i = 0; i < all_metrics.size(); ++i) {
            const Metrics& m = all_metrics[i];
            js << "    \"" << m.name << "\": {\n";
            js << "      \"label\": \"" << m.label << "\",\n";
            js << "      \"duration_s\": " << json_num(m.duration_s) << ",\n";
            js << "      \"control_cycles\": " << m.control_cycles << ",\n";
            js << "      \"rms_pos_err_mm\": " << json_num(m.rms_pos_err_mm) << ",\n";
            js << "      \"max_pos_err_mm\": " << json_num(m.max_pos_err_mm) << ",\n";
            js << "      \"p95_pos_err_mm\": " << json_num(m.p95_pos_err_mm) << ",\n";
            js << "      \"rms_ori_err_deg\": " << json_num(m.rms_ori_err_deg) << ",\n";
            js << "      \"max_ori_err_deg\": " << json_num(m.max_ori_err_deg) << ",\n";
            js << "      \"peak_abs_qd_rad_s\": " << json_num(m.peak_abs_qd_rad_s) << ",\n";
            js << "      \"peak_abs_qd_per_joint_rad_s\": [";
            for (int k = 0; k < panda::kNumArmJoints; ++k) {
                js << (k ? ", " : "") << json_num(m.peak_abs_qd_per_joint[static_cast<size_t>(k)], 4);
            }
            js << "],\n";
            js << "      \"joint_limit_violations_cmd\": " << m.joint_limit_violations_cmd << ",\n";
            js << "      \"joint_limit_violations_measured\": " << m.joint_limit_violations_measured << ",\n";
            js << "      \"velocity_clip_cycles\": " << m.velocity_clip_cycles << "\n";
            js << "    }" << (i + 1 < all_metrics.size() ? "," : "") << "\n";
        }
        js << "  }\n";
        js << "}\n";
    }

    // ---- 控制台输出 ----
    std::cout << "== 阶段一 · 自由空间轨迹跟踪（DLS + 位置执行器，控制周期 2 ms / 物理步 0.5 ms）==\n";
    std::cout << "home 销尖位置: [" << fix(p0.x(), 4) << ", " << fix(p0.y(), 4) << ", "
              << fix(p0.z(), 4) << "]  工具轴 +z: [" << fix(R0(0, 2), 3) << ", "
              << fix(R0(1, 2), 3) << ", " << fix(R0(2, 2), 3) << "]\n\n";

    std::cout << std::left << std::setw(9) << "traj" << std::right << std::setw(6) << "T[s]"
              << std::setw(14) << "rms_pos[mm]" << std::setw(14) << "max_pos[mm]"
              << std::setw(15) << "rms_ori[deg]" << std::setw(15) << "max_ori[deg]"
              << std::setw(12) << "peak|qd|" << std::setw(7) << "clip" << std::setw(6) << "viol"
              << "\n";
    for (const Metrics& m : all_metrics) {
        std::cout << std::left << std::setw(9) << m.name << std::right << std::setw(6)
                  << fix(m.duration_s, 1) << std::setw(14) << fix(m.rms_pos_err_mm, 4)
                  << std::setw(14) << fix(m.max_pos_err_mm, 4) << std::setw(15)
                  << fix(m.rms_ori_err_deg, 5) << std::setw(15) << fix(m.max_ori_err_deg, 5)
                  << std::setw(12) << fix(m.peak_abs_qd_rad_s, 3) << std::setw(7)
                  << m.velocity_clip_cycles << std::setw(6)
                  << (m.joint_limit_violations_cmd + m.joint_limit_violations_measured) << "\n";
    }

    // ---- 调用 Matplotlib 绘图脚本（文档 2.2：Matplotlib 负责图表输出）----
    const std::filesystem::path plotter =
        pkg_root / "Function" / "track_trajectories" / "plot_logs.py";
    if (std::filesystem::exists(plotter)) {
        std::cout << std::flush;  // 先清空缓冲，避免子进程的 [plot] 输出跑到表格前面
        const std::string cmd = "py \"" + plotter.string() + "\" \"" + run_dir.string() + "\"";
        const int rc = std::system(cmd.c_str());
        if (rc != 0) {
            std::cout << "\n[warn] 自动绘图失败，可手动执行: py \"" << plotter.string() << "\"\n";
        }
    } else {
        std::cout << "\n[warn] 未找到绘图脚本: " << plotter.string() << "\n";
    }

    std::cout << "\n输出目录: " << run_dir.string() << "\n";
    for (const Metrics& m : all_metrics) {
        std::cout << "  " << m.name << ".png, " << m.name << "_log.csv\n";
    }
    std::cout << "  summary.json\n";

    bool ok = true;
    for (const Metrics& m : all_metrics) {
        ok = ok && m.joint_limit_violations_cmd == 0 && m.joint_limit_violations_measured == 0 &&
             std::isfinite(m.rms_pos_err_mm) && std::isfinite(m.rms_ori_err_deg);
    }
    std::cout << (ok ? "\n[PASS] 三条轨迹完成跟踪，无关节越限\n"
                     : "\n[FAIL] 轨迹跟踪存在越限或异常\n");
    return ok ? 0 : 1;
}

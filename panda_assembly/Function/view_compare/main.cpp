// 阶段二 · 3D 对比演示：同一场景里 5 台 Panda 一字排开，分别实时运行五种逆解，
// 同步执行同一任务（四个场景之一），并绘制期望/实际销尖轨迹与数值叠加。
//
// 运行：
//     build\bin\panda_view_compare.exe [--scenario normal|stretch|near_limit|unreachable]
// 按键：
//     1~4        切换场景（normal / stretch / near_limit / unreachable）
//     Space      暂停 / 继续
//     R          重播当前场景
//     鼠标左键   旋转视角   中键 平移   右键/滚轮 缩放
//     Esc        退出
// 调试截图（无交互跑一段仿真后保存一帧 BMP 并退出）：
//     build\bin\panda_view_compare.exe --scenario unreachable --shot out.bmp --time 1.5
#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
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
using panda::SolverConfig;
using panda::SolverOutput;
using panda::SolverStatus;
using panda::Twist;

constexpr double kPi = 3.14159265358979323846;
constexpr double kKpPos = 40.0;
constexpr double kKpRot = 20.0;
constexpr double kControlPeriod = 0.002;
constexpr int kSubsteps = 4;
constexpr int kNumRobots = 5;

enum class SolverKind { Cod, Dls, AdaptiveDls, Nullspace, Qp };

struct MethodSpec {
    SolverKind kind;
    const char* method;  // 与 compare_solvers 一致的方法键
    const char* label;   // HUD 显示名
    float color[3];      // 与图表 C0..C4 一致
};

// 从左到右（y = -1.4 ... +1.4）依次为 COD / DLS / 自适应 DLS / 零空间 / QP
const std::array<MethodSpec, kNumRobots> kMethodSpecs{{
    {SolverKind::Cod, "cod", "COD", {0.1216f, 0.4667f, 0.7059f}},
    {SolverKind::Dls, "dls", "DLS", {1.0000f, 0.4980f, 0.0549f}},
    {SolverKind::AdaptiveDls, "adaptive_dls", "ADAPTIVE DLS", {0.1725f, 0.6275f, 0.1725f}},
    {SolverKind::Nullspace, "nullspace", "NULL-SPACE", {0.8392f, 0.1529f, 0.1569f}},
    {SolverKind::Qp, "qp", "QP", {0.5804f, 0.4039f, 0.7412f}},
}};

const std::array<double, kNumRobots> kYOffsets{-1.4, -0.7, 0.0, 0.7, 1.4};

struct RobotView {
    MethodSpec spec{};
    double y_offset = 0.0;

    std::array<int, panda::kNumArmJoints> joint_ids{};
    std::array<int, panda::kNumArmJoints> qpos_adr{};
    std::array<int, panda::kNumArmJoints> dof_adr{};
    std::array<int, panda::kNumArmJoints> ctrl_adr{};
    int tool_site_id = -1;
    ArmVector q_min = ArmVector::Zero();
    ArmVector q_max = ArmVector::Zero();

    // 运行态
    ArmVector q_ref = ArmVector::Zero();
    ArmVector x_prev = ArmVector::Zero();
    double pos_err_mm = 0.0;
    double ori_err_deg = 0.0;
    double sigma_min = 0.0;
    double peak_dq = 0.0;
    double cmd_margin = 0.0;
    double last_solve_us = 0.0;
    int solver_status = 0;
    bool safety_clamped = false;  // 本周期是否触发演示安全限幅
    std::vector<Eigen::Vector3d> actual_trail;
};

struct App {
    mjModel* m = nullptr;
    mjData* d = nullptr;
    std::vector<panda::Scenario> scenarios;
    int scenario_index = 3;  // 默认 unreachable，差异最明显
    std::array<RobotView, kNumRobots> robots{};
    std::vector<Eigen::Vector3d> desired_trail;  // 以 y=0 机器人定义的期望轨迹

    double sim_time = 0.0;
    bool paused = false;
    bool finished = false;
    double accumulator = 0.0;
    double last_wall = 0.0;

    mjvCamera cam{};
    mjvOption opt{};
    mjvScene scn{};
    mjrContext con{};
    GLFWwindow* window = nullptr;
    bool scene_initialized = false;

    // 鼠标交互
    int mouse_button = 0;
    double last_x = 0.0;
    double last_y = 0.0;
};

SolverOutput solve_kind(SolverKind kind, const Jacobian& J, const Twist& twist,
                        const ArmVector& q, const ArmVector& q_min, const ArmVector& q_max,
                        const ArmVector& x_prev, double dt, const SolverConfig& cfg)
{
    switch (kind) {
        case SolverKind::Cod:
            return panda::solve_cod(J, twist, cfg);
        case SolverKind::Dls:
            return panda::solve_dls(J, twist, cfg);
        case SolverKind::AdaptiveDls:
            return panda::solve_adaptive_dls(J, twist, cfg);
        case SolverKind::Nullspace:
            return panda::solve_nullspace(J, twist, q, q_min, q_max, cfg);
        case SolverKind::Qp:
            return panda::solve_qp(J, twist, q, q_min, q_max, x_prev, dt, cfg);
    }
    return SolverOutput{};
}

// 与 control/kinematics.cpp 中 geometric_jacobian 相同的公式，按单个副本的索引计算
Jacobian robot_jacobian(const App& app, const RobotView& rv)
{
    const mjData* d = app.d;
    const Eigen::Vector3d p_tip =
        Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * rv.tool_site_id);
    Jacobian J = Jacobian::Zero();
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        const int jid = rv.joint_ids[i];
        const Eigen::Vector3d z = Eigen::Map<const Eigen::Vector3d>(d->xaxis + 3 * jid);
        const Eigen::Vector3d p_i = Eigen::Map<const Eigen::Vector3d>(d->xanchor + 3 * jid);
        J.block<3, 1>(0, k) = z.cross(p_tip - p_i);
        J.block<3, 1>(3, k) = z;
    }
    return J;
}

Eigen::Vector3d robot_tip_pos(const App& app, const RobotView& rv)
{
    return Eigen::Map<const Eigen::Vector3d>(app.d->site_xpos + 3 * rv.tool_site_id);
}

Eigen::Matrix3d robot_tip_rot(const App& app, const RobotView& rv)
{
    return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
        app.d->site_xmat + 9 * rv.tool_site_id);
}

bool init_model_and_robots(App& app)
{
    const std::filesystem::path scene_path =
        std::filesystem::path(PANDA_ASSEMBLY_ROOT) / "scenes" / "panda_pin_x5.xml";
    char error[1000] = "Could not load model";
    app.m = mj_loadXML(scene_path.string().c_str(), nullptr, error, sizeof(error));
    if (!app.m) {
        std::cerr << "[error] 加载 5 机场景失败: " << error << "\n";
        return false;
    }
    app.d = mj_makeData(app.m);

    for (int r = 0; r < kNumRobots; ++r) {
        RobotView& rv = app.robots[static_cast<size_t>(r)];
        rv.spec = kMethodSpecs[static_cast<size_t>(r)];
        rv.y_offset = kYOffsets[static_cast<size_t>(r)];
        const std::string prefix = "r" + std::to_string(r) + "_";
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            const std::string jname = prefix + "joint" + std::to_string(k + 1);
            const std::string aname = prefix + "joint" + std::to_string(k + 1) + "_act";
            const int jid = mj_name2id(app.m, mjOBJ_JOINT, jname.c_str());
            const int aid = mj_name2id(app.m, mjOBJ_ACTUATOR, aname.c_str());
            if (jid < 0 || aid < 0) {
                std::cerr << "[error] 5 机场景缺少关节/执行器: " << jname << " / " << aname << "\n";
                return false;
            }
            rv.joint_ids[i] = jid;
            rv.qpos_adr[i] = static_cast<int>(app.m->jnt_qposadr[jid]);
            rv.dof_adr[i] = static_cast<int>(app.m->jnt_dofadr[jid]);
            rv.ctrl_adr[i] = aid;
            rv.q_min[i] = app.m->jnt_range[2 * jid + 0];
            rv.q_max[i] = app.m->jnt_range[2 * jid + 1];
        }
        const std::string site_name = prefix + "pin_tip";
        rv.tool_site_id = mj_name2id(app.m, mjOBJ_SITE, site_name.c_str());
        if (rv.tool_site_id < 0) {
            std::cerr << "[error] 5 机场景缺少工具 site: " << site_name << "\n";
            return false;
        }
    }

    // 场景定义复用单机场景（仅用于求 home 姿态与目标位姿，不参与渲染）
    {
        panda::PandaScene single;
        single.load("scenes/panda_pin.xml");
        app.scenarios = panda::build_scenarios(single);
    }
    return true;
}

void reset_app(App& app)
{
    const panda::Scenario& sc = app.scenarios[static_cast<size_t>(app.scenario_index)];
    mj_resetDataKeyframe(app.m, app.d, 0);

    for (int r = 0; r < kNumRobots; ++r) {
        RobotView& rv = app.robots[static_cast<size_t>(r)];
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            app.d->qpos[rv.qpos_adr[i]] = sc.q_start[k];
            app.d->ctrl[rv.ctrl_adr[i]] = sc.q_start[k];
        }
        rv.q_ref = sc.q_start;
        rv.x_prev.setZero();
        rv.pos_err_mm = 0.0;
        rv.ori_err_deg = 0.0;
        rv.sigma_min = 0.0;
        rv.peak_dq = 0.0;
        rv.cmd_margin = 0.0;
        rv.last_solve_us = 0.0;
        rv.solver_status = 0;
        rv.safety_clamped = false;
        rv.actual_trail.clear();
    }
    mj_forward(app.m, app.d);

    for (int r = 0; r < kNumRobots; ++r) {
        RobotView& rv = app.robots[static_cast<size_t>(r)];
        rv.actual_trail.push_back(robot_tip_pos(app, rv));
    }

    // 预计算期望轨迹折线（供 3D 场景叠加）
    app.desired_trail.clear();
    const int n_samples = 240;
    for (int i = 0; i <= n_samples; ++i) {
        const double t = sc.duration * static_cast<double>(i) / static_cast<double>(n_samples);
        Eigen::Vector3d p, v, w;
        Eigen::Matrix3d R;
        sc.eval(t, p, v, R, w);
        app.desired_trail.push_back(p);
    }

    app.sim_time = 0.0;
    app.paused = false;
    app.finished = false;
    app.accumulator = 0.0;
    app.last_wall = glfwGetTime();
}

void control_step(App& app, const SolverConfig& cfg)
{
    const panda::Scenario& sc = app.scenarios[static_cast<size_t>(app.scenario_index)];
    const double t = app.sim_time;

    Eigen::Vector3d p_des, v_des, w_des;
    Eigen::Matrix3d R_des;
    sc.eval(t, p_des, v_des, R_des, w_des);

    for (int r = 0; r < kNumRobots; ++r) {
        RobotView& rv = app.robots[static_cast<size_t>(r)];
        const Eigen::Vector3d p_des_world = p_des + Eigen::Vector3d(0.0, rv.y_offset, 0.0);
        const Eigen::Vector3d p_act = robot_tip_pos(app, rv);
        const Eigen::Matrix3d R_act = robot_tip_rot(app, rv);

        const panda::PoseError err = panda::pose_error(p_des_world, R_des, p_act, R_act);
        Twist twist;
        twist.head<3>() = v_des + kKpPos * err.pos;
        twist.tail<3>() = w_des + kKpRot * err.rot;

        const Jacobian J = robot_jacobian(app, rv);
        ArmVector q = ArmVector::Zero();
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            q[k] = app.d->qpos[rv.qpos_adr[static_cast<size_t>(k)]];
        }
        const ArmVector q_for_solver = (rv.spec.kind == SolverKind::Qp) ? rv.q_ref : q;

        const SolverOutput sol = solve_kind(rv.spec.kind, J, twist, q_for_solver, rv.q_min,
                                            rv.q_max, rv.x_prev, kControlPeriod, cfg);
        rv.pos_err_mm = err.pos.norm() * 1000.0;
        rv.ori_err_deg = err.rot.norm() * 180.0 / kPi;
        rv.sigma_min = panda::min_singular_value(J, cfg);
        rv.last_solve_us = sol.solve_time_us;
        rv.solver_status = static_cast<int>(sol.status);
        rv.safety_clamped = false;

        if (sol.status == SolverStatus::Ok) {
            // 记录求解器原始峰值（用于观察 COD 等无阻尼方法在近奇异处的速度放大）
            rv.peak_dq = std::max(rv.peak_dq, sol.dq.cwiseAbs().maxCoeff());

            // 演示安全层：五种方法统一限幅，避免无约束方法把位置伺服推到非物理剧烈碰撞
            ArmVector dq_issued = sol.dq;
            constexpr double kDemoMaxJointSpeed = 2.0;  // rad/s
            const double raw_max = dq_issued.cwiseAbs().maxCoeff();
            if (raw_max > kDemoMaxJointSpeed) {
                dq_issued *= kDemoMaxJointSpeed / raw_max;
                rv.safety_clamped = true;
            }
            ArmVector q_next = rv.q_ref + dq_issued * kControlPeriod;
            for (int k = 0; k < panda::kNumArmJoints; ++k) {
                const size_t i = static_cast<size_t>(k);
                q_next[i] = std::clamp(q_next[i], rv.q_min[i], rv.q_max[i]);
            }
            const ArmVector issued_dq = (q_next - rv.q_ref) / kControlPeriod;
            if ((issued_dq - dq_issued).cwiseAbs().maxCoeff() > 1e-9) {
                rv.safety_clamped = true;
            }
            rv.q_ref = q_next;
            for (int k = 0; k < panda::kNumArmJoints; ++k) {
                app.d->ctrl[rv.ctrl_adr[static_cast<size_t>(k)]] =
                    rv.q_ref[k];
            }
            rv.x_prev = issued_dq;
        }

        double margin = 1e30;
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            margin = std::min({margin, rv.q_ref[i] - rv.q_min[i], rv.q_max[i] - rv.q_ref[i]});
        }
        rv.cmd_margin = margin;
        rv.actual_trail.push_back(p_act);
    }

    for (int s = 0; s < kSubsteps; ++s) {
        mj_step(app.m, app.d);
    }
    app.sim_time += kControlPeriod;
    if (app.sim_time >= sc.duration - 1e-9) {
        app.sim_time = sc.duration;
        app.finished = true;
    }
}

// ---------------------------------------------------------------------------
// 渲染
// ---------------------------------------------------------------------------
void add_line(mjvScene& scn, const Eigen::Vector3d& a, const Eigen::Vector3d& b,
              const float rgba[4], double width)
{
    if (scn.ngeom >= scn.maxgeom) {
        return;
    }
    mjvGeom g;
    mjv_initGeom(&g, 0, nullptr, nullptr, nullptr, nullptr);
    mjv_connector(&g, mjGEOM_LINE, width, a.data(), b.data());
    g.rgba[0] = rgba[0];
    g.rgba[1] = rgba[1];
    g.rgba[2] = rgba[2];
    g.rgba[3] = rgba[3];
    g.segid = -1;
    g.objid = -1;
    scn.geoms[scn.ngeom++] = g;
}

void append_trails(const App& app, mjvScene& scn)
{
    const float desired_rgba[4] = {0.86f, 0.86f, 0.86f, 0.40f};
    for (int r = 0; r < kNumRobots; ++r) {
        const RobotView& rv = app.robots[static_cast<size_t>(r)];
        const Eigen::Vector3d shift(0.0, rv.y_offset, 0.0);
        for (size_t i = 1; i < app.desired_trail.size(); ++i) {
            add_line(scn, app.desired_trail[i - 1] + shift, app.desired_trail[i] + shift,
                     desired_rgba, 1.5);
        }
        const float trail_rgba[4] = {rv.spec.color[0], rv.spec.color[1], rv.spec.color[2], 0.95f};
        for (size_t i = 1; i < rv.actual_trail.size(); ++i) {
            add_line(scn, rv.actual_trail[i - 1], rv.actual_trail[i], trail_rgba, 3.0);
        }
    }
}

void draw_hud(const App& app, int fb_w, int fb_h)
{
    const panda::Scenario& sc = app.scenarios[static_cast<size_t>(app.scenario_index)];
    const int col_w = fb_w / kNumRobots;

    // 顶部半透明底板 + 各列彩色顶条
    mjr_rectangle({0, fb_h - 170, fb_w, 170}, 0.04f, 0.05f, 0.07f, 0.72f);
    for (int r = 0; r < kNumRobots; ++r) {
        const RobotView& rv = app.robots[static_cast<size_t>(r)];
        const int x0 = r * col_w;
        mjr_rectangle({x0 + 10, fb_h - 8, col_w - 20, 5}, rv.spec.color[0], rv.spec.color[1],
                      rv.spec.color[2], 1.0f);
        mjr_overlay(mjFONT_BIG, mjGRID_TOPLEFT, {x0 + 10, fb_h - 44, col_w - 20, 34},
                    rv.spec.label, nullptr, &app.con);

        char line[128];
        int y = fb_h - 82;
        const int dy = 25;
        std::snprintf(line, sizeof(line), "pos_err   %7.2f mm", rv.pos_err_mm);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr, &app.con);
        y -= dy;
        std::snprintf(line, sizeof(line), "ori_err   %7.2f deg", rv.ori_err_deg);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr, &app.con);
        y -= dy;
        std::snprintf(line, sizeof(line), "peak|dq|  %7.2f rad/s", rv.peak_dq);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr, &app.con);
        y -= dy;
        std::snprintf(line, sizeof(line), "sigma_min %7.3f", rv.sigma_min);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr, &app.con);
        y -= dy;
        std::snprintf(line, sizeof(line), "margin    %7.3f rad", rv.cmd_margin);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr, &app.con);
        y -= dy;
        const char* tag = rv.solver_status != 0 ? "  [FAIL]"
                                                : (rv.safety_clamped ? "  [CLAMP]" : "");
        std::snprintf(line, sizeof(line), "solve     %7.1f us%s", rv.last_solve_us, tag);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr, &app.con);
    }

    // 底部状态与按键提示
    char status[256];
    std::snprintf(status, sizeof(status),
                  "Scenario [%d/4] %s | t=%.2f/%.2f s | %s", app.scenario_index + 1,
                  sc.name.c_str(), app.sim_time, sc.duration,
                  app.finished ? "FINISHED - press R to replay" : (app.paused ? "PAUSED" : "RUNNING"));
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 68, fb_w - 24, 22}, status, nullptr, &app.con);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 42, fb_w - 24, 22},
                "Demo safety layer: issued |dq| clamped to 2.0 rad/s, q_ref clipped to joint range, "
                "inter-robot collisions disabled (peak|dq| shows raw solver value)",
                nullptr, &app.con);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 16, fb_w - 24, 22},
                "Keys: 1 normal  2 stretch  3 near_limit  4 unreachable | Space pause | R replay | "
                "Mouse: L rotate  M pan  R/scroll zoom | Esc quit",
                nullptr, &app.con);
}

// ---------------------------------------------------------------------------
// 截图（调试/验证用）
// ---------------------------------------------------------------------------
void save_framebuffer_bmp(GLFWwindow* window, const char* path)
{
    int w = 0, h = 0;
    glfwGetFramebufferSize(window, &w, &h);
    if (w <= 0 || h <= 0) return;

    std::vector<unsigned char> rgb(static_cast<size_t>(w) * h * 3);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());

    const int row_size = (w * 3 + 3) & ~3;
    const int data_size = row_size * h;
    const int file_size = 54 + data_size;
    std::vector<unsigned char> buf(static_cast<size_t>(file_size), 0);
    buf[0] = 'B';
    buf[1] = 'M';
    std::memcpy(&buf[2], &file_size, 4);
    int off = 54;
    std::memcpy(&buf[10], &off, 4);
    int hdr = 40;
    std::memcpy(&buf[14], &hdr, 4);
    std::memcpy(&buf[18], &w, 4);
    std::memcpy(&buf[22], &h, 4);
    short planes = 1, bpp = 24;
    std::memcpy(&buf[26], &planes, 2);
    std::memcpy(&buf[28], &bpp, 2);
    std::memcpy(&buf[34], &data_size, 4);
    for (int y = 0; y < h; ++y) {
        unsigned char* dst = buf.data() + 54 + static_cast<size_t>(y) * row_size;
        const unsigned char* src = rgb.data() + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            dst[x * 3 + 0] = src[x * 3 + 2];
            dst[x * 3 + 1] = src[x * 3 + 1];
            dst[x * 3 + 2] = src[x * 3 + 0];
        }
    }
    FILE* f = std::fopen(path, "wb");
    if (f) {
        std::fwrite(buf.data(), 1, buf.size(), f);
        std::fclose(f);
        std::printf("[shot] saved %s (%dx%d)\n", path, w, h);
    }
}

// ---------------------------------------------------------------------------
// GLFW 回调
// ---------------------------------------------------------------------------
void key_callback(GLFWwindow* w, int key, int /*scancode*/, int action, int /*mods*/)
{
    if (action != GLFW_PRESS) return;
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!app) return;

    if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(w, true);
    } else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_4) {
        app->scenario_index = key - GLFW_KEY_1;
        reset_app(*app);
    } else if (key == GLFW_KEY_SPACE) {
        if (!app->finished) app->paused = !app->paused;
    } else if (key == GLFW_KEY_R) {
        reset_app(*app);
    }
}

void mouse_button_callback(GLFWwindow* w, int button, int action, int /*mods*/)
{
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!app) return;
    if (action == GLFW_PRESS) {
        app->mouse_button = button;
        glfwGetCursorPos(w, &app->last_x, &app->last_y);
    } else if (action == GLFW_RELEASE) {
        app->mouse_button = 0;
    }
}

void cursor_callback(GLFWwindow* w, double x, double y)
{
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!app) return;
    if (!app->mouse_button) {
        app->last_x = x;
        app->last_y = y;
        return;
    }
    const double dx = x - app->last_x;
    const double dy = y - app->last_y;
    app->last_x = x;
    app->last_y = y;

    int width = 1, height = 1;
    glfwGetWindowSize(w, &width, &height);
    int action = mjMOUSE_ROTATE_V;
    if (app->mouse_button == GLFW_MOUSE_BUTTON_MIDDLE) {
        action = mjMOUSE_MOVE_V;
    } else if (app->mouse_button == GLFW_MOUSE_BUTTON_RIGHT) {
        action = mjMOUSE_ZOOM;
    }
    mjv_moveCamera(app->m, action, dx / width, dy / height, &app->cam);
}

void scroll_callback(GLFWwindow* w, double /*xoff*/, double yoff)
{
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!app) return;
    mjv_moveCamera(app->m, mjMOUSE_ZOOM, 0.0, yoff / 40.0, &app->cam);
}

void render_frame(App& app)
{
    int fb_w = 0, fb_h = 0;
    glfwGetFramebufferSize(app.window, &fb_w, &fb_h);
    if (fb_w <= 0 || fb_h <= 0) return;

    mjv_updateScene(app.m, app.d, &app.opt, nullptr, &app.cam, mjCAT_ALL, &app.scn);
    append_trails(app, app.scn);

    const mjrRect viewport{0, 0, fb_w, fb_h};
    mjr_render(viewport, &app.scn, &app.con);
    draw_hud(app, fb_w, fb_h);
}

}  // namespace

int main(int argc, char** argv)
{
    init_console_utf8();

    // ---- 命令行参数 ----
    std::string scenario_name;
    std::string shot_path;
    double shot_time = 1.5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--scenario" && i + 1 < argc) {
            scenario_name = argv[++i];
        } else if (a == "--shot" && i + 1 < argc) {
            shot_path = argv[++i];
        } else if (a == "--time" && i + 1 < argc) {
            shot_time = std::atof(argv[++i]);
        }
    }

    App app;
    if (!init_model_and_robots(app)) {
        return 1;
    }
    if (!scenario_name.empty()) {
        bool found = false;
        for (size_t i = 0; i < app.scenarios.size(); ++i) {
            if (app.scenarios[i].name == scenario_name) {
                app.scenario_index = static_cast<int>(i);
                found = true;
                break;
            }
        }
        if (!found) {
            std::cerr << "[error] 未知场景: " << scenario_name << "\n";
            return 1;
        }
    }

    SolverConfig cfg;  // 默认参数与 compare_solvers 完全一致

    // ---- 创建窗口与渲染上下文 ----
    if (!glfwInit()) {
        std::cerr << "[error] GLFW 初始化失败\n";
        return 1;
    }
    if (!shot_path.empty()) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);  // 截图模式隐藏窗口
    }
    app.window = glfwCreateWindow(1600, 950, "Panda Phase 2 - 5 solvers side by side", nullptr, nullptr);
    if (!app.window) {
        std::cerr << "[error] GLFW 窗口创建失败\n";
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(app.window);
    glfwSwapInterval(1);
    glfwSetWindowUserPointer(app.window, &app);
    glfwSetKeyCallback(app.window, key_callback);
    glfwSetMouseButtonCallback(app.window, mouse_button_callback);
    glfwSetCursorPosCallback(app.window, cursor_callback);
    glfwSetScrollCallback(app.window, scroll_callback);

    mjv_defaultCamera(&app.cam);
    app.cam.type = mjCAMERA_FREE;
    app.cam.lookat[0] = 0.35;
    app.cam.lookat[1] = 0.0;
    app.cam.lookat[2] = 0.45;
    app.cam.distance = 4.8;
    app.cam.azimuth = 135.0;
    app.cam.elevation = -18.0;

    mjv_defaultOption(&app.opt);
    mjv_defaultScene(&app.scn);
    mjr_defaultContext(&app.con);
    mjv_makeScene(app.m, &app.scn, 16000);
    mjr_makeContext(app.m, &app.con, mjFONTSCALE_100);

    reset_app(app);

    // ---- 截图模式：推进到指定时间，渲染一帧保存 BMP 后退出 ----
    if (!shot_path.empty()) {
        while (!app.finished && app.sim_time < shot_time) {
            control_step(app, cfg);
        }
        render_frame(app);
        save_framebuffer_bmp(app.window, shot_path.c_str());

        mjr_freeContext(&app.con);
        mjv_freeScene(&app.scn);
        glfwDestroyWindow(app.window);
        glfwTerminate();
        mj_deleteData(app.d);
        mj_deleteModel(app.m);
        return 0;
    }

    // ---- 交互模式 ----
    std::printf("Panda Phase 2 - 5 solvers side by side\n");
    std::printf("Methods (left to right): ");
    for (int r = 0; r < kNumRobots; ++r) {
        std::printf("%s%s", r ? " | " : "", app.robots[static_cast<size_t>(r)].spec.label);
    }
    std::printf("\nScenarios: 1 normal, 2 stretch, 3 near_limit, 4 unreachable (current: %s)\n",
                app.scenarios[static_cast<size_t>(app.scenario_index)].name.c_str());
    std::printf("Keys: 1-4 switch scenario, Space pause, R replay, Esc quit; mouse rotate/pan/zoom\n");

    while (!glfwWindowShouldClose(app.window)) {
        const double now = glfwGetTime();
        const double frame_dt = std::min(now - app.last_wall, 0.05);
        app.last_wall = now;

        if (!app.paused && !app.finished) {
            app.accumulator += frame_dt;
            while (app.accumulator >= kControlPeriod && !app.finished) {
                control_step(app, cfg);
                app.accumulator -= kControlPeriod;
            }
        }

        render_frame(app);
        glfwSwapBuffers(app.window);
        glfwPollEvents();
    }

    mjr_freeContext(&app.con);
    mjv_freeScene(&app.scn);
    glfwDestroyWindow(app.window);
    glfwTerminate();
    mj_deleteData(app.d);
    mj_deleteModel(app.m);
    return 0;
}

// 阶段三 · 机械臂自由拖动指令（交互式 3D）。
//
// 用 identify_gravity / identify_friction 辨识出的参数实现手把手拖动（lead-through）：
//   tau_cmd = g_hat(q) + alpha * tau_f_hat(qd) - D * qd
// 在销尖施加虚拟弹簧-阻尼拖动力（鼠标按住销尖拖动或自动演示模式）：
//   F_drag = K * (p_target - p_tip) - B * v_tip，限幅 Fmax
// 拖动过程中可实时切换补偿配置，观察松手后漂移：
//   1 仅重力补偿 (alpha=0, D=0)
//   2 50% 摩擦补偿 (alpha=0.5, D=0)
//   3 100% 摩擦补偿 (alpha=1, D=0)
//   4 摩擦补偿 + 阻尼 (alpha=1, D=15)
//
// 运行：
//     build\bin\panda_drag_arm.exe [--auto] [--preset 1..4]
// 鼠标：
//     左键按住销尖拖动   施加拖动力（松开即撤力）
//     右键拖动           旋转视角
//     中键拖动           平移视角
//     滚轮               缩放
// 按键：
//     1~4    切换补偿配置（可拖动中切换）
//     [ / ]  摩擦补偿比例 alpha -/+ 0.1
//     - / =  阻尼 D -/+ 2 N·m·s/rad
//     A      自动拖动演示 开/关
//     Space  暂停 / 继续
//     R      复位
//     Esc    退出
// 调试截图（无交互推进到指定仿真时刻后保存一帧 BMP 并退出）：
//     build\bin\panda_drag_arm.exe --auto --preset 4 --shot out.bmp --time 1.5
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
#include <fstream>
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
constexpr double kControlPeriod = 0.002;
constexpr int kSubsteps = 4;

// 虚拟拖动（人手）模型：弹簧-阻尼 + 限幅
constexpr double kSpringK = 150.0;    // N/m
constexpr double kDamperB = 10.0;     // N·s/m
constexpr double kForceMax = 25.0;    // N
constexpr double kTargetRadius = 0.22;  // 目标点相对抓取点最大偏移 m
constexpr double kTipMinZ = 0.06;     // 安全保护：销尖最低高度 m
constexpr double kJointMargin = 0.04; // 安全保护：关节限位余量 rad
constexpr double kFovyDeg = 45.0;     // MuJoCo 默认透视相机垂直视场角

struct Preset {
    const char* name;
    double alpha;
    double damping;
};

constexpr std::array<Preset, 4> kPresets{{
    {"gravity only", 0.0, 0.0},
    {"friction 50%", 0.5, 0.0},
    {"friction 100%", 1.0, 0.0},
    {"friction + damping", 1.0, 15.0},
}};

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

// 重力前馈估计：g_hat(q) = Y_g(q) * pi_g（辨识参数）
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

struct App {
    panda::PandaScene scene;
    GravityEval grav;
    FrictionParams fp;

    int site_id = -1;
    int pin_body_id = -1;
    std::array<int, panda::kNumArmJoints> qpos_adr{};
    std::array<int, panda::kNumArmJoints> dof_adr{};
    std::array<int, panda::kNumArmJoints> ctrl_adr{};
    ArmVector q_min = ArmVector::Zero();
    ArmVector q_max = ArmVector::Zero();

    int preset_index = 3;  // 默认 4: 摩擦补偿 + 阻尼
    double alpha = 1.0;
    double damping = 15.0;

    // 拖动状态
    bool auto_mode = false;
    bool dragging = false;
    bool safety_released = false;
    Eigen::Vector3d home_tip = Eigen::Vector3d::Zero();
    Eigen::Vector3d drag_anchor = Eigen::Vector3d::Zero();
    Eigen::Vector3d drag_plane_n = Eigen::Vector3d::Zero();
    Eigen::Vector3d target = Eigen::Vector3d::Zero();
    Eigen::Vector3d tip_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d tip_vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d drag_force = Eigen::Vector3d::Zero();
    double tip_speed = 0.0;
    std::vector<Eigen::Vector3d> trail;

    // 仿真与渲染
    double sim_time = 0.0;
    bool paused = false;
    double accumulator = 0.0;
    double last_wall = 0.0;

    mjvCamera cam{};
    mjvOption opt{};
    mjvScene scn{};
    mjrContext con{};
    GLFWwindow* window = nullptr;

    int mouse_button = 0;
    double last_x = 0.0;
    double last_y = 0.0;

    std::vector<double> jacp;
    std::vector<double> jacr;
};

bool init_app(App& app)
{
    app.scene.load("scenes/panda_pin_torque_vis.xml");
    const mjModel* m = app.scene.model;

    app.site_id = app.scene.tool_site_id;
    app.pin_body_id = mj_name2id(m, mjOBJ_BODY, "pin");
    if (app.site_id < 0 || app.pin_body_id < 0) {
        std::cerr << "[error] 场景缺少 pin_tip site 或 pin 刚体\n";
        return false;
    }
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        app.qpos_adr[i] = app.scene.arm_qpos_adr[i];
        app.dof_adr[i] = app.scene.arm_dof_adr[i];
        app.ctrl_adr[i] = app.scene.arm_ctrl_adr[i];
        app.q_min[i] = app.scene.arm_q_min[i];
        app.q_max[i] = app.scene.arm_q_max[i];
    }

    const std::filesystem::path phase3_dir =
        std::filesystem::path(PANDA_ASSEMBLY_ROOT) / "runs" / "phase3";
    const auto pi_g =
        load_gravity_params(phase3_dir / "identify_gravity" / "gravity_params.csv");
    app.fp = load_friction_params(phase3_dir / "identify_friction" / "identified_friction.csv");

    app.grav.m = m;
    app.grav.scratch = mj_makeData(m);
    app.grav.info = panda::make_dynamics_model_info(m);
    app.grav.pi = pi_g;
    mj_resetDataKeyframe(m, app.grav.scratch, 0);

    app.jacp.assign(3 * static_cast<size_t>(m->nv), 0.0);
    app.jacr.assign(3 * static_cast<size_t>(m->nv), 0.0);
    return true;
}

void reset_app(App& app)
{
    app.scene.reset();  // home 姿态 + 夹爪 ctrl=0.04
    mjModel* m = app.scene.model;
    mjData* d = app.scene.data;
    const ArmVector tau_g0 = app.grav.at(app.scene.home_q);
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        const int aid = app.ctrl_adr[i];
        const double lim = 0.98 * m->actuator_forcerange[2 * aid + 1];
        d->ctrl[aid] = std::clamp(tau_g0[k], -lim, lim);
    }
    mj_forward(m, d);

    app.tip_pos = Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * app.site_id);
    app.home_tip = app.tip_pos;
    app.tip_vel.setZero();
    app.tip_speed = 0.0;
    app.drag_force.setZero();
    app.target = app.tip_pos;
    app.trail.clear();
    app.trail.push_back(app.tip_pos);
    app.sim_time = 0.0;
    app.paused = false;
    app.dragging = false;
    app.safety_released = false;
    app.accumulator = 0.0;
    app.last_wall = glfwGetTime();
}

// 自动拖动演示的目标点：在 home 销尖附近做小幅平滑环路
Eigen::Vector3d auto_target(const App& app, double t)
{
    const double w = 2.0 * kPi * 0.35;
    return app.home_tip + Eigen::Vector3d(0.055 * std::sin(w * t), 0.0,
                                          -0.045 * (1.0 - std::cos(w * t)));
}

Eigen::Vector3d virtual_drag_force(const Eigen::Vector3d& target, const Eigen::Vector3d& tip,
                                   const Eigen::Vector3d& vel)
{
    Eigen::Vector3d f = kSpringK * (target - tip) - kDamperB * vel;
    const double n = f.norm();
    if (n > kForceMax) f *= kForceMax / n;
    return f;
}

void control_step(App& app)
{
    const double t = app.sim_time;
    mjModel* m = app.scene.model;
    mjData* d = app.scene.data;
    mj_forward(m, d);  // 刷新运动学（外力施加点与 site 雅可比）

    // 当前销尖位置与速度
    const Eigen::Vector3d tip = Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * app.site_id);
    mj_jacSite(m, d, app.jacp.data(), app.jacr.data(), app.site_id);
    Eigen::Vector3d vel = Eigen::Vector3d::Zero();
    for (int i = 0; i < m->nv; ++i) {
        vel.x() += app.jacp[static_cast<size_t>(i)] * d->qvel[i];
        vel.y() += app.jacp[static_cast<size_t>(m->nv + i)] * d->qvel[i];
        vel.z() += app.jacp[static_cast<size_t>(2 * m->nv + i)] * d->qvel[i];
    }

    // 拖动力：自动演示或鼠标拖动时由虚拟弹簧-阻尼产生
    Eigen::Vector3d F = Eigen::Vector3d::Zero();
    if (app.auto_mode) {
        app.target = auto_target(app, t);
        F = virtual_drag_force(app.target, tip, vel);
    } else if (app.dragging) {
        F = virtual_drag_force(app.target, tip, vel);
    }

    // 安全保护：接触 / 销尖过低 / 接近关节限位时撤销拖动力
    bool safe = (d->ncon == 0) && (tip.z() > kTipMinZ);
    for (int k = 0; k < panda::kNumArmJoints && safe; ++k) {
        const size_t i = static_cast<size_t>(k);
        const double qk = d->qpos[app.qpos_adr[i]];
        if (qk < app.q_min[i] + kJointMargin || qk > app.q_max[i] - kJointMargin) {
            safe = false;
        }
    }
    if (!safe) {
        F.setZero();
        if (app.dragging) {
            app.dragging = false;
            app.safety_released = true;
        }
    }

    for (int i = 0; i < m->nv; ++i) d->qfrc_applied[i] = 0.0;
    if (F.norm() > 1e-9) {
        const double fvec[3] = {F.x(), F.y(), F.z()};
        const double tq0[3] = {0.0, 0.0, 0.0};
        const double point[3] = {tip.x(), tip.y(), tip.z()};
        mj_applyFT(m, d, fvec, tq0, point, app.pin_body_id, d->qfrc_applied);
    }

    // 用辨识参数计算拖动补偿力矩
    const ArmVector q = app.scene.arm_q();
    const ArmVector qd = app.scene.arm_qd();
    const ArmVector tau_g = app.grav.at(q);
    ArmVector tau = tau_g + app.alpha * panda::friction_compensation(app.fp, qd) -
                    app.damping * qd;
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        const int aid = app.ctrl_adr[i];
        const double lim = 0.98 * m->actuator_forcerange[2 * aid + 1];
        tau[k] = std::clamp(tau[k], -lim, lim);
        d->ctrl[aid] = tau[k];
    }

    app.tip_pos = tip;
    app.tip_vel = vel;
    app.tip_speed = vel.norm();
    app.drag_force = F;
    app.trail.push_back(tip);
    if (app.trail.size() > 3000) {
        app.trail.erase(app.trail.begin(), app.trail.begin() + 500);
    }

    app.scene.step(kSubsteps);
    app.sim_time += kControlPeriod;
}

// ---------------------------------------------------------------------------
// 鼠标拖动：屏幕射线与过抓取点、垂直于相机视线的平面求交
// ---------------------------------------------------------------------------
void camera_frame(const App& app, Eigen::Vector3d& pos, Eigen::Vector3d& fwd,
                  Eigen::Vector3d& up, Eigen::Vector3d& right)
{
    mjtNum hp[3], f[3], u[3], r[3];
    mjv_cameraFrame(hp, f, u, r, app.scene.data, &app.cam);
    pos = Eigen::Map<const Eigen::Vector3d>(hp);
    fwd = Eigen::Map<const Eigen::Vector3d>(f);
    up = Eigen::Map<const Eigen::Vector3d>(u);
    right = Eigen::Map<const Eigen::Vector3d>(r);
}

void update_drag_target(App& app, double mx, double my)
{
    int w = 0, h = 0;
    glfwGetWindowSize(app.window, &w, &h);
    if (w <= 0 || h <= 0) return;

    Eigen::Vector3d cpos, fwd, up, right;
    camera_frame(app, cpos, fwd, up, right);
    const double tan_half = std::tan(0.5 * kFovyDeg * kPi / 180.0);
    const double aspect = static_cast<double>(w) / static_cast<double>(h);
    const double nx = (mx / static_cast<double>(w)) * 2.0 - 1.0;
    const double ny = 1.0 - (my / static_cast<double>(h)) * 2.0;
    const Eigen::Vector3d dir =
        (fwd + right * (nx * aspect * tan_half) + up * (ny * tan_half)).normalized();

    const double denom = dir.dot(app.drag_plane_n);
    if (std::abs(denom) < 1e-6) return;
    const double t = (app.drag_anchor - cpos).dot(app.drag_plane_n) / denom;
    if (t <= 0.0) return;

    Eigen::Vector3d off = (cpos + t * dir) - app.drag_anchor;
    const double off_n = off.norm();
    if (off_n > kTargetRadius) off *= kTargetRadius / off_n;
    app.target = app.drag_anchor + off;
}

// ---------------------------------------------------------------------------
// 渲染
// ---------------------------------------------------------------------------
void add_line(mjvScene& scn, const Eigen::Vector3d& a, const Eigen::Vector3d& b,
              const float rgba[4], double width)
{
    if (scn.ngeom >= scn.maxgeom) return;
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

void add_sphere(mjvScene& scn, const Eigen::Vector3d& p, double radius, const float rgba[4])
{
    if (scn.ngeom >= scn.maxgeom) return;
    mjvGeom g;
    const double size[3] = {radius, 0.0, 0.0};
    mjv_initGeom(&g, mjGEOM_SPHERE, size, p.data(), nullptr, rgba);
    g.segid = -1;
    g.objid = -1;
    scn.geoms[scn.ngeom++] = g;
}

void append_overlays(const App& app, mjvScene& scn)
{
    // 销尖轨迹
    const float trail_rgba[4] = {0.10f, 0.85f, 0.95f, 0.95f};
    for (size_t i = 1; i < app.trail.size(); ++i) {
        add_line(scn, app.trail[i - 1], app.trail[i], trail_rgba, 5.0);
    }
    add_sphere(scn, app.tip_pos, 0.016, trail_rgba);

    // 目标点与连线
    if (app.dragging || app.auto_mode) {
        const float tgt_rgba[4] = {1.0f, 0.90f, 0.20f, 0.95f};
        add_sphere(scn, app.target, 0.013, tgt_rgba);
        const float link_rgba[4] = {1.0f, 1.0f, 1.0f, 0.35f};
        add_line(scn, app.tip_pos, app.target, link_rgba, 1.5);
    }

    // 拖动力箭头
    const double fn = app.drag_force.norm();
    if (fn > 0.05) {
        const float yellow[4] = {1.0f, 0.82f, 0.10f, 1.0f};
        const Eigen::Vector3d dir = app.drag_force / fn;
        const double len = std::clamp(0.015 * fn, 0.04, 0.35);
        const Eigen::Vector3d start = app.tip_pos;
        const Eigen::Vector3d end = start + dir * len;
        add_line(scn, start, end, yellow, 5.0);
        const Eigen::Vector3d helper =
            std::abs(dir.z()) < 0.9 ? Eigen::Vector3d(0.0, 0.0, 1.0) : Eigen::Vector3d(1.0, 0.0, 0.0);
        const Eigen::Vector3d e1 = dir.cross(helper).normalized();
        const double hl = 0.05;
        add_line(scn, end, end - dir * hl + e1 * (hl * 0.7), yellow, 5.0);
        add_line(scn, end, end - dir * hl - e1 * (hl * 0.7), yellow, 5.0);
        add_sphere(scn, start, 0.014, yellow);
    }
}

void draw_hud(const App& app, int fb_w, int fb_h)
{
    const int panel_w = 860;
    const int panel_h = 205;
    mjr_rectangle({12, fb_h - panel_h - 12, panel_w, panel_h}, 0.04f, 0.05f, 0.07f, 0.72f);
    mjr_overlay(mjFONT_BIG, mjGRID_TOPLEFT, {24, fb_h - 54, panel_w - 24, 34},
                "FREE DRAG - identified gravity + friction", nullptr, &app.con);

    char line[256];
    int y = fb_h - 92;
    const int dy = 24;
    std::snprintf(line, sizeof(line), "preset %d/4: %s   alpha=%.2f   D=%.1f Nms/rad",
                  app.preset_index + 1, kPresets[static_cast<size_t>(app.preset_index)].name,
                  app.alpha, app.damping);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {24, y, panel_w - 24, 22}, line, nullptr, &app.con);
    y -= dy;
    std::snprintf(line, sizeof(line), "drag force |F| = %.2f N   tip speed = %.3f m/s",
                  app.drag_force.norm(), app.tip_speed);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {24, y, panel_w - 24, 22}, line, nullptr, &app.con);
    y -= dy;
    std::snprintf(line, sizeof(line), "tip pos = (%.3f, %.3f, %.3f) m", app.tip_pos.x(),
                  app.tip_pos.y(), app.tip_pos.z());
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {24, y, panel_w - 24, 22}, line, nullptr, &app.con);
    y -= dy;
    const char* mode = "FREE (no drag force)";
    if (app.paused) {
        mode = "PAUSED";
    } else if (app.auto_mode) {
        mode = "AUTO DRAG";
    } else if (app.dragging) {
        mode = "MOUSE DRAG";
    } else if (app.safety_released) {
        mode = "SAFETY RELEASE (near limit / contact)";
    }
    std::snprintf(line, sizeof(line), "mode: %s   sim t = %.2f s", mode, app.sim_time);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {24, y, panel_w - 24, 22}, line, nullptr, &app.con);

    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 68, fb_w - 24, 22},
                "Keys: 1 gravity only | 2 friction 50% | 3 friction 100% | 4 friction+damping | "
                "[ ] alpha | - = D | A auto | Space pause | R reset | Esc quit",
                nullptr, &app.con);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 40, fb_w - 24, 22},
                "Mouse: Left-drag pin tip (virtual spring K=150 N/m, B=10 N*s/m, Fmax=25 N) | "
                "Right-drag rotate | Middle pan | Scroll zoom",
                nullptr, &app.con);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 14, fb_w - 24, 22},
                "tau_cmd = g_hat(q) + alpha*tau_f_hat(qd) - D*qd   (g_hat, tau_f_hat from phase-3 "
                "identification)",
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
        app->preset_index = key - GLFW_KEY_1;
        const Preset& p = kPresets[static_cast<size_t>(app->preset_index)];
        app->alpha = p.alpha;
        app->damping = p.damping;
    } else if (key == GLFW_KEY_LEFT_BRACKET) {
        app->alpha = std::clamp(app->alpha - 0.1, 0.0, 1.0);
    } else if (key == GLFW_KEY_RIGHT_BRACKET) {
        app->alpha = std::clamp(app->alpha + 0.1, 0.0, 1.0);
    } else if (key == GLFW_KEY_MINUS) {
        app->damping = std::clamp(app->damping - 2.0, 0.0, 40.0);
    } else if (key == GLFW_KEY_EQUAL || key == GLFW_KEY_KP_ADD) {
        app->damping = std::clamp(app->damping + 2.0, 0.0, 40.0);
    } else if (key == GLFW_KEY_A) {
        app->auto_mode = !app->auto_mode;
        app->dragging = false;
        app->safety_released = false;
    } else if (key == GLFW_KEY_SPACE) {
        app->paused = !app->paused;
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
        if (button == GLFW_MOUSE_BUTTON_LEFT && !app->auto_mode) {
            Eigen::Vector3d cpos, fwd, up, right;
            camera_frame(*app, cpos, fwd, up, right);
            app->drag_anchor = app->tip_pos;
            app->drag_plane_n = -fwd;
            app->dragging = true;
            app->safety_released = false;
            update_drag_target(*app, app->last_x, app->last_y);
        }
    } else if (action == GLFW_RELEASE) {
        if (button == GLFW_MOUSE_BUTTON_LEFT) {
            app->dragging = false;
        }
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
    if (app->mouse_button == GLFW_MOUSE_BUTTON_LEFT) {
        if (app->dragging) update_drag_target(*app, x, y);
    } else if (app->mouse_button == GLFW_MOUSE_BUTTON_RIGHT) {
        mjv_moveCamera(app->scene.model, mjMOUSE_ROTATE_V, dx / width, dy / height, &app->cam);
    } else if (app->mouse_button == GLFW_MOUSE_BUTTON_MIDDLE) {
        mjv_moveCamera(app->scene.model, mjMOUSE_MOVE_V, dx / width, dy / height, &app->cam);
    }
}

void scroll_callback(GLFWwindow* w, double /*xoff*/, double yoff)
{
    App* app = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!app) return;
    mjv_moveCamera(app->scene.model, mjMOUSE_ZOOM, 0.0, yoff / 40.0, &app->cam);
}

void render_frame(App& app)
{
    int fb_w = 0, fb_h = 0;
    glfwGetFramebufferSize(app.window, &fb_w, &fb_h);
    if (fb_w <= 0 || fb_h <= 0) return;

    mjv_updateScene(app.scene.model, app.scene.data, &app.opt, nullptr, &app.cam, mjCAT_ALL,
                    &app.scn);
    append_overlays(app, app.scn);

    const mjrRect viewport{0, 0, fb_w, fb_h};
    mjr_render(viewport, &app.scn, &app.con);
    draw_hud(app, fb_w, fb_h);
}

}  // namespace

int main(int argc, char** argv)
{
    init_console_utf8();
    try {
        std::string shot_path;
        double shot_time = 1.5;
        int preset_arg = -1;
        double alpha_arg = -1.0;
        double damping_arg = -1.0;
        bool auto_arg = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--shot" && i + 1 < argc) {
                shot_path = argv[++i];
            } else if (a == "--time" && i + 1 < argc) {
                shot_time = std::atof(argv[++i]);
            } else if (a == "--preset" && i + 1 < argc) {
                preset_arg = std::atoi(argv[++i]);
            } else if (a == "--alpha" && i + 1 < argc) {
                alpha_arg = std::atof(argv[++i]);
            } else if (a == "--damping" && i + 1 < argc) {
                damping_arg = std::atof(argv[++i]);
            } else if (a == "--auto") {
                auto_arg = true;
            }
        }

        App app;
        if (!init_app(app)) {
            return 1;
        }
        if (preset_arg >= 1 && preset_arg <= 4) {
            app.preset_index = preset_arg - 1;
            app.alpha = kPresets[static_cast<size_t>(app.preset_index)].alpha;
            app.damping = kPresets[static_cast<size_t>(app.preset_index)].damping;
        }
        if (alpha_arg >= 0.0) app.alpha = alpha_arg;
        if (damping_arg >= 0.0) app.damping = damping_arg;
        app.auto_mode = auto_arg;

        if (!glfwInit()) {
            std::cerr << "[error] GLFW 初始化失败\n";
            return 1;
        }
        if (!shot_path.empty()) {
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        }
        app.window = glfwCreateWindow(1400, 900,
                                      "Panda Phase 3 - Free drag (identified parameters)",
                                      nullptr, nullptr);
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
        app.cam.lookat[0] = 0.34;
        app.cam.lookat[1] = 0.0;
        app.cam.lookat[2] = 0.42;
        app.cam.distance = 1.75;
        app.cam.azimuth = 135.0;
        app.cam.elevation = -15.0;

        mjv_defaultOption(&app.opt);
        mjv_defaultScene(&app.scn);
        mjr_defaultContext(&app.con);
        mjv_makeScene(app.scene.model, &app.scn, 12000);
        mjr_makeContext(app.scene.model, &app.con, mjFONTSCALE_100);

        reset_app(app);

        // ---- 截图模式 ----
        if (!shot_path.empty()) {
            while (app.sim_time < shot_time - 1e-9) {
                control_step(app);
            }
            render_frame(app);
            save_framebuffer_bmp(app.window, shot_path.c_str());
            std::printf("[info] preset=%d alpha=%.2f D=%.1f |F|=%.2f N tip=(%.3f, %.3f, %.3f) "
                        "speed=%.3f m/s\n",
                        app.preset_index + 1, app.alpha, app.damping, app.drag_force.norm(),
                        app.tip_pos.x(), app.tip_pos.y(), app.tip_pos.z(), app.tip_speed);

            mjr_freeContext(&app.con);
            mjv_freeScene(&app.scn);
            glfwDestroyWindow(app.window);
            glfwTerminate();
            mj_deleteData(app.grav.scratch);
            return 0;
        }

        // ---- 交互模式 ----
        std::printf("Panda Phase 3 - free drag with identified parameters\n");
        std::printf("tau_cmd = g_hat(q) + alpha*tau_f_hat(qd) - D*qd\n");
        std::printf("Presets: 1 gravity only (0,0) | 2 friction 50%% (0.5,0) | "
                    "3 friction 100%% (1,0) | 4 friction+damping (1,15)\n");
        std::printf("Mouse: left-drag pin tip to pull the arm, right-drag rotate, middle pan, "
                    "scroll zoom\n");
        std::printf("Keys: 1-4 preset, [ ] alpha, -/= D, A auto, Space pause, R reset, Esc quit\n");

        while (!glfwWindowShouldClose(app.window)) {
            const double now = glfwGetTime();
            const double frame_dt = std::min(now - app.last_wall, 0.05);
            app.last_wall = now;

            if (!app.paused) {
                app.accumulator += frame_dt;
                while (app.accumulator >= kControlPeriod) {
                    control_step(app);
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
        mj_deleteData(app.grav.scratch);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}

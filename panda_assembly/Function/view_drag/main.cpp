// 阶段三 · 拖动与释放 3D 并排对比演示。
//
// 同一场景里 4 台 Panda 一字排开（scenes/panda_pin_torque_x4.xml，力矩控制 + 真实摩擦），
// 同步运行 drag_test 的 4 组配置：
//   GRAVITY ONLY      (alpha=0,   D=0)    仅重力补偿
//   FRICTION 50%      (alpha=0.5, D=0)    50% 摩擦补偿
//   FRICTION 100%     (alpha=1,   D=0)    100% 摩擦补偿（无阻尼）
//   FRICTION + DAMPING(alpha=1,   D=15)   100% 摩擦补偿 + 阻尼
// 控制器：tau_cmd = g_hat(q) + alpha * tau_f_hat(qd) - D * qd
// 每台机器人销尖同步施加沿 -z 的梯形外力脉冲（F0=3.5 N：0.15 s 上升、0.40 s 保持、
// 0.10 s 下降，随后 0.60 s 释放观察），3D 中黄色箭头表示当前外力，彩色轨迹为销尖路径。
//
// 运行：
//     build\bin\panda_view_drag.exe [--speed 0.5]
// 按键：
//     Space  暂停 / 继续
//     R      重播
//     - / =  减速 / 加速回放（0.1x ~ 4x）
//     鼠标左键 旋转   中键 平移   右键/滚轮 缩放
//     Esc    退出
// 调试截图（无交互推进到指定仿真时刻后保存一帧 BMP 并退出）：
//     build\bin\panda_view_drag.exe --shot out.bmp --time 0.75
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

constexpr int kNumRobots = 4;
constexpr double kControlPeriod = 0.002;
constexpr int kSubsteps = 4;

// 与 drag_test 完全一致的外力脉冲参数
constexpr double kForceN = 3.5;
constexpr double kRampUp = 0.15;
constexpr double kHold = 0.40;
constexpr double kRampDown = 0.10;
constexpr double kPost = 0.60;
constexpr double kReleaseTime = kRampUp + kHold + kRampDown;  // 0.65 s
constexpr double kTotalTime = kReleaseTime + kPost;           // 1.25 s

struct ConfigSpec {
    const char* label;  // HUD 显示名
    double alpha;
    double damping;
    float color[3];
};

// 从左到右（y = -1.2 ... +1.2），配色与 drag_test 曲线一致（C0 / C1 / C3 / C2）
const std::array<ConfigSpec, kNumRobots> kConfigs{{
    {"GRAVITY ONLY", 0.0, 0.0, {0.1216f, 0.4667f, 0.7059f}},
    {"FRICTION 50%", 0.5, 0.0, {1.0000f, 0.4980f, 0.0549f}},
    {"FRICTION 100%", 1.0, 0.0, {0.8392f, 0.1529f, 0.1569f}},
    {"FRICTION + DAMPING", 1.0, 15.0, {0.1725f, 0.6275f, 0.1725f}},
}};

const std::array<double, kNumRobots> kYOffsets{-1.2, -0.4, 0.4, 1.2};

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

// 重力前馈估计：用单机模型回归矩阵，四台机器人相对基座构型相同，可共用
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

double force_profile(double t)
{
    if (t < kRampUp) return kForceN * (t / kRampUp);
    if (t < kRampUp + kHold) return kForceN;
    if (t < kRampUp + kHold + kRampDown) {
        return kForceN * (1.0 - (t - kRampUp - kHold) / kRampDown);
    }
    return 0.0;
}

struct RobotView {
    ConfigSpec spec{};
    double y_offset = 0.0;
    std::array<int, panda::kNumArmJoints> joint_ids{};
    std::array<int, panda::kNumArmJoints> qpos_adr{};
    std::array<int, panda::kNumArmJoints> dof_adr{};
    std::array<int, panda::kNumArmJoints> ctrl_adr{};
    ArmVector q_min = ArmVector::Zero();
    ArmVector q_max = ArmVector::Zero();
    int site_id = -1;
    int pin_body_id = -1;

    // 运行态
    Eigen::Vector3d tip_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d tip_vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d p_release = Eigen::Vector3d::Zero();
    double force = 0.0;
    double tip_speed = 0.0;
    double drift = 0.0;
    double max_speed_after_release = 0.0;
    bool released = false;
    std::vector<Eigen::Vector3d> trail;
};

struct App {
    mjModel* m = nullptr;
    mjData* d = nullptr;
    std::array<RobotView, kNumRobots> robots{};

    // 单机场景仅用于重力回归（不参与渲染）
    panda::PandaScene single_scene;
    GravityEval grav;
    FrictionParams fp;

    double sim_time = 0.0;
    double playback_speed = 0.5;  // 默认 0.5x 慢放，便于观察
    bool paused = false;
    bool finished = false;
    double accumulator = 0.0;
    double last_wall = 0.0;

    mjvCamera cam{};
    mjvOption opt{};
    mjvScene scn{};
    mjrContext con{};
    GLFWwindow* window = nullptr;

    // 鼠标交互
    int mouse_button = 0;
    double last_x = 0.0;
    double last_y = 0.0;

    std::vector<double> jacp;
    std::vector<double> jacr;
};

bool init_model_and_robots(App& app)
{
    const std::filesystem::path scene_path =
        std::filesystem::path(PANDA_ASSEMBLY_ROOT) / "scenes" / "panda_pin_torque_x4.xml";
    char error[1000] = "Could not load model";
    app.m = mj_loadXML(scene_path.string().c_str(), nullptr, error, sizeof(error));
    if (!app.m) {
        std::cerr << "[error] 加载 4 机场景失败: " << error << "\n";
        return false;
    }
    app.d = mj_makeData(app.m);
    app.jacp.assign(3 * static_cast<size_t>(app.m->nv), 0.0);
    app.jacr.assign(3 * static_cast<size_t>(app.m->nv), 0.0);

    for (int r = 0; r < kNumRobots; ++r) {
        RobotView& rv = app.robots[static_cast<size_t>(r)];
        rv.spec = kConfigs[static_cast<size_t>(r)];
        rv.y_offset = kYOffsets[static_cast<size_t>(r)];
        const std::string prefix = "r" + std::to_string(r) + "_";
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            const std::string jname = prefix + "joint" + std::to_string(k + 1);
            const std::string aname = prefix + "joint" + std::to_string(k + 1) + "_act";
            const int jid = mj_name2id(app.m, mjOBJ_JOINT, jname.c_str());
            const int aid = mj_name2id(app.m, mjOBJ_ACTUATOR, aname.c_str());
            if (jid < 0 || aid < 0) {
                std::cerr << "[error] 4 机场景缺少关节/执行器: " << jname << " / " << aname << "\n";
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
        rv.site_id = mj_name2id(app.m, mjOBJ_SITE, site_name.c_str());
        const std::string pin_name = prefix + "pin";
        rv.pin_body_id = mj_name2id(app.m, mjOBJ_BODY, pin_name.c_str());
        if (rv.site_id < 0 || rv.pin_body_id < 0) {
            std::cerr << "[error] 4 机场景缺少 site/body: " << site_name << " / " << pin_name << "\n";
            return false;
        }
    }
    return true;
}

void reset_app(App& app)
{
    mj_resetDataKeyframe(app.m, app.d, 0);  // 关键帧含 4 台 home 姿态与夹爪 ctrl=0.04
    mj_forward(app.m, app.d);

    // 初始重力补偿（此时速度为 0，摩擦/阻尼补偿均为 0）
    const ArmVector q0 = app.single_scene.home_q;
    const ArmVector tau_g0 = app.grav.at(q0);
    for (int r = 0; r < kNumRobots; ++r) {
        RobotView& rv = app.robots[static_cast<size_t>(r)];
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const int aid = rv.ctrl_adr[static_cast<size_t>(k)];
            const double lim = 0.98 * app.m->actuator_forcerange[2 * aid + 1];
            app.d->ctrl[aid] = std::clamp(tau_g0[k], -lim, lim);
        }
        rv.tip_pos = Eigen::Map<const Eigen::Vector3d>(app.d->site_xpos + 3 * rv.site_id);
        rv.tip_vel.setZero();
        rv.p_release = rv.tip_pos;
        rv.force = 0.0;
        rv.tip_speed = 0.0;
        rv.drift = 0.0;
        rv.max_speed_after_release = 0.0;
        rv.released = false;
        rv.trail.clear();
        rv.trail.push_back(rv.tip_pos);
    }
    app.sim_time = 0.0;
    app.paused = false;
    app.finished = false;
    app.accumulator = 0.0;
    app.last_wall = glfwGetTime();
}

void control_step(App& app)
{
    const double t = app.sim_time;
    mjData* d = app.d;
    const mjModel* m = app.m;
    mj_forward(m, d);  // 刷新运动学（外力施加点、site 雅可比）

    for (int i = 0; i < m->nv; ++i) d->qfrc_applied[i] = 0.0;
    const double f_mag = force_profile(t);
    if (f_mag > 0.0) {
        const double fvec[3] = {0.0, 0.0, -f_mag};
        const double tq0[3] = {0.0, 0.0, 0.0};
        for (int r = 0; r < kNumRobots; ++r) {
            const RobotView& rv = app.robots[static_cast<size_t>(r)];
            const double point[3] = {d->site_xpos[3 * rv.site_id + 0],
                                     d->site_xpos[3 * rv.site_id + 1],
                                     d->site_xpos[3 * rv.site_id + 2]};
            mj_applyFT(m, d, fvec, tq0, point, rv.pin_body_id, d->qfrc_applied);
        }
    }

    for (int r = 0; r < kNumRobots; ++r) {
        RobotView& rv = app.robots[static_cast<size_t>(r)];
        ArmVector q = ArmVector::Zero();
        ArmVector qd = ArmVector::Zero();
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            q[i] = d->qpos[rv.qpos_adr[i]];
            qd[i] = d->qvel[rv.dof_adr[i]];
        }
        const ArmVector tau_g = app.grav.at(q);
        ArmVector tau = tau_g + rv.spec.alpha * panda::friction_compensation(app.fp, qd) -
                        rv.spec.damping * qd;
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            const int aid = rv.ctrl_adr[i];
            const double lim = 0.98 * m->actuator_forcerange[2 * aid + 1];
            tau[k] = std::clamp(tau[k], -lim, lim);
            d->ctrl[aid] = tau[k];
        }

        // 当前状态记录：销尖位置/速度
        rv.force = f_mag;
        rv.tip_pos = Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * rv.site_id);
        mj_jacSite(m, d, app.jacp.data(), app.jacr.data(), rv.site_id);
        Eigen::Vector3d v = Eigen::Vector3d::Zero();
        for (int i = 0; i < m->nv; ++i) {
            v.x() += app.jacp[static_cast<size_t>(i)] * d->qvel[i];
            v.y() += app.jacp[static_cast<size_t>(m->nv + i)] * d->qvel[i];
            v.z() += app.jacp[static_cast<size_t>(2 * m->nv + i)] * d->qvel[i];
        }
        rv.tip_vel = v;
        rv.tip_speed = v.norm();
        if (!rv.released && t >= kReleaseTime - 1e-9) {
            rv.released = true;
            rv.p_release = rv.tip_pos;
        }
        if (rv.released) {
            rv.drift = (rv.tip_pos - rv.p_release).norm();
            rv.max_speed_after_release = std::max(rv.max_speed_after_release, rv.tip_speed);
        }
        rv.trail.push_back(rv.tip_pos);
    }

    for (int s = 0; s < kSubsteps; ++s) {
        mj_step(m, d);
    }
    app.sim_time += kControlPeriod;
    if (app.sim_time >= kTotalTime - 1e-9) {
        app.sim_time = kTotalTime;
        app.finished = true;
    }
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

void append_overlays(App& app, mjvScene& scn)
{
    const float yellow[4] = {1.0f, 0.82f, 0.10f, 1.0f};
    for (int r = 0; r < kNumRobots; ++r) {
        const RobotView& rv = app.robots[static_cast<size_t>(r)];
        // 销尖轨迹与当前位置标记
        const float trail_rgba[4] = {rv.spec.color[0], rv.spec.color[1], rv.spec.color[2], 0.95f};
        for (size_t i = 1; i < rv.trail.size(); ++i) {
            add_line(scn, rv.trail[i - 1], rv.trail[i], trail_rgba, 6.0);
        }
        add_sphere(scn, rv.tip_pos, 0.016, trail_rgba);
        if (rv.released) {
            const float rel_rgba[4] = {1.0f, 1.0f, 1.0f, 0.85f};
            add_sphere(scn, rv.p_release, 0.010, rel_rgba);
        }
        // 外力箭头（长度 ∝ 当前外力，沿 -z）
        if (rv.force > 0.01) {
            const Eigen::Vector3d start = rv.tip_pos;
            const double len = 0.10 * rv.force;  // 3.5 N -> 0.35 m
            const Eigen::Vector3d end = start + Eigen::Vector3d(0.0, 0.0, -len);
            add_line(scn, start, end, yellow, 5.0);
            add_line(scn, end, end + Eigen::Vector3d(0.045, 0.0, 0.065), yellow, 5.0);
            add_line(scn, end, end + Eigen::Vector3d(-0.045, 0.0, 0.065), yellow, 5.0);
            add_sphere(scn, start, 0.014, yellow);
        }
    }
}

void draw_hud(const App& app, int fb_w, int fb_h)
{
    const int col_w = fb_w / kNumRobots;
    const int top_h = 205;

    mjr_rectangle({0, fb_h - top_h, fb_w, top_h}, 0.04f, 0.05f, 0.07f, 0.72f);
    for (int r = 0; r < kNumRobots; ++r) {
        const RobotView& rv = app.robots[static_cast<size_t>(r)];
        const int x0 = r * col_w;
        mjr_rectangle({x0 + 10, fb_h - 8, col_w - 20, 5}, rv.spec.color[0], rv.spec.color[1],
                      rv.spec.color[2], 1.0f);
        mjr_overlay(mjFONT_BIG, mjGRID_TOPLEFT, {x0 + 10, fb_h - 44, col_w - 20, 34},
                    rv.spec.label, nullptr, &app.con);

        char line[160];
        int y = fb_h - 82;
        const int dy = 23;
        std::snprintf(line, sizeof(line), "alpha=%4.1f  D=%4.0f Nms/rad", rv.spec.alpha,
                      rv.spec.damping);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr,
                    &app.con);
        y -= dy;
        std::snprintf(line, sizeof(line), "force      %6.2f N", rv.force);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr,
                    &app.con);
        y -= dy;
        std::snprintf(line, sizeof(line), "tip speed  %6.3f m/s", rv.tip_speed);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr,
                    &app.con);
        y -= dy;
        std::snprintf(line, sizeof(line), "tip z      %6.3f m", rv.tip_pos.z());
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr,
                    &app.con);
        y -= dy;
        std::snprintf(line, sizeof(line), "drift      %6.3f m%s", rv.drift,
                      rv.released ? "  [released]" : "  [dragging]");
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {x0 + 10, y, col_w - 20, 22}, line, nullptr,
                    &app.con);
    }

    char status[256];
    std::snprintf(status, sizeof(status),
                  "Phase 3 drag & release | F0=%.1f N (-z) | t=%.2f/%.2f s | %s | playback %.2fx",
                  kForceN, app.sim_time, kTotalTime,
                  app.finished ? "FINISHED - press R to replay"
                               : (app.paused ? "PAUSED" : "RUNNING"),
                  app.playback_speed);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 68, fb_w - 24, 22}, status, nullptr, &app.con);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 40, fb_w - 24, 22},
                "tau_cmd = g_hat(q) + alpha*tau_f_hat(qd) - D*qd   |   yellow arrow: tip force (-z), "
                "trail: tip path",
                nullptr, &app.con);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, {12, 14, fb_w - 24, 22},
                "Keys: Space pause | R replay | -/= playback speed | Mouse: L rotate  M pan  "
                "R/scroll zoom | Esc quit",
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
    } else if (key == GLFW_KEY_SPACE) {
        if (!app->finished) app->paused = !app->paused;
    } else if (key == GLFW_KEY_R) {
        reset_app(*app);
    } else if (key == GLFW_KEY_MINUS) {
        app->playback_speed = std::max(0.1, app->playback_speed / 1.5);
    } else if (key == GLFW_KEY_EQUAL || key == GLFW_KEY_KP_ADD) {
        app->playback_speed = std::min(4.0, app->playback_speed * 1.5);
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
        double shot_time = 0.75;
        double speed = 0.5;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--shot" && i + 1 < argc) {
                shot_path = argv[++i];
            } else if (a == "--time" && i + 1 < argc) {
                shot_time = std::atof(argv[++i]);
            } else if (a == "--speed" && i + 1 < argc) {
                speed = std::atof(argv[++i]);
            }
        }

        App app;
        app.playback_speed = speed;
        if (!init_model_and_robots(app)) {
            return 1;
        }

        // 辨识参数（与 drag_test 相同的控制器参数来源）
        const std::filesystem::path phase3_dir =
            std::filesystem::path(PANDA_ASSEMBLY_ROOT) / "runs" / "phase3";
        const auto pi_g =
            load_gravity_params(phase3_dir / "identify_gravity" / "gravity_params.csv");
        app.fp = load_friction_params(phase3_dir / "identify_friction" / "identified_friction.csv");

        app.single_scene.load("scenes/panda_pin_torque.xml");
        app.grav.m = app.single_scene.model;
        app.grav.scratch = mj_makeData(app.single_scene.model);
        app.grav.info = panda::make_dynamics_model_info(app.single_scene.model);
        app.grav.pi = pi_g;
        mj_resetDataKeyframe(app.single_scene.model, app.grav.scratch, 0);

        if (!glfwInit()) {
            std::cerr << "[error] GLFW 初始化失败\n";
            return 1;
        }
        if (!shot_path.empty()) {
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        }
        app.window = glfwCreateWindow(1600, 950,
                                      "Panda Phase 3 - Drag & release: friction comp / damping",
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
        app.cam.lookat[0] = 0.32;
        app.cam.lookat[1] = 0.0;
        app.cam.lookat[2] = 0.40;
        app.cam.distance = 4.3;
        app.cam.azimuth = 135.0;
        app.cam.elevation = -15.0;

        mjv_defaultOption(&app.opt);
        mjv_defaultScene(&app.scn);
        mjr_defaultContext(&app.con);
        mjv_makeScene(app.m, &app.scn, 16000);
        mjr_makeContext(app.m, &app.con, mjFONTSCALE_100);

        reset_app(app);

        // ---- 截图模式 ----
        if (!shot_path.empty()) {
            while (!app.finished && app.sim_time < shot_time - 1e-9) {
                control_step(app);
            }
            render_frame(app);
            save_framebuffer_bmp(app.window, shot_path.c_str());

            mjr_freeContext(&app.con);
            mjv_freeScene(&app.scn);
            glfwDestroyWindow(app.window);
            glfwTerminate();
            mj_deleteData(app.grav.scratch);
            mj_deleteData(app.d);
            mj_deleteModel(app.m);
            return 0;
        }

        // ---- 交互模式 ----
        std::printf("Panda Phase 3 - drag & release (4 configs side by side)\n");
        std::printf("F0=%.1f N along -z: ramp %.2f s, hold %.2f s, down %.2f s, post %.2f s\n",
                    kForceN, kRampUp, kHold, kRampDown, kPost);
        std::printf("Keys: Space pause, R replay, -/= speed, Esc quit; mouse rotate/pan/zoom\n");

        while (!glfwWindowShouldClose(app.window)) {
            const double now = glfwGetTime();
            const double frame_dt = std::min(now - app.last_wall, 0.05);
            app.last_wall = now;

            if (!app.paused && !app.finished) {
                app.accumulator += frame_dt * app.playback_speed;
                while (app.accumulator >= kControlPeriod && !app.finished) {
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
        mj_deleteData(app.d);
        mj_deleteModel(app.m);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}

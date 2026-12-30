//==============================================================================
// viewer.cpp —— 主查看器实现（复刻 RobotLab / MuJoCo Studio 界面）
//
// 界面结构（与参考项目 mujoco_simulate 一致）：
//   顶部：主菜单栏 File/View/Theme/Help  +  工具栏（Reset/Pause/Run/Speed/Step）
//   左侧：Options / Help 标签面板
//   右侧：Explorer / Inspector 标签面板
//   底部：Console（日志 + 命令输入行） +  状态栏
//   中央：3D 视口（MuJoCo 渲染）
//==============================================================================
#include "viewer.hpp"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <thread>
#include <array>
#include <vector>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <mujoco/mujoco.h>
#include <imgui/imgui.h>
#include <imgui/imgui_impl_glfw.h>
#include <imgui/imgui_impl_opengl3.h>

#include "model_path.h"

using fangzhen::kModels;
using fangzhen::kModelCount;

namespace fangzhen
{
namespace viewer
{
    namespace
    {
        // Studio 风格布局常量（逻辑像素）
        constexpr float kStatusBarHeight = 24.0f;
        constexpr float kConsoleSplitterHeight = 5.0f;
        constexpr float kConsoleMinHeight = 90.0f;
        constexpr float kConsoleViewportGap = 160.0f;

        // 将 3D 世界点投影到屏幕「窗口坐标」（用 MuJoCo 原生相机，避免手动推导符号错误）。
        // 返回 false 表示点在相机后方 / 视锥高度非法。
        bool project_world_to_screen(GLFWwindow* window, const mjvScene* scene,
                                     const double world_pos[3],
                                     float& out_sx, float& out_sy)
        {
            mjtNum headpos[3], forward[3], up[3];
            mjv_cameraInModel(headpos, forward, up, scene);

            // right = forward × up（右手系：right 指向屏幕右侧）
            double right[3] = {
                forward[1] * up[2] - forward[2] * up[1],
                forward[2] * up[0] - forward[0] * up[2],
                forward[0] * up[1] - forward[1] * up[0]
            };
            const double r_len = std::sqrt(right[0] * right[0] + right[1] * right[1] +
                                           right[2] * right[2]);
            if (r_len < 1e-10) return false;
            right[0] /= r_len; right[1] /= r_len; right[2] /= r_len;

            // world → 相机 head 向量
            const double v[3] = { world_pos[0] - headpos[0],
                                  world_pos[1] - headpos[1],
                                  world_pos[2] - headpos[2] };

            // 沿 forward 的深度（正 = 在相机前方）
            const double depth = v[0] * forward[0] + v[1] * forward[1] + v[2] * forward[2];
            if (depth < 0.001) return false;

            // 相机空间坐标（right = 屏幕 X，up = 屏幕 Y）
            const double cx = v[0] * right[0] + v[1] * right[1] + v[2] * right[2];
            const double cy = v[0] * up[0] + v[1] * up[1] + v[2] * up[2];

            // 透视投影（用 MuJoCo 单位距离视锥高度计算焦距）
            int fb_w = 0, fb_h = 0, win_w = 0, win_h = 0;
            glfwGetFramebufferSize(window, &fb_w, &fb_h);
            glfwGetWindowSize(window, &win_w, &win_h);
            if (fb_h <= 0 || win_w <= 0 || win_h <= 0) return false;

            const double fheight = mjv_frustumHeight(scene);
            if (fheight <= 1e-10) return false;
            const double focal = static_cast<double>(fb_h) / 2.0 * depth / fheight;

            const double fsx = cx / depth * focal + fb_w / 2.0;
            const double fsy = -(cy / depth * focal) + fb_h / 2.0;

            // framebuffer → 窗口坐标
            out_sx = static_cast<float>(fsx * win_w / fb_w);
            out_sy = static_cast<float>(fsy * win_h / fb_h);
            return true;
        }

        // 读取阶段三辨识出的重力参数（28 个）与摩擦参数（7×fc + 7×fv）
        bool load_gravity_params_file(const std::filesystem::path& path,
                                      Eigen::Matrix<double, panda::kGravityParamDim, 1>& pi)
        {
            std::ifstream in(path);
            if (!in) return false;
            std::string line;
            std::getline(in, line);
            std::stringstream ss(line);
            std::string tok;
            int idx = 0;
            while (std::getline(ss, tok, ','))
            {
                if (idx >= panda::kGravityParamDim) break;
                pi[idx++] = std::stod(tok);
            }
            return idx == panda::kGravityParamDim;
        }

        bool load_friction_params_file(const std::filesystem::path& path, panda::FrictionParams& fp)
        {
            std::ifstream in(path);
            if (!in) return false;
            std::string line;
            std::getline(in, line);  // 表头
            int count = 0;
            while (std::getline(in, line))
            {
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
            return count == panda::kNumArmJoints;
        }
    }

    //==========================================================================
    // 构造 / 析构
    //==========================================================================
    Viewer::Viewer() {}
    Viewer::~Viewer() { shutdown(); }

    // 调试截图：读取当前帧缓冲并写成 24 位 BMP
    void Viewer::save_framebuffer_bmp(const char* path)
    {
        int w = 0, h = 0;
        glfwGetFramebufferSize(window_, &w, &h);
        if (w <= 0 || h <= 0) return;

        std::vector<unsigned char> rgb(static_cast<size_t>(w) * h * 3);
        glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());

        const int rowSize = (w * 3 + 3) & ~3;
        const int dataSize = rowSize * h;
        const int fileSize = 54 + dataSize;
        std::vector<unsigned char> buf(fileSize, 0);

        buf[0] = 'B'; buf[1] = 'M';
        std::memcpy(&buf[2], &fileSize, 4);
        int off = 54; std::memcpy(&buf[10], &off, 4);
        int hdr = 40; std::memcpy(&buf[14], &hdr, 4);
        std::memcpy(&buf[18], &w, 4);
        std::memcpy(&buf[22], &h, 4);
        short planes = 1, bpp = 24;
        std::memcpy(&buf[26], &planes, 2);
        std::memcpy(&buf[28], &bpp, 2);
        std::memcpy(&buf[34], &dataSize, 4);

        for (int y = 0; y < h; ++y)
        {
            unsigned char* dst = buf.data() + 54 + static_cast<size_t>(y) * rowSize;
            const unsigned char* src = rgb.data() + static_cast<size_t>(y) * w * 3;
            for (int x = 0; x < w; ++x)
            {
                dst[x * 3 + 0] = src[x * 3 + 2];
                dst[x * 3 + 1] = src[x * 3 + 1];
                dst[x * 3 + 2] = src[x * 3 + 0];
            }
        }

        FILE* f = std::fopen(path, "wb");
        if (f)
        {
            std::fwrite(buf.data(), 1, buf.size(), f);
            std::fclose(f);
            std::printf("[shot] 已保存 %s (%dx%d)\n", path, w, h);
        }
    }

    //==========================================================================
    // 初始化
    //==========================================================================
    void Viewer::init_window()
    {
        if (!glfwInit())
        {
            mju_error("GLFW 初始化失败");
        }

        window_ = glfwCreateWindow(1600, 950, "fangzhen - RobotLab UI", nullptr, nullptr);
        if (!window_)
        {
            mju_error("GLFW 窗口创建失败");
        }
        glfwMakeContextCurrent(window_);
        glfwSwapInterval(1);

        glfwSetWindowUserPointer(window_, this);
        glfwSetKeyCallback(window_, &Viewer::key_callback);
        glfwSetCursorPosCallback(window_, &Viewer::cursor_callback);
        glfwSetMouseButtonCallback(window_, &Viewer::button_callback);
        glfwSetScrollCallback(window_, &Viewer::scroll_callback);
        glfwSetWindowSizeCallback(window_, &Viewer::resize_callback);
    }

    void Viewer::init_imgui()
    {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();

        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = "viewer_layout.ini";
        io.ConfigInputTextEnterKeepActive = true;

        float scale_x = 1.0f, scale_y = 1.0f;
        glfwGetWindowContentScale(window_, &scale_x, &scale_y);
        ui_scale_ = std::clamp((std::max)(scale_x, scale_y), 1.0f, 3.0f);

        ui::load_fonts();
        ui::apply_theme(ui_theme_, ui_scale_);

        ImGui_ImplGlfw_InitForOpenGL(window_, true);
        ImGui_ImplOpenGL3_Init("#version 130");

        console_log_.push_back("[info] 仿真查看器已启动");
        console_log_.push_back("[info] 输入 help 查看可用命令");
    }

    //==========================================================================
    // 模型加载
    //==========================================================================
    void Viewer::load_model(int index)
    {
        if (index < 0 || index >= kModelCount)
        {
            return;
        }
        const char* path = kModels[index].path;

        char error[1000] = "Could not load model";
        mjModel* new_m = mj_loadXML(path, nullptr, error, 1000);
        if (!new_m)
        {
            std::fprintf(stderr, "加载模型失败 [%s]: %s\n%s\n",
                         kModels[index].name, path, error);
            console_log_.push_back(std::string("[error] 加载模型失败: ") + error);
            return;
        }
        mjData* new_d = mj_makeData(new_m);
        // 优先用模型第 0 个关键帧作为初始姿态（如 Panda 的 home）；无关键帧时回落默认零位
        if (new_m->nkey > 0)
        {
            mj_resetDataKeyframe(new_m, new_d, 0);
        }

        if (teach_scratch_)
        {
            mj_deleteData(teach_scratch_);
            teach_scratch_ = nullptr;
        }
        if (m_)
        {
            mjv_freeScene(&scn_);
            mjr_freeContext(&con_);
            mj_deleteData(d_);
            mj_deleteModel(m_);
        }

        m_ = new_m;
        d_ = new_d;
        cur_model_ = index;
        selected_joint_ = 0;

        // 末端 site（示教模式用）；不同模型 site 名不同，按候选名查找，找不到则禁用示教
        eef_site_ = -1;
        for (const char* site_name : {"ur5e_eef_site", "panda_eef_site", "eef_site", "tcp",
                                      "pin_tip"})
        {
            const int sid = mj_name2id(m_, mjOBJ_SITE, site_name);
            if (sid >= 0)
            {
                eef_site_ = sid;
                break;
            }
        }
        teach_mode_ = false;
        teach_dragging_ = false;
        teach_torque_mode_ = false;
        pin_body_id_ = -1;
        teach_force_[0] = teach_force_[1] = teach_force_[2] = 0.0;
        for (int i = 0; i < 6; ++i)
        {
            adm_vel_[i] = 0.0;
            virtual_wrench_[i] = 0.0;
        }

        // Panda + pin 力矩场景：加载阶段三辨识参数，示教改为力矩拖动
        if (eef_site_ >= 0 && mj_name2id(m_, mjOBJ_SITE, "pin_tip") >= 0)
        {
            const std::filesystem::path phase3_dir =
                std::filesystem::path(PANDA_ASSEMBLY_ROOT) / "runs" / "phase3";
            const bool ok_g = load_gravity_params_file(
                phase3_dir / "identify_gravity" / "gravity_params.csv", teach_pi_g_);
            const bool ok_f = load_friction_params_file(
                phase3_dir / "identify_friction" / "identified_friction.csv", teach_fp_);
            pin_body_id_ = mj_name2id(m_, mjOBJ_BODY, "pin");
            if (ok_g && ok_f && pin_body_id_ >= 0)
            {
                try
                {
                    teach_info_ = panda::make_dynamics_model_info(m_);
                    teach_scratch_ = mj_makeData(m_);
                    mj_resetDataKeyframe(m_, teach_scratch_, 0);
                    bool act_ok = true;
                    for (int k = 0; k < panda::kNumArmJoints; ++k)
                    {
                        int aid = -1;
                        for (int a = 0; a < m_->nu; ++a)
                        {
                            if (m_->actuator_trntype[a] == mjTRN_JOINT &&
                                m_->actuator_trnid[2 * a] ==
                                    teach_info_.joint_ids[static_cast<size_t>(k)] &&
                                m_->actuator_biastype[a] == mjBIAS_NONE)
                            {
                                aid = a;
                                break;
                            }
                        }
                        if (aid < 0)
                        {
                            act_ok = false;
                            break;
                        }
                        teach_act_ids_[static_cast<size_t>(k)] = aid;
                    }
                    if (act_ok)
                    {
                        teach_torque_mode_ = true;
                    }
                    else
                    {
                        mj_deleteData(teach_scratch_);
                        teach_scratch_ = nullptr;
                    }
                }
                catch (...)
                {
                    if (teach_scratch_)
                    {
                        mj_deleteData(teach_scratch_);
                        teach_scratch_ = nullptr;
                    }
                }
            }
            else
            {
                console_log_.push_back(
                    "[warn] 未找到阶段三辨识参数（先运行 panda_identify_gravity / "
                    "panda_identify_friction），示教回退为运动学/IK 模式");
            }
        }
        if (teach_torque_mode_)
        {
            console_log_.push_back(
                "[info] Panda 示教：使用阶段三辨识参数力矩拖动（alpha=1.0, D=8.0）");
        }

        mjv_defaultCamera(&cam_);
        mjv_defaultOption(&opt_);
        mjv_defaultPerturb(&perturb_);
        mjv_defaultScene(&scn_);
        mjr_defaultContext(&con_);

        // 注意：mjRND_* 渲染标志属于 mjvScene.flags（不是 mjvOption.flags）。
        // mjvOption.flags 用的是 mjVIS_* 索引，写错会误关贴图等。
        scn_.flags[mjRND_WIREFRAME] = 0;
        perturb_active_ = 0;

        mjv_makeScene(m_, &scn_, 2000);
        mjr_makeContext(m_, &con_, mjFONTSCALE_150);

        frame_camera();

        if (window_)
        {
            std::string title = std::string("fangzhen - ") + kModels[index].name +
                                " - " + std::string(m_->names);
            glfwSetWindowTitle(window_, title.c_str());
        }

        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[info] 已切换模型 [%d/%d] %s (关节 %d, 执行器 %d)",
                      index + 1, kModelCount, kModels[index].name,
                      static_cast<int>(m_->njnt), static_cast<int>(m_->nu));
        console_log_.push_back(buf);
        std::printf("%s\n", buf);
    }

    void Viewer::frame_camera()
    {
        mjv_defaultCamera(&cam_);
        mj_forward(m_, d_);

        double lo[3] = { 1e30, 1e30, 1e30 };
        double hi[3] = { -1e30, -1e30, -1e30 };
        int count = 0;
        for (int i = 0; i < m_->ngeom; ++i)
        {
            if (m_->geom_type[i] == mjGEOM_PLANE)
            {
                continue;
            }
            const double* p = d_->geom_xpos + 3 * i;
            for (int k = 0; k < 3; ++k)
            {
                if (p[k] < lo[k]) lo[k] = p[k];
                if (p[k] > hi[k]) hi[k] = p[k];
            }
            ++count;
        }

        double ctr[3] = { 0.0, 0.0, 0.0 };
        double radius = 0.5;
        if (count > 0)
        {
            for (int k = 0; k < 3; ++k)
            {
                ctr[k] = 0.5 * (lo[k] + hi[k]);
            }
            double d2 = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                double e = hi[k] - lo[k];
                d2 += e * e;
            }
            radius = 0.5 * mju_sqrt(d2);
        }
        if (radius < 1e-3)
        {
            radius = 0.5;
        }

        cam_.type = mjCAMERA_FREE;
        cam_.lookat[0] = ctr[0];
        cam_.lookat[1] = ctr[1];
        cam_.lookat[2] = ctr[2];
        cam_.distance = 2.6 * radius;
        cam_.azimuth = 135;
        cam_.elevation = -25;
    }

    //==========================================================================
    // 主循环
    //==========================================================================
    void Viewer::run(int argc, const char** argv)
    {
        int start = 0;
        for (int i = 1; i < argc; ++i)
        {
            std::string a = argv[i];
            if (a == "-m" && i + 1 < argc)
            {
                std::string name = argv[++i];
                for (int k = 0; k < kModelCount; ++k)
                {
                    if (name == kModels[k].name)
                    {
                        start = k;
                        break;
                    }
                }
            }
            else if (a == "--shot")
            {
                shot_mode_ = true;
            }
            else if (a == "--shot-delay" && i + 1 < argc)
            {
                shot_delay_ = std::atoi(argv[++i]);
            }
        }

        init_window();
        init_imgui();

        load_model(start);
        if (!m_)
        {
            shutdown();
            return;
        }

        while (!glfwWindowShouldClose(window_))
        {
            if (!render_frame())
            {
                break;
            }
        }

        shutdown();
    }

    bool Viewer::render_frame()
    {
        const auto frame_start = std::chrono::steady_clock::now();

        // ---- 扰动（Ctrl+左键拖动 body）----
        // 与官方 simulate 一致：运行时清 xfrc 后施加「姿态(仅 mocap)+力」扰动；
        // 暂停时直接施加姿态扰动（mocap + 动态 body 都会被直接移动）。
        const bool perturbing = (perturb_active_ > 0 || perturb_.select > 0);
        if (perturbing)
        {
            if (!paused_)
            {
                mju_zero(d_->xfrc_applied, 6 * m_->nbody);
                mjv_applyPerturbPose(m_, d_, &perturb_, 0);  // mocap bodies only
                mjv_applyPerturbForce(m_, d_, &perturb_);
            }
            else
            {
                mjv_applyPerturbPose(m_, d_, &perturb_, 1);  // mocap + dynamic bodies
            }
        }

        // ---- 物理推进 ----
        if (!paused_)
        {
            const double simstart = d_->time;
            int substep = 0;
            while (d_->time - simstart < kFramePeriod)
            {
                // 辨识参数力矩拖动：每 4 个物理步（2 ms）更新一次力矩与外力
                if (teach_torque_mode_ && teach_scratch_ && (substep % 4 == 0))
                {
                    teach_torque_control_step();
                }
                mj_step(m_, d_);
                ++step_count_;
                ++substep;
            }
        }
        else
        {
            mj_forward(m_, d_);
        }

        // ---- 示教控制（运动学/IK 模式；力矩拖动模式已在步进前完成控制）----
        if (teach_mode_ && eef_site_ >= 0 && !teach_torque_mode_)
        {
            teach_control_step();
        }

        // ---- 3D 渲染 ----
        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window_, &viewport.width, &viewport.height);

        mjv_updateScene(m_, d_, &opt_, nullptr, &cam_, mjCAT_ALL, &scn_);

        // ---- 示教标记（红球 = 实际 TCP、绿球 = 期望 TCP、拖动时青色力箭头）----
        if (teach_mode_ && eef_site_ >= 0)
        {
            const double* tcp = d_->site_xpos + 3 * eef_site_;
            // 实际 TCP 红球
            {
                mjvGeom g;
                mjv_initGeom(&g, mjGEOM_SPHERE, nullptr,
                             const_cast<double*>(tcp), nullptr, nullptr);
                g.size[0] = g.size[1] = g.size[2] = 0.03;
                g.rgba[0] = 1.0f; g.rgba[1] = 0.25f; g.rgba[2] = 0.25f; g.rgba[3] = 0.8f;
                g.segid = -1;
                g.objid = -1;
                if (scn_.ngeom < scn_.maxgeom)
                {
                    scn_.geoms[scn_.ngeom++] = g;
                }
            }
            // 期望 TCP 绿球（偏离 > 0.01 时才显示）
            double dev = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                double e = teach_target_pos_[k] - tcp[k];
                dev += e * e;
            }
            dev = mju_sqrt(dev);
            if (dev > 0.01)
            {
                mjvGeom g;
                mjv_initGeom(&g, mjGEOM_SPHERE, nullptr,
                             teach_target_pos_, nullptr, nullptr);
                g.size[0] = g.size[1] = g.size[2] = 0.025;
                g.rgba[0] = 0.2f; g.rgba[1] = 0.8f; g.rgba[2] = 0.2f; g.rgba[3] = 0.35f;
                g.segid = -1;
                g.objid = -1;
                if (scn_.ngeom < scn_.maxgeom)
                {
                    scn_.geoms[scn_.ngeom++] = g;
                }
            }
            // 拖动时画青色力箭头
            if (teach_dragging_)
            {
                double fmag = mju_sqrt(virtual_wrench_[0] * virtual_wrench_[0] +
                                       virtual_wrench_[1] * virtual_wrench_[1] +
                                       virtual_wrench_[2] * virtual_wrench_[2]);
                double arrow_len = std::clamp((teach_torque_mode_ ? 0.008 : 0.004) * fmag,
                                              0.04, 0.25);
                double to[3];
                if (fmag > 1e-9)
                {
                    for (int k = 0; k < 3; ++k)
                        to[k] = tcp[k] + virtual_wrench_[k] / fmag * arrow_len;
                }
                else
                {
                    to[0] = tcp[0]; to[1] = tcp[1]; to[2] = tcp[2] + arrow_len;
                }
                mjvGeom g;
                mjv_initGeom(&g, 0, nullptr, nullptr, nullptr, nullptr);
                mjv_connector(&g, mjGEOM_LINE, 4.0, tcp, to);
                g.rgba[0] = 0.0f; g.rgba[1] = 1.0f; g.rgba[2] = 1.0f; g.rgba[3] = 0.9f;
                g.segid = -1;
                g.objid = -1;
                if (scn_.ngeom < scn_.maxgeom)
                {
                    scn_.geoms[scn_.ngeom++] = g;
                }
                // 箭头尖端小球
                mjvGeom tip;
                mjv_initGeom(&tip, mjGEOM_SPHERE, nullptr, to, nullptr, nullptr);
                tip.size[0] = tip.size[1] = tip.size[2] = 0.015;
                tip.rgba[0] = 0.0f; tip.rgba[1] = 1.0f; tip.rgba[2] = 1.0f; tip.rgba[3] = 0.9f;
                tip.segid = -1;
                tip.objid = -1;
                if (scn_.ngeom < scn_.maxgeom)
                {
                    scn_.geoms[scn_.ngeom++] = tip;
                }
            }
        }

        mjr_render(viewport, &scn_, &con_);

        // ---- ImGui 帧 ----
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        top_bar_height_ = 0.0f;
        draw_top_bar();
        draw_toolbar();
        draw_status_bar();
        draw_options_panel();
        draw_right_panel();
        draw_view_gizmo();
        draw_console_panel();
        draw_teach_overlay();

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        // 调试截图：在 swapBuffers 前读取后缓冲
        if (shot_mode_)
        {
            ++frame_cnt_;
            if (frame_cnt_ == shot_delay_)
            {
                save_framebuffer_bmp("d:\\12 December\\fangzhen\\build\\ui_check.bmp");
            }
        }

        glfwSwapBuffers(window_);
        glfwPollEvents();

        if (shot_mode_ && frame_cnt_ >= shot_delay_)
        {
            return false;
        }

        // ---- 帧率统计 + 限帧（≤100 FPS）----
        frame_time_ = d_->time;
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - frame_start).count();
        fps_ = 0.9 * fps_ + 0.1 * (elapsed > 1e-6 ? 1.0 / elapsed : 0.0);

        const double remain = kFramePeriod - elapsed;
        if (remain > 0.0)
        {
            std::this_thread::sleep_for(std::chrono::duration<double>(remain));
        }
        return true;
    }

    //==========================================================================
    // 顶部主菜单栏
    //==========================================================================
    void Viewer::draw_top_bar()
    {
        ImGuiStyle& style = ImGui::GetStyle();
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                            ImVec2(12.0f * style.FontScaleDpi, style.ItemSpacing.y));
        if (ImGui::BeginMainMenuBar())
        {
            if (ImGui::BeginMenu("File"))
            {
                if (ImGui::MenuItem("Save Screenshot", "Ctrl+P"))
                {
                    console_log_.push_back("[info] 截图功能待实现");
                }
                ImGui::Separator();
                ImGui::MenuItem("Print Model", "Ctrl+M", false, false);
                ImGui::MenuItem("Print Data", "Ctrl+D", false, false);
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("View"))
            {
                ImGui::MenuItem("Options", "P", &show_options_panel_);
                ImGui::MenuItem("Explorer", nullptr, &show_explorer_panel_);
                ImGui::MenuItem("Inspector", "G", &show_inspector_panel_);
                ImGui::Separator();
                ImGui::MenuItem("Toolbar", nullptr, &show_toolbar_);
                ImGui::MenuItem("Status Bar", nullptr, &show_status_bar_);
                ImGui::MenuItem("Console", nullptr, &show_console_);
                ImGui::MenuItem("View Gizmo", nullptr, &show_view_gizmo_);
                ImGui::Separator();
                if (ImGui::MenuItem("Close All"))
                {
                    show_explorer_panel_ = false;
                    show_inspector_panel_ = false;
                }
                ImGui::EndMenu();
            }

            const std::string theme_label = std::string("Theme: ") + ui::theme_name(ui_theme_);
            if (ImGui::BeginMenu(theme_label.c_str()))
            {
                const ui::Theme themes[] = { ui::Theme::Light, ui::Theme::Dark, ui::Theme::Classic };
                for (ui::Theme t : themes)
                {
                    if (ImGui::MenuItem(ui::theme_name(t), nullptr, ui_theme_ == t))
                    {
                        ui_theme_ = t;
                        ui::apply_theme(ui_theme_, ui_scale_);
                    }
                }
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("Help"))
            {
                ImGui::MenuItem("Controls", "H", &show_help_tab_);
                ImGui::Separator();
                ImGui::MenuItem("About", nullptr, false, false);
                ImGui::EndMenu();
            }

            top_bar_height_ = ImGui::GetFrameHeight();
            ImGui::EndMainMenuBar();
        }
        ImGui::PopStyleVar();
    }

    //==========================================================================
    // 工具栏
    //==========================================================================
    void Viewer::draw_toolbar()
    {
        if (!show_toolbar_)
        {
            return;
        }

        ImGuiIO& io = ImGui::GetIO();
        const float h = ImGui::GetFrameHeight() + 6.0f * ui_scale_;
        ImGui::SetNextWindowPos(ImVec2(0.0f, top_bar_height_), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(io.DisplaySize.x, h), ImGuiCond_Always);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f * ui_scale_, 3.0f * ui_scale_));
        ImGui::Begin("##ToolBar", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollbar |
                     ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoDocking);

        ImGui::SetCursorPosY((h - ImGui::GetFrameHeight()) * 0.5f);
        const float bh = ImGui::GetFrameHeight();

        if (ImGui::Button("Reset", ImVec2(0.0f, bh)))
        {
            if (m_->nkey > 0) { mj_resetDataKeyframe(m_, d_, 0); } else { mj_resetData(m_, d_); }
            mj_forward(m_, d_);
            step_count_ = 0;
            console_log_.push_back("[info] 仿真已复位");
        }
        ImGui::SetItemTooltip("Reset simulation");

        ImGui::SameLine();
        const bool is_paused = paused_;
        if (is_paused)
        {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.55f, 0.45f, 0.10f, 1.0f));
        }
        if (ImGui::Button("Pause", ImVec2(bh * 2.4f, bh)))
        {
            paused_ = true;
        }
        if (is_paused)
        {
            ImGui::PopStyleColor();
        }
        ImGui::SameLine(0.0f, 0.0f);
        if (!is_paused)
        {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.49f, 0.24f, 1.0f));
        }
        if (ImGui::Button("Run", ImVec2(bh * 2.4f, bh)))
        {
            paused_ = false;
        }
        if (!is_paused)
        {
            ImGui::PopStyleColor();
        }

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        float sp = static_cast<float>(speed_);
        ImGui::SetNextItemWidth(110.0f * ui_scale_);
        if (ImGui::SliderFloat("##speed", &sp, 0.1f, 2.0f, "%.1fx"))
        {
            speed_ = sp;
        }
        ImGui::SetItemTooltip("Speed");

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        // 模型切换
        const char* cur_name = kModels[cur_model_].name;
        ImGui::SetNextItemWidth(220.0f * ui_scale_);
        if (ImGui::BeginCombo("##model", cur_name))
        {
            for (int i = 0; i < kModelCount; ++i)
            {
                const bool sel = (i == cur_model_);
                if (ImGui::Selectable(kModels[i].name, sel))
                {
                    load_model(i);
                }
                if (sel)
                {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SetItemTooltip("Model");

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        // 示教模式开关（仅对有末端 site 的模型可用）
        if (eef_site_ < 0)
        {
            ImGui::BeginDisabled();
        }
        if (teach_mode_)
        {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.55f, 0.20f, 0.20f, 1.0f));
        }
        if (ImGui::Button("Teach", ImVec2(0.0f, bh)))
        {
            teach_toggle();
        }
        if (teach_mode_)
        {
            ImGui::PopStyleColor();
        }
        if (eef_site_ < 0)
        {
            ImGui::EndDisabled();
        }
        ImGui::SetItemTooltip("示教模式（T）：拖动末端红球 (Ctrl 无扰动)");

        ImGui::End();
        ImGui::PopStyleVar(3);

        top_bar_height_ += h;
    }

    //==========================================================================
    // 状态栏
    //==========================================================================
    void Viewer::draw_status_bar()
    {
        if (!show_status_bar_)
        {
            return;
        }

        ImGuiIO& io = ImGui::GetIO();
        const float bar_h = kStatusBarHeight * ui_scale_;
        ImGui::SetNextWindowPos(ImVec2(0.0f, io.DisplaySize.y - bar_h));
        ImGui::SetNextWindowSize(ImVec2(io.DisplaySize.x, bar_h));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * ui_scale_, 2.0f * ui_scale_));
        ImGui::Begin("##StatusBar", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoScrollbar);

        ImGui::SetCursorPosY((std::max)(0.0f, (bar_h - ImGui::GetTextLineHeight()) * 0.5f));
        ImFont* mono = ui::mono_font();
        if (mono) ImGui::PushFont(mono, 0.0f);
        ImGui::Text("Time %8.3fs   FPS %5.0f   Step %5d   %-4s   Speed %5.2fx",
                    d_ ? static_cast<double>(d_->time) : 0.0, fps_, step_count_,
                    "SIM", speed_);
        if (mono) ImGui::PopFont();

        ImGui::End();
        ImGui::PopStyleVar(3);
    }

    //==========================================================================
    // 左面板：Options / Help
    //==========================================================================
    void Viewer::draw_options_panel()
    {
        if (!show_options_panel_ && !show_help_tab_)
        {
            return;
        }

        ImGuiIO& io = ImGui::GetIO();
        const float top = top_bar_height_;
        const float status_h = show_status_bar_ ? kStatusBarHeight * ui_scale_ : 0.0f;
        const float bottom = status_h + (show_console_ ? bottom_panel_height_ * ui_scale_ : 0.0f);
        const float panel_h = (std::max)(120.0f, io.DisplaySize.y - top - bottom);
        const float min_w = 220.0f * ui_scale_;
        const float max_w = (std::max)(min_w, io.DisplaySize.x * 0.5f);
        const float width = std::clamp(options_width_ * ui_scale_, min_w, max_w);

        ImGui::SetNextWindowPos(ImVec2(0.0f, top), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(width, panel_h), ImGuiCond_FirstUseEver);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        if (!ImGui::Begin("##LeftPanel", nullptr,
                          ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove |
                          ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                          ImGuiWindowFlags_NoDocking |
                          ImGuiWindowFlags_NoBringToFrontOnFocus))
        {
            ImGui::End();
            ImGui::PopStyleVar(2);
            return;
        }

        {
            const float w = std::clamp(ImGui::GetWindowSize().x, min_w, max_w);
            options_width_ = w / ui_scale_;
            ImGui::SetWindowSize(ImVec2(w, panel_h));
        }

        if (ImGui::BeginTabBar("##left_panel_tabs",
                               ImGuiTabBarFlags_Reorderable |
                               ImGuiTabBarFlags_AutoSelectNewTabs |
                               ImGuiTabBarFlags_FittingPolicyMixed |
                               ImGuiTabBarFlags_DrawSelectedOverline))
        {
            if (show_options_panel_ && ImGui::BeginTabItem("Options", &show_options_panel_))
            {
                draw_options_content();
                ImGui::EndTabItem();
            }
            if (show_help_tab_ && ImGui::BeginTabItem("Help", &show_help_tab_))
            {
                draw_help_tab();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }

        ImGui::End();
        ImGui::PopStyleVar(2);
    }

    void Viewer::draw_options_content()
    {
        // ── Simulation ──
        if (ImGui::CollapsingHeader("Simulation", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (ImGui::Button("Reset"))
            {
                if (m_->nkey > 0) { mj_resetDataKeyframe(m_, d_, 0); } else { mj_resetData(m_, d_); }
                mj_forward(m_, d_);
                step_count_ = 0;
            }
            ImGui::SameLine();
            if (ImGui::Button("Pause"))
            {
                paused_ = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Run"))
            {
                paused_ = false;
            }

            float sp = static_cast<float>(speed_);
            ImGui::SetNextItemWidth(-1.0f);
            if (ImGui::SliderFloat("##opt_speed", &sp, 0.1f, 2.0f, "Speed %.2fx"))
            {
                speed_ = sp;
            }
        }

        // ── Physics ──
        if (ImGui::CollapsingHeader("Physics"))
        {
            if (m_)
            {
                ImGui::Text("Timestep   %.6f s", m_->opt.timestep);
                ImGui::Text("Integrator %s",
                            m_->opt.integrator == mjINT_EULER ? "Euler" :
                            m_->opt.integrator == mjINT_RK4 ? "RK4" :
                            m_->opt.integrator == mjINT_IMPLICIT ? "Implicit" :
                            m_->opt.integrator == mjINT_IMPLICITFAST ? "ImplicitFast" : "?");
                ImGui::Text("Gravity    %.3f %.3f %.3f",
                            m_->opt.gravity[0], m_->opt.gravity[1], m_->opt.gravity[2]);
                ImGui::Text("DOF %d   nq %d   nv %d   nu %d",
                            static_cast<int>(m_->nbody), static_cast<int>(m_->nq),
                            static_cast<int>(m_->nv), static_cast<int>(m_->nu));
            }
        }

        // ── Rendering ──
        if (ImGui::CollapsingHeader("Rendering", ImGuiTreeNodeFlags_DefaultOpen))
        {
            static const char* kLabelNames[] = {
                "None", "Body", "Joint", "Geom", "Site", "Camera", "Light", "Tendon",
                "Actuator", "Constraint", "Flex", "Skin", "Selection", "Sel Pnt",
                "Contact", "Force", "Island"
            };
            int label = opt_.label;
            ImGui::TextUnformatted("Label");
            ImGui::SetNextItemWidth(-1.0f);
            if (ImGui::Combo("##label", &label, kLabelNames, IM_ARRAYSIZE(kLabelNames)))
            {
                opt_.label = label;
            }

            static const char* kFrameNames[] = {
                "None", "Body", "Geom", "Site", "Camera", "Light", "Contact", "World"
            };
            int frame = opt_.frame;
            ImGui::TextUnformatted("Frame");
            ImGui::SetNextItemWidth(-1.0f);
            if (ImGui::Combo("##frame", &frame, kFrameNames, IM_ARRAYSIZE(kFrameNames)))
            {
                opt_.frame = frame;
                if (frame != mjFRAME_NONE)
                {
                    scn_.framewidth = 1;
                }
            }

            // 渲染标志属于 mjvScene.flags（mjRND_* 索引）
            bool shadow = scn_.flags[mjRND_SHADOW] != 0;
            bool wire = scn_.flags[mjRND_WIREFRAME] != 0;
            bool refl = scn_.flags[mjRND_REFLECTION] != 0;
            if (ImGui::Checkbox("Shadow", &shadow))      scn_.flags[mjRND_SHADOW] = shadow;
            if (ImGui::Checkbox("Wireframe", &wire))     scn_.flags[mjRND_WIREFRAME] = wire;
            if (ImGui::Checkbox("Reflection", &refl))    scn_.flags[mjRND_REFLECTION] = refl;
        }

        // ── Camera ──
        if (ImGui::CollapsingHeader("Camera"))
        {
            float az = static_cast<float>(cam_.azimuth);
            float el = static_cast<float>(cam_.elevation);
            float dist = static_cast<float>(cam_.distance);
            float look[3] = { static_cast<float>(cam_.lookat[0]),
                              static_cast<float>(cam_.lookat[1]),
                              static_cast<float>(cam_.lookat[2]) };
            if (ImGui::SliderFloat("Azimuth", &az, -180.0f, 180.0f)) cam_.azimuth = az;
            if (ImGui::SliderFloat("Elevation", &el, -89.0f, 89.0f)) cam_.elevation = el;
            if (ImGui::SliderFloat("Distance", &dist, 0.05f, 10.0f, "%.3f")) cam_.distance = dist;
            if (ImGui::DragFloat3("Lookat", look, 0.01f))
            {
                cam_.lookat[0] = look[0];
                cam_.lookat[1] = look[1];
                cam_.lookat[2] = look[2];
            }
            if (ImGui::Button("Auto Frame"))
            {
                frame_camera();
            }
        }

        // ── Teaching ──
        if (ImGui::CollapsingHeader("Teaching"))
        {
            if (eef_site_ < 0)
            {
                ImGui::TextDisabled("当前模型无末端 site，示教不可用");
            }
            else
            {
                bool tm = teach_mode_;
                if (ImGui::Checkbox("Enable Teach Mode", &tm))
                {
                    if (tm != teach_mode_)
                    {
                        teach_toggle();
                    }
                }
                if (!teach_mode_)
                {
                    ImGui::BeginDisabled();
                }
                if (teach_torque_mode_)
                {
                    float alpha = static_cast<float>(teach_alpha_);
                    float dval = static_cast<float>(teach_d_);
                    ImGui::SliderFloat("Friction alpha", &alpha, 0.0f, 1.0f, "%.2f");
                    ImGui::SliderFloat("Damping D", &dval, 0.0f, 30.0f, "%.1f");
                    teach_alpha_ = alpha;
                    teach_d_ = dval;
                    if (!teach_mode_)
                    {
                        ImGui::EndDisabled();
                    }
                    ImGui::TextDisabled("阶段三辨识参数力矩拖动：tau = g_hat + alpha*tau_f_hat - D*qd");
                    ImGui::TextDisabled("左键拖动红球施加虚拟弹簧力（松开即撤力），Shift=深度");
                }
                else
                {
                    float mass = static_cast<float>(teach_mass_);
                    float damp = static_cast<float>(teach_damping_);
                    float rmass = static_cast<float>(teach_rot_mass_);
                    float rdamp = static_cast<float>(teach_rot_damping_);
                    ImGui::SliderFloat("Mass", &mass, 0.5f, 10.0f, "%.2f");
                    ImGui::SliderFloat("Damping", &damp, 5.0f, 100.0f, "%.1f");
                    ImGui::SliderFloat("Rot. Mass", &rmass, 0.05f, 2.0f, "%.3f");
                    ImGui::SliderFloat("Rot. Damping", &rdamp, 1.0f, 20.0f, "%.1f");
                    teach_mass_ = mass;
                    teach_damping_ = damp;
                    teach_rot_mass_ = rmass;
                    teach_rot_damping_ = rdamp;
                    if (!teach_mode_)
                    {
                        ImGui::EndDisabled();
                    }
                    ImGui::TextDisabled("拖动红球：Shift=深度  左键=示教 (Ctrl 关闭扰动)");
                }
            }
        }
    }

    void Viewer::draw_help_tab()
    {
        ImGui::TextWrapped("fangzhen —— 精简 C++ MuJoCo 仿真查看器");
        ImGui::Separator();
        ImGui::SeparatorText("关节拖动");
        ImGui::BulletText("Ctrl + 左键拖动模型  直接拖动关节（推荐）");
        ImGui::BulletText("右侧 Inspector 面板  拖动 J0/J1/... 滑块");
        ImGui::BulletText("也可在 Controls 段拖动执行器滑条");
        ImGui::Spacing();
        ImGui::SeparatorText("视角操作");
        ImGui::BulletText("左键拖动      旋转视角");
        ImGui::BulletText("右键拖动      平移视角");
        ImGui::BulletText("滚轮 / 中键   缩放");
        ImGui::Spacing();
        ImGui::SeparatorText("示教拖动（T 开启）");
        ImGui::BulletText("T / 工具栏 Teach  开启 / 关闭示教模式");
        ImGui::BulletText("左键拖动红球      导纳滤波 + IK 拖动末端");
        ImGui::BulletText("Panda（力矩场景）  使用阶段三辨识参数：重力/摩擦补偿 + 虚拟弹簧拖动");
        ImGui::BulletText("Shift + 左键拖动  沿相机深度方向移动");
        ImGui::BulletText("红球 = 实际 TCP，绿球 = 期望 TCP");
        ImGui::Spacing();
        ImGui::SeparatorText("快捷键");
        ImGui::BulletText("1 / 2 / ...   切换模型");
        ImGui::BulletText("M             循环切换模型");
        ImGui::BulletText("SPACE         暂停 / 恢复仿真");
        ImGui::BulletText("BACKSPACE     复位仿真");
        ImGui::BulletText("G             显示 / 隐藏 Inspector 面板");
        ImGui::BulletText("P             显示 / 隐藏 Options 面板");
        ImGui::BulletText("H             显示 / 隐藏 Help 标签");
        ImGui::BulletText("T             开启 / 关闭示教模式");
        ImGui::BulletText("ESC           退出");
    }

    //==========================================================================
    // 右面板：Explorer / Inspector
    //==========================================================================
    void Viewer::draw_right_panel()
    {
        if (!show_explorer_panel_ && !show_inspector_panel_)
        {
            return;
        }

        ImGuiIO& io = ImGui::GetIO();
        const float top = top_bar_height_;
        const float status_h = show_status_bar_ ? kStatusBarHeight * ui_scale_ : 0.0f;
        const float bottom = status_h + (show_console_ ? bottom_panel_height_ * ui_scale_ : 0.0f);
        const float avail = (std::max)(200.0f, io.DisplaySize.y - top - bottom);
        const float min_w = 240.0f * ui_scale_;
        const float max_w = (std::max)(min_w, io.DisplaySize.x * 0.5f);
        const float width = std::clamp(right_panel_width_ * ui_scale_, min_w, max_w);

        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - width, top), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(width, avail), ImGuiCond_FirstUseEver);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        if (!ImGui::Begin("##RightPanel", nullptr,
                          ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove |
                          ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                          ImGuiWindowFlags_NoDocking |
                          ImGuiWindowFlags_NoBringToFrontOnFocus))
        {
            ImGui::End();
            ImGui::PopStyleVar(2);
            return;
        }

        {
            const float w = std::clamp(ImGui::GetWindowSize().x, min_w, max_w);
            right_panel_width_ = w / ui_scale_;
            ImGui::SetWindowSize(ImVec2(w, avail));
        }

        if (ImGui::BeginTabBar("##right_panel_tabs",
                               ImGuiTabBarFlags_Reorderable |
                               ImGuiTabBarFlags_AutoSelectNewTabs |
                               ImGuiTabBarFlags_FittingPolicyMixed |
                               ImGuiTabBarFlags_DrawSelectedOverline))
        {
            if (show_explorer_panel_ && ImGui::BeginTabItem("Explorer", &show_explorer_panel_))
            {
                draw_explorer_content();
                ImGui::EndTabItem();
            }
            // 启动后前若干帧持续请求选中 Inspector，让关节拖动滑块默认可见
            const ImGuiTabItemFlags insp_flags =
                (force_inspector_tab_frames_ > 0) ? ImGuiTabItemFlags_SetSelected
                                                  : ImGuiTabItemFlags_None;
            if (show_inspector_panel_ &&
                ImGui::BeginTabItem("Inspector", &show_inspector_panel_, insp_flags))
            {
                draw_inspector_content();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
        if (force_inspector_tab_frames_ > 0)
        {
            --force_inspector_tab_frames_;
        }

        ImGui::End();
        ImGui::PopStyleVar(2);
    }

    void Viewer::draw_explorer_content()
    {
        if (!m_)
        {
            ImGui::TextDisabled("No model loaded");
            return;
        }

        ImGuiStyle& style = ImGui::GetStyle();
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_Border, style.Colors[ImGuiCol_WindowBg]);

        // Body Tree
        if (ImGui::TreeNodeEx("Body Tree", ImGuiTreeNodeFlags_DefaultOpen))
        {
            for (int b = 0; b < static_cast<int>(m_->nbody); ++b)
            {
                const char* name = mj_id2name(m_, mjOBJ_BODY, b);
                ImGui::BulletText("%d %s", b, name ? name : "(unnamed)");
            }
            ImGui::TreePop();
        }

        // Joints
        if (ImGui::TreeNodeEx("Joints", ImGuiTreeNodeFlags_DefaultOpen))
        {
            for (int j = 0; j < static_cast<int>(m_->njnt); ++j)
            {
                const char* name = mj_id2name(m_, mjOBJ_JOINT, j);
                const int type = m_->jnt_type[j];
                const char* ts = type == mjJNT_HINGE ? "hinge" :
                                 type == mjJNT_SLIDE ? "slide" :
                                 type == mjJNT_BALL ? "ball" :
                                 type == mjJNT_FREE ? "free" : "?";
                ImGui::BulletText("%d %s (%s)", j, name ? name : "(unnamed)", ts);
            }
            ImGui::TreePop();
        }

        // Geoms
        if (ImGui::TreeNodeEx("Geoms", ImGuiTreeNodeFlags_DefaultOpen))
        {
            for (int g = 0; g < static_cast<int>(m_->ngeom); ++g)
            {
                const char* name = mj_id2name(m_, mjOBJ_GEOM, g);
                ImGui::BulletText("%d %s", g, name ? name : "(unnamed)");
            }
            ImGui::TreePop();
        }

        // Actuators
        if (ImGui::TreeNodeEx("Actuators", ImGuiTreeNodeFlags_DefaultOpen))
        {
            for (int a = 0; a < static_cast<int>(m_->nu); ++a)
            {
                const char* name = mj_id2name(m_, mjOBJ_ACTUATOR, a);
                ImGui::BulletText("%d %s", a, name ? name : "(unnamed)");
            }
            ImGui::TreePop();
        }

        ImGui::PopStyleColor();
        ImGui::PopStyleVar();
    }

    void Viewer::draw_inspector_content()
    {
        if (!m_)
        {
            ImGui::TextDisabled("No model loaded");
            return;
        }

        // 关节滑块（SIM 模式）
        ImGui::SeparatorText("Joints");
        for (int j = 0; j < static_cast<int>(m_->njnt); ++j)
        {
            const int type = m_->jnt_type[j];
            if (type != mjJNT_HINGE && type != mjJNT_SLIDE)
            {
                continue;
            }
            const int qadr = m_->jnt_qposadr[j];
            const char* name = mj_id2name(m_, mjOBJ_JOINT, j);

            float lo = -3.1416f, hi = 3.1416f;
            if (m_->jnt_limited[j])
            {
                lo = static_cast<float>(m_->jnt_range[2 * j]);
                hi = static_cast<float>(m_->jnt_range[2 * j + 1]);
            }
            else if (type == mjJNT_SLIDE)
            {
                lo = -1.0f; hi = 1.0f;
            }

            ImGui::PushID(j);
            const bool selected = (selected_joint_ == j);
            if (selected)
            {
                ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyle().Colors[ImGuiCol_CheckMark]);
            }
            ImGui::Text("J%d", j);
            if (selected)
            {
                ImGui::PopStyleColor();
            }
            ImGui::SameLine(46.0f * ui_scale_);
            ImGui::SetNextItemWidth(-1.0f);
            float val = static_cast<float>(d_->qpos[qadr]);
            if (ImGui::SliderFloat("##q", &val, lo, hi,
                                   type == mjJNT_SLIDE ? "%.3f m" : "%.3f rad"))
            {
                selected_joint_ = j;
                d_->qpos[qadr] = static_cast<double>(val);
                mj_forward(m_, d_);
            }
            if (ImGui::IsItemHovered() && name)
            {
                ImGui::SetTooltip("%s", name);
            }
            ImGui::PopID();
        }

        // 执行器 ctrl 滑条
        if (ImGui::CollapsingHeader("Controls", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (ImGui::Button("Clear All"))
            {
                for (int i = 0; i < static_cast<int>(m_->nu); ++i)
                {
                    d_->ctrl[i] = 0.0;
                }
            }
            for (int i = 0; i < static_cast<int>(m_->nu); ++i)
            {
                const char* name = mj_id2name(m_, mjOBJ_ACTUATOR, i);
                double lo = -1.0, hi = 1.0;
                if (m_->actuator_ctrlrange[2 * i] < m_->actuator_ctrlrange[2 * i + 1])
                {
                    lo = m_->actuator_ctrlrange[2 * i];
                    hi = m_->actuator_ctrlrange[2 * i + 1];
                }
                ImGui::PushID(1000 + i);
                // 名字显示在左侧（避免长名被右边缘截断），滑条占剩余宽度
                char label[80];
                std::snprintf(label, sizeof(label), "A%d", i);
                ImGui::TextUnformatted(label);
                if (name)
                {
                    ImGui::SameLine();
                    ImGui::TextDisabled("%s", name);
                }
                ImGui::SetNextItemWidth(-1.0f);
                float v = static_cast<float>(d_->ctrl[i]);
                if (ImGui::SliderFloat("##ctrl", &v,
                                       static_cast<float>(lo), static_cast<float>(hi),
                                       "%.3f"))
                {
                    d_->ctrl[i] = static_cast<double>(v);
                }
                ImGui::PopID();
            }
        }
    }

    //==========================================================================
    // 底部 Console
    //==========================================================================
    void Viewer::draw_console_panel()
    {
        if (!show_console_)
        {
            return;
        }

        ImGuiIO& io = ImGui::GetIO();
        const float scale = ui_scale_;
        const float split_h = kConsoleSplitterHeight * scale;
        const float status_h = show_status_bar_ ? kStatusBarHeight * scale : 0.0f;

        const float max_h = io.DisplaySize.y / scale - status_h / scale - kConsoleViewportGap;
        const float panel_logical = std::clamp(bottom_panel_height_, kConsoleMinHeight,
                                               (std::max)(kConsoleMinHeight, max_h));
        const float panel_h = panel_logical * scale;
        const float win_h = panel_h + split_h;
        const float bottom = io.DisplaySize.y - status_h;

        ImGui::SetNextWindowPos(ImVec2(0.0f, bottom - win_h), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(io.DisplaySize.x, win_h), ImGuiCond_Always);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f * scale, 4.0f * scale));
        ImGui::Begin("##BottomConsole", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus |
                     ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoScrollbar |
                     ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoDocking);

        const ImVec2 wp = ImGui::GetWindowPos();
        const float win_w = ImGui::GetWindowSize().x;

        // 顶边：上下拖拽调整高度
        ImGui::SetCursorScreenPos(wp);
        ImGui::InvisibleButton("##console_splitter", ImVec2(win_w, split_h));
        if (ImGui::IsItemHovered() || ImGui::IsItemActive())
        {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
        }
        if (ImGui::IsItemActive() && io.MouseDelta.y != 0.0f)
        {
            const float max_logical = io.DisplaySize.y / scale -
                                      (show_status_bar_ ? kStatusBarHeight : 0.0f) -
                                      kConsoleViewportGap;
            bottom_panel_height_ = std::clamp(bottom_panel_height_ - io.MouseDelta.y / scale,
                                              kConsoleMinHeight,
                                              (std::max)(kConsoleMinHeight, max_logical));
        }
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(wp.x, wp.y + split_h * 0.5f), ImVec2(wp.x + win_w, wp.y + split_h * 0.5f),
            ImGui::GetColorU32(ImGuiCol_Separator), 1.0f);

        ImGui::SetCursorScreenPos(ImVec2(wp.x + 8.0f * scale, wp.y + split_h));
        if (ImGui::BeginTabBar("##bottom_tabs"))
        {
            if (ImGui::BeginTabItem("Console", &show_console_))
            {
                draw_console_tab();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }

        ImGui::End();
        ImGui::PopStyleVar(3);
    }

    void Viewer::draw_console_tab()
    {
        if (ImGui::Button("Clear"))
        {
            console_log_.clear();
        }
        ImGui::SameLine();
        static bool auto_scroll = true;
        ImGui::Checkbox("Auto-scroll", &auto_scroll);
        ImGui::SameLine();
        ImGui::TextDisabled("Enter: run   Up/Down: history");

        const float input_h = ImGui::GetFrameHeightWithSpacing();
        if (ImGui::BeginChild("##console_log", ImVec2(0.0f, -input_h), ImGuiChildFlags_Borders))
        {
            for (const auto& line : console_log_)
            {
                ImVec4 color(0.88f, 0.88f, 0.88f, 1.0f);
                if (line.find("[error]") != std::string::npos)
                    color = ImVec4(1.0f, 0.42f, 0.42f, 1.0f);
                else if (line.find("[warn]") != std::string::npos)
                    color = ImVec4(1.0f, 0.85f, 0.30f, 1.0f);
                else if (line.find("[info]") != std::string::npos)
                    color = ImVec4(0.70f, 0.76f, 0.82f, 1.0f);
                ImGui::TextColored(color, "%s", line.c_str());
            }
            if (auto_scroll && ImGui::GetScrollMaxY() > 0.0f)
            {
                ImGui::SetScrollY(ImGui::GetScrollMaxY());
            }
            if (ImGui::IsWindowHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
            {
                console_focus_ = true;
            }
        }
        ImGui::EndChild();

        ImGui::SetNextItemWidth(-1.0f);
        if (console_focus_)
        {
            ImGui::SetKeyboardFocusHere();
            console_focus_ = false;
        }
        const bool submitted =
            ImGui::InputTextWithHint("##console_input", "Enter command (help 查看命令)",
                                     console_input_, sizeof(console_input_),
                                     ImGuiInputTextFlags_EnterReturnsTrue);

        if (submitted)
        {
            std::string line(console_input_);
            const size_t begin = line.find_first_not_of(" \t");
            const size_t end = line.find_last_not_of(" \t");
            if (begin != std::string::npos)
            {
                line = line.substr(begin, end - begin + 1);
                console_log_.push_back("> " + line);
                console_history_.push_back(line);
                if (console_history_.size() > 100)
                {
                    console_history_.erase(console_history_.begin());
                }
                console_history_pos_ = -1;

                // 简易命令处理
                if (line == "help")
                {
                    console_log_.push_back("[info] 可用命令: help, reset, pause, run, clear, teach");
                }
                else if (line == "reset")
                {
                    if (m_->nkey > 0) { mj_resetDataKeyframe(m_, d_, 0); } else { mj_resetData(m_, d_); }
                    mj_forward(m_, d_);
                    console_log_.push_back("[info] 仿真已复位");
                }
                else if (line == "pause")
                {
                    paused_ = true;
                    console_log_.push_back("[info] 已暂停");
                }
                else if (line == "run")
                {
                    paused_ = false;
                    console_log_.push_back("[info] 运行中");
                }
                else if (line == "teach")
                {
                    if (eef_site_ < 0)
                    {
                        console_log_.push_back("[warn] 当前模型无末端 site，无法开启示教");
                    }
                    else
                    {
                        teach_toggle();
                        console_log_.push_back(teach_mode_ ? "[info] 示教模式已开启" : "[info] 示教模式已关闭");
                    }
                }
                else if (line == "clear")
                {
                    console_log_.clear();
                }
                else
                {
                    console_log_.push_back("[warn] 未知命令: " + line);
                }
            }
            console_input_[0] = '\0';
            console_focus_ = true;
        }
    }

    //==========================================================================
    // 视图罗盘
    //==========================================================================
    void Viewer::draw_view_gizmo()
    {
        if (!show_view_gizmo_ || !m_)
        {
            return;
        }

        ImGuiIO& io = ImGui::GetIO();
        const float size = 96.0f * ui_scale_;
        const float margin = 14.0f * ui_scale_;

        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - right_panel_width_ * ui_scale_ - size - margin,
                                       top_bar_height_ + margin),
                                ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(size, size), ImGuiCond_Always);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 6.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f, 4.0f));
        ImGui::Begin("##ViewGizmo", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                     ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNav);

        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float c = size * 0.5f;
        ImDrawList* dl = ImGui::GetWindowDrawList();

        // 简化的三轴指示：根据相机方位角旋转
        const float az = static_cast<float>(cam_.azimuth) * 3.14159265f / 180.0f;
        const float len = size * 0.30f;
        const ImVec2 center(p.x + c, p.y + c);

        struct Axis { const char* name; float angle; ImU32 col; };
        const Axis axes[3] = {
            { "X", az,               IM_COL32(245, 63, 82, 255) },
            { "Y", az + 2.0943951f,  IM_COL32(139, 220, 0, 255) },
            { "Z", az + 4.1887902f,  IM_COL32(60, 150, 245, 255) },
        };
        for (const auto& a : axes)
        {
            const ImVec2 e(center.x + std::cos(a.angle) * len,
                           center.y + std::sin(a.angle) * len);
            dl->AddLine(center, e, a.col, 2.5f);
            dl->AddCircleFilled(e, 8.0f, a.col);
            dl->AddText(ImVec2(e.x - 4.0f, e.y - 7.0f), IM_COL32(255, 255, 255, 255), a.name);
        }

        ImGui::End();
        ImGui::PopStyleVar(3);
    }

    //==========================================================================
    // GLFW 回调
    //==========================================================================
    void Viewer::key_callback(GLFWwindow* w, int key, int sc, int act, int mods)
    {
        (void)sc; (void)mods;
        if (act != GLFW_PRESS && act != GLFW_REPEAT)
        {
            return;
        }
        Viewer* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
        if (!self || ImGui::GetIO().WantCaptureKeyboard)
        {
            return;
        }

        if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9)
        {
            const int idx = key - GLFW_KEY_1;
            if (idx < kModelCount)
            {
                self->load_model(idx);
            }
            return;
        }

        switch (key)
        {
            case GLFW_KEY_ESCAPE:
                glfwSetWindowShouldClose(w, true);
                break;
            case GLFW_KEY_M:
                self->load_model((self->cur_model_ + 1) % kModelCount);
                break;
            case GLFW_KEY_SPACE:
                self->paused_ = !self->paused_;
                break;
            case GLFW_KEY_BACKSPACE:
                if (self->m_->nkey > 0) { mj_resetDataKeyframe(self->m_, self->d_, 0); } else { mj_resetData(self->m_, self->d_); }
                mj_forward(self->m_, self->d_);
                self->step_count_ = 0;
                break;
            case GLFW_KEY_P:
                self->show_options_panel_ = !self->show_options_panel_;
                break;
            case GLFW_KEY_H:
                self->show_help_tab_ = !self->show_help_tab_;
                break;
            case GLFW_KEY_G:
                self->show_inspector_panel_ = !self->show_inspector_panel_;
                break;
            case GLFW_KEY_T:
                self->teach_toggle();
                break;
            default:
                break;
        }
    }

    void Viewer::cursor_callback(GLFWwindow* w, double x, double y)
    {
        Viewer* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
        if (!self)
        {
            return;
        }
        if (ImGui::GetIO().WantCaptureMouse)
        {
            self->lastx_ = x;
            self->lasty_ = y;
            return;
        }
        if (!self->button_left_ && !self->button_middle_ && !self->button_right_)
        {
            self->lastx_ = x;
            self->lasty_ = y;
            return;
        }

        const double dx = x - self->lastx_;
        const double dy = y - self->lasty_;
        self->lastx_ = x;
        self->lasty_ = y;

        // ── 示教拖动：屏幕位移 → 虚拟力 ──
        if (self->teach_mode_ && self->teach_dragging_ && self->eef_site_ >= 0)
        {
            self->teach_apply_virtual_force(dx, dy);
            return; // 不处理相机
        }

        int width, height;
        glfwGetWindowSize(w, &width, &height);
        if (height <= 0) return;

        const bool mod_shift = (glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                                glfwGetKey(w, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);

        // 扰动激活中：拖动改变 body 位姿（而非相机）
        if (self->perturb_.active)
        {
            mjtMouse paction;
            if (self->button_right_)
                paction = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
            else if (self->button_left_)
                paction = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
            else
                paction = mjMOUSE_ZOOM;
            mjv_movePerturb(self->m_, self->d_, paction, dx / height, -dy / height,
                            &self->scn_, &self->perturb_);
            return;
        }

        mjtMouse action;
        if (self->button_right_)
            action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
        else if (self->button_left_)
            action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
        else
            action = mjMOUSE_ZOOM;

        mjv_moveCamera(self->m_, action, dx / height, dy / height, &self->cam_);
    }

    void Viewer::button_callback(GLFWwindow* w, int button, int act, int mods)
    {
        (void)mods;
        Viewer* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
        if (!self) return;

        if (ImGui::GetIO().WantCaptureMouse)
        {
            self->button_left_ = false;
            self->button_middle_ = false;
            self->button_right_ = false;
            self->perturb_.active = 0;
            return;
        }

        self->button_left_ = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
        self->button_middle_ = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
        self->button_right_ = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        glfwGetCursorPos(w, &self->lastx_, &self->lasty_);

        const bool mod_ctrl = (glfwGetKey(w, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS ||
                               glfwGetKey(w, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS);

        // ── 示教拖动：左键点中红球开始 / 释放结束（与 Ctrl 扰动互斥）──
        if (self->teach_mode_ && self->eef_site_ >= 0 && button == GLFW_MOUSE_BUTTON_LEFT)
        {
            if (act == GLFW_PRESS && !mod_ctrl)
            {
                float sx = 0.0f, sy = 0.0f;
                if (self->teach_project_tcp(sx, sy))
                {
                    const float dxf = static_cast<float>(self->lastx_) - sx;
                    const float dyf = static_cast<float>(self->lasty_) - sy;
                    const float dist = mju_sqrt(dxf * dxf + dyf * dyf);
                    if (dist < self->overlay_radius_ + 8.0f)
                    {
                        self->teach_dragging_ = true;
                        if (self->teach_torque_mode_)
                        {
                            const double* tcp = self->d_->site_xpos + 3 * self->eef_site_;
                            for (int k = 0; k < 3; ++k)
                            {
                                self->teach_anchor_[k] = tcp[k];
                                self->teach_target_pos_[k] = tcp[k];
                            }
                        }
                        return;
                    }
                }
            }
            else if (act == GLFW_RELEASE && self->teach_dragging_)
            {
                self->teach_dragging_ = false;
                for (int i = 0; i < 6; ++i)
                {
                    self->virtual_wrench_[i] = 0.0;
                }
                self->teach_force_[0] = self->teach_force_[1] = self->teach_force_[2] = 0.0;
                return;
            }
        }

        // Ctrl + 左键按下：选中鼠标下的 body，开始拖动关节
        if (button == GLFW_MOUSE_BUTTON_LEFT && act == GLFW_PRESS && mod_ctrl)
        {
            double mx = self->lastx_, my = self->lasty_;
            int ww = 1, wh = 1, fw = 1, fh = 1;
            glfwGetWindowSize(w, &ww, &wh);
            glfwGetFramebufferSize(w, &fw, &fh);
            const double ratio = (ww > 0) ? static_cast<double>(fw) / ww : 1.0;

            // framebuffer 坐标（y 轴向上）
            const double fb_x = mx * ratio;
            const double fb_y = static_cast<double>(fh) - my * ratio;

            mjv_initPerturb(self->m_, self->d_, &self->scn_, &self->perturb_);

            // mjv_select 返回鼠标下的 bodyid（-1 = 未选中）
            const double aspect = (fh > 0) ? static_cast<double>(fw) / fh : 1.0;
            const double relx = (fw > 0) ? fb_x / fw : 0.0;
            const double rely = (fh > 0) ? fb_y / fh : 0.0;
            mjtNum selpnt[3] = {0, 0, 0};
            int geomid[1] = {-1}, flexid[1] = {-1}, skinid[1] = {-1};
            const int selbody = mjv_select(self->m_, self->d_, &self->opt_,
                                           aspect, relx, rely,
                                           &self->scn_, selpnt,
                                           geomid, flexid, skinid);
            if (selbody > 0)
            {
                self->perturb_.select = selbody;
                self->perturb_.active = 1;
                self->perturb_.refpos[0] = selpnt[0];
                self->perturb_.refpos[1] = selpnt[1];
                self->perturb_.refpos[2] = selpnt[2];
                self->perturb_active_ = 1;
            }
            else
            {
                self->perturb_.select = 0;
                self->perturb_.active = 0;
                self->perturb_active_ = 0;
            }
        }

        // 松开左键：结束扰动
        if (button == GLFW_MOUSE_BUTTON_LEFT && act == GLFW_RELEASE)
        {
            self->perturb_.active = 0;
            self->perturb_active_ = 0;
        }
    }

    void Viewer::scroll_callback(GLFWwindow* w, double dx, double dy)
    {
        (void)dx;
        Viewer* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
        if (!self || ImGui::GetIO().WantCaptureMouse) return;
        mjv_moveCamera(self->m_, mjMOUSE_ZOOM, 0, -0.05 * dy, &self->cam_);
    }

    void Viewer::resize_callback(GLFWwindow* w, int width, int height)
    {
        (void)w; (void)width; (void)height;
    }

    //==========================================================================
    // 示教模式（拖动末端红球 → 导纳滤波 → IK → 关节位置跟踪）
    //==========================================================================
    void Viewer::teach_toggle()
    {
        if (eef_site_ < 0 || !d_)
        {
            teach_mode_ = false;
            return;
        }
        mj_forward(m_, d_);
        teach_mode_ = !teach_mode_;
        teach_dragging_ = false;
        for (int i = 0; i < 6; ++i)
        {
            adm_vel_[i] = 0.0;
            virtual_wrench_[i] = 0.0;
        }
        teach_force_[0] = teach_force_[1] = teach_force_[2] = 0.0;
        mju_zero(d_->qfrc_applied, m_->nv);
        if (teach_mode_)
        {
            // 期望位姿 = 当前 TCP 位姿（位置 + 姿态）
            const double* tcp = d_->site_xpos + 3 * eef_site_;
            teach_target_pos_[0] = tcp[0];
            teach_target_pos_[1] = tcp[1];
            teach_target_pos_[2] = tcp[2];
            teach_anchor_[0] = tcp[0];
            teach_anchor_[1] = tcp[1];
            teach_anchor_[2] = tcp[2];
            // site_xmat 为 9 元素旋转矩阵（行主序），转四元数
            mju_mat2Quat(teach_target_quat_, d_->site_xmat + 9 * eef_site_);
            if (teach_torque_mode_)
            {
                if (paused_) paused_ = false;  // 力矩拖动需要物理步进
                console_log_.push_back(
                    "[info] 示教模式已开启（阶段三辨识参数力矩拖动）：拖动红球，"
                    "alpha/D 可在 Teaching 面板调整");
            }
            else
            {
                console_log_.push_back("[info] 示教模式已开启：拖动红球（Shift=深度）");
            }
        }
        else
        {
            console_log_.push_back("[info] 示教模式已关闭");
        }
    }

    // 屏幕位移 → 虚拟力（wrench[0..2]），参考 mujoco_view_input.cpp
    void Viewer::teach_apply_virtual_force(double dx, double dy)
    {
        if (eef_site_ < 0 || !d_ || !window_) return;

        const double* tcp = d_->site_xpos + 3 * eef_site_;

        mjtNum headpos[3], forward[3], up[3];
        mjv_cameraInModel(headpos, forward, up, &scn_);

        // right = forward × up
        double right[3] = {
            forward[1] * up[2] - forward[2] * up[1],
            forward[2] * up[0] - forward[0] * up[2],
            forward[0] * up[1] - forward[1] * up[0]
        };
        const double r_len = std::sqrt(right[0] * right[0] + right[1] * right[1] +
                                       right[2] * right[2]);
        if (r_len < 1e-10) return;
        right[0] /= r_len; right[1] /= r_len; right[2] /= r_len;

        // TCP 沿 forward 的深度
        const double depth = (tcp[0] - headpos[0]) * forward[0] +
                             (tcp[1] - headpos[1]) * forward[1] +
                             (tcp[2] - headpos[2]) * forward[2];
        if (depth < 0.001) return;

        int fb_w = 0, fb_h = 0;
        glfwGetFramebufferSize(window_, &fb_w, &fb_h);
        if (fb_h <= 0 || cam_.distance <= 1e-9) return;

        const double fheight_at_focus = mjv_frustumHeight(&scn_);
        const double fheight_at_tcp = fheight_at_focus * depth / cam_.distance;
        const double scale = fheight_at_tcp / fb_h;

        // 屏幕位移 → 世界位移（屏幕 Y 向下，所以 -dy）
        double disp[3];
        disp[0] = (dx * right[0] + (-dy) * up[0]) * scale;
        disp[1] = (dx * right[1] + (-dy) * up[1]) * scale;
        disp[2] = (dx * right[2] + (-dy) * up[2]) * scale;

        // Shift + 拖拽 → 沿 forward（深度）
        const bool mod_shift = (glfwGetKey(window_, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                                glfwGetKey(window_, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
        if (mod_shift)
        {
            disp[0] += (-dy) * forward[0] * scale;
            disp[1] += (-dy) * forward[1] * scale;
            disp[2] += (-dy) * forward[2] * scale;
        }

        // 位移限幅
        const double disp_mag = std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] +
                                          disp[2] * disp[2]);
        if (disp_mag > 0.04)
        {
            const double s = 0.04 / disp_mag;
            disp[0] *= s; disp[1] *= s; disp[2] *= s;
        }

        // 辨识参数力矩拖动：目标点直接跟随鼠标位移，力由虚拟弹簧-阻尼在控制步中产生
        if (teach_torque_mode_)
        {
            double tgt[3] = { teach_target_pos_[0] + disp[0],
                              teach_target_pos_[1] + disp[1],
                              teach_target_pos_[2] + disp[2] };
            double off[3] = { tgt[0] - teach_anchor_[0],
                              tgt[1] - teach_anchor_[1],
                              tgt[2] - teach_anchor_[2] };
            const double off_n = std::sqrt(off[0] * off[0] + off[1] * off[1] + off[2] * off[2]);
            constexpr double kMaxRadius = 0.35;  // 目标点相对抓取点最大偏移 m
            if (off_n > kMaxRadius)
            {
                const double s = kMaxRadius / off_n;
                for (int k = 0; k < 3; ++k) tgt[k] = teach_anchor_[k] + off[k] * s;
            }
            if (tgt[2] < 0.10) tgt[2] = 0.10;  // 避免目标点压入地面
            for (int k = 0; k < 3; ++k) teach_target_pos_[k] = tgt[k];
            teach_dragging_ = true;
            return;
        }

        constexpr double kK = 400.0;
        virtual_wrench_[0] = disp[0] * kK;
        virtual_wrench_[1] = disp[1] * kK;
        virtual_wrench_[2] = disp[2] * kK;
        // 力矩部分保持为 0
        virtual_wrench_[3] = 0.0;
        virtual_wrench_[4] = 0.0;
        virtual_wrench_[5] = 0.0;
        teach_dragging_ = true;
    }

    // 每帧控制：导纳滤波 + 期望位姿积分 + IK 关节跟踪
    void Viewer::teach_control_step()
    {
        if (eef_site_ < 0 || !m_ || !d_) return;

        const double dt = kFramePeriod;

        // 1. 非拖动时力衰减
        if (!teach_dragging_)
        {
            for (int i = 0; i < 6; ++i)
            {
                virtual_wrench_[i] *= 0.92;
                if (std::abs(virtual_wrench_[i]) < 0.01) virtual_wrench_[i] = 0.0;
            }
        }

        // 2. 导纳滤波：M*ddx + B*dx = F
        double ddx[6];
        for (int i = 0; i < 3; ++i)
            ddx[i] = (virtual_wrench_[i] - teach_damping_ * adm_vel_[i]) / teach_mass_;
        for (int i = 3; i < 6; ++i)
            ddx[i] = (virtual_wrench_[i] - teach_rot_damping_ * adm_vel_[i]) / teach_rot_mass_;

        for (int i = 0; i < 6; ++i) adm_vel_[i] += ddx[i] * dt;

        // 速度限幅
        constexpr double kMaxLinVel = 1.0;
        constexpr double kMaxAngVel = 2.0;
        for (int i = 0; i < 3; ++i)
            adm_vel_[i] = std::clamp(adm_vel_[i], -kMaxLinVel, kMaxLinVel);
        for (int i = 3; i < 6; ++i)
            adm_vel_[i] = std::clamp(adm_vel_[i], -kMaxAngVel, kMaxAngVel);

        // 3. 更新期望 TCP 位姿
        teach_target_pos_[0] += adm_vel_[0] * dt;
        teach_target_pos_[1] += adm_vel_[1] * dt;
        teach_target_pos_[2] += adm_vel_[2] * dt;

        // 旋转：角速度 → 轴角增量 → 四元数积分
        const double rx = adm_vel_[3], ry = adm_vel_[4], rz = adm_vel_[5];
        const double rot_angle = std::sqrt(rx * rx + ry * ry + rz * rz) * dt;
        if (rot_angle > 1e-12)
        {
            const double w_norm = std::sqrt(rx * rx + ry * ry + rz * rz);
            const double axis[3] = { rx / w_norm, ry / w_norm, rz / w_norm };
            double dq[4];
            mju_axisAngle2Quat(dq, axis, rot_angle);
            // q = q ⊗ dq（手写四元数乘法，避免依赖乘法约定）
            const double q[4] = { teach_target_quat_[0], teach_target_quat_[1],
                                  teach_target_quat_[2], teach_target_quat_[3] };
            double res[4];
            res[0] = q[0] * dq[0] - q[1] * dq[1] - q[2] * dq[2] - q[3] * dq[3];
            res[1] = q[0] * dq[1] + q[1] * dq[0] + q[2] * dq[3] - q[3] * dq[2];
            res[2] = q[0] * dq[2] - q[1] * dq[3] + q[2] * dq[0] + q[3] * dq[1];
            res[3] = q[0] * dq[3] + q[1] * dq[2] - q[2] * dq[1] + q[3] * dq[0];
            mju_normalize4(res);
            teach_target_quat_[0] = res[0];
            teach_target_quat_[1] = res[1];
            teach_target_quat_[2] = res[2];
            teach_target_quat_[3] = res[3];
        }

        // 4. IK：阻尼最小二乘 Δq = J^T (J J^T + λ²I)^{-1} (x_target - x_cur)
        //    仅用平移雅可比（3×nv），支持任意自由度（UR5e 6 轴 / Panda 7 轴 + 夹爪）
        const int nv = m_->nv;
        if (nv <= 0) return;
        const double* tcp = d_->site_xpos + 3 * eef_site_;

        std::vector<double> jacp(3 * static_cast<size_t>(nv), 0.0);
        mj_jacSite(m_, d_, jacp.data(), nullptr, eef_site_);

        // 仅驱动转动关节（跳过夹爪等移动关节）
        std::vector<int> active(static_cast<size_t>(nv), 1);
        for (int k = 0; k < nv; ++k)
        {
            const int jid = m_->dof_jntid[k];
            if (jid >= 0 && m_->jnt_type[jid] == mjJNT_SLIDE)
            {
                active[static_cast<size_t>(k)] = 0;
            }
        }

        // 位置误差
        const double err[3] = { teach_target_pos_[0] - tcp[0],
                                teach_target_pos_[1] - tcp[1],
                                teach_target_pos_[2] - tcp[2] };

        // 构造 3×3 矩阵 M = J J^T + λ² I
        double M[9];
        constexpr double lambda2 = 1e-3;
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                double s = 0.0;
                for (int k = 0; k < nv; ++k)
                {
                    if (!active[static_cast<size_t>(k)]) continue;
                    s += jacp[static_cast<size_t>(r * nv + k)] *
                         jacp[static_cast<size_t>(c * nv + k)];
                }
                M[r * 3 + c] = s + (r == c ? lambda2 : 0.0);
            }
        }

        // 3×3 矩阵求逆（伴随法）
        const double a = M[0], b = M[1], c = M[2];
        const double d = M[3], e = M[4], f = M[5];
        const double g = M[6], h = M[7], i = M[8];
        const double A = e * i - f * h;
        const double B = c * h - b * i;
        const double C = b * f - c * e;
        const double det = a * A + d * B + g * C;
        if (std::abs(det) < 1e-12)
        {
            // IK 奇异：减速
            for (int k = 0; k < 6; ++k) adm_vel_[k] *= 0.8;
            return;
        }
        double Minv[9];
        const double invdet = 1.0 / det;
        Minv[0] = A * invdet;
        Minv[1] = B * invdet;
        Minv[2] = C * invdet;
        Minv[3] = (f * g - d * i) * invdet;
        Minv[4] = (a * i - c * g) * invdet;
        Minv[5] = (c * d - a * f) * invdet;
        Minv[6] = (d * h - e * g) * invdet;
        Minv[7] = (b * g - a * h) * invdet;
        Minv[8] = (a * e - b * d) * invdet;

        // dq = J^T Minv err
        std::vector<double> dq_joint(static_cast<size_t>(nv), 0.0);
        for (int k = 0; k < nv; ++k)
        {
            if (!active[static_cast<size_t>(k)]) continue;
            double s = 0.0;
            for (int r = 0; r < 3; ++r)
            {
                double tmp = 0.0;
                for (int c = 0; c < 3; ++c) tmp += Minv[r * 3 + c] * err[c];
                s += jacp[static_cast<size_t>(r * nv + k)] * tmp;
            }
            dq_joint[static_cast<size_t>(k)] = s;
        }

        // 叠加到 qpos 后前向更新
        for (int k = 0; k < nv; ++k)
        {
            if (!active[static_cast<size_t>(k)]) continue;
            const int jid = m_->dof_jntid[k];
            const int qadr = m_->jnt_qposadr[jid];
            d_->qpos[qadr] += dq_joint[static_cast<size_t>(k)];
            d_->qvel[k] = 0.0;
        }
        // 位置伺服模型（如 Panda）：同步执行器目标到新关节角，避免伺服把机械臂拉回旧目标
        for (int act = 0; act < m_->nu; ++act)
        {
            if (m_->actuator_trntype[act] != mjTRN_JOINT) continue;
            if (m_->actuator_biastype[act] != mjBIAS_AFFINE) continue;  // 仅位置型伺服
            const int jid = m_->actuator_trnid[2 * act];
            if (jid < 0) continue;
            const int dof = m_->jnt_dofadr[jid];
            if (dof < 0 || dof >= nv || !active[static_cast<size_t>(dof)]) continue;
            double val = d_->qpos[m_->jnt_qposadr[jid]];
            if (m_->actuator_ctrllimited[act])
            {
                val = std::clamp(val, m_->actuator_ctrlrange[2 * act],
                                 m_->actuator_ctrlrange[2 * act + 1]);
            }
            d_->ctrl[act] = val;
        }
        mj_forward(m_, d_);
    }

    // 阶段三辨识参数力矩拖动：虚拟弹簧力施加在销尖 + 重力/摩擦补偿力矩
    //   tau_cmd = g_hat(q) + alpha * tau_f_hat(qd) - D * qd
    // 非示教状态仍做重力补偿（alpha=0, D=0），避免力矩模型在运行时自由下落
    void Viewer::teach_torque_control_step()
    {
        if (!m_ || !d_ || !teach_scratch_ || eef_site_ < 0 || pin_body_id_ < 0) return;

        mj_forward(m_, d_);  // 刷新运动学（外力作用点与 site 雅可比）

        const double* tip = d_->site_xpos + 3 * eef_site_;
        const int nv = m_->nv;
        std::vector<double> jacp(3 * static_cast<size_t>(nv), 0.0);
        mj_jacSite(m_, d_, jacp.data(), nullptr, eef_site_);
        double vel[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < nv; ++i)
        {
            for (int r = 0; r < 3; ++r)
            {
                vel[r] += jacp[static_cast<size_t>(r * nv + i)] * d_->qvel[i];
            }
        }

        // 鼠标拖动力：虚拟弹簧-阻尼（拖动时生效，松开即撤力）
        double F[3] = {0.0, 0.0, 0.0};
        if (teach_mode_ && teach_dragging_)
        {
            constexpr double kSpringK = 250.0;  // N/m
            constexpr double kSpringB = 12.0;   // N·s/m
            constexpr double kForceMax = 40.0;  // N
            for (int k = 0; k < 3; ++k)
            {
                F[k] = kSpringK * (teach_target_pos_[k] - tip[k]) - kSpringB * vel[k];
            }
            const double fn = std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]);
            if (fn > kForceMax)
            {
                for (int k = 0; k < 3; ++k) F[k] *= kForceMax / fn;
            }
            // 安全保护：接触 / 销尖过低 / 接近关节限位时撤销拖动力
            bool safe = (d_->ncon == 0) && (tip[2] > 0.06);
            for (int k = 0; k < panda::kNumArmJoints && safe; ++k)
            {
                const int jid = teach_info_.joint_ids[static_cast<size_t>(k)];
                const double qk = d_->qpos[m_->jnt_qposadr[jid]];
                if (qk < m_->jnt_range[2 * jid] + 0.04 ||
                    qk > m_->jnt_range[2 * jid + 1] - 0.04)
                {
                    safe = false;
                }
            }
            if (!safe)
            {
                F[0] = F[1] = F[2] = 0.0;
                teach_dragging_ = false;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            teach_force_[k] = F[k];
            virtual_wrench_[k] = F[k];
        }
        virtual_wrench_[3] = virtual_wrench_[4] = virtual_wrench_[5] = 0.0;

        // 清零外力并施加到 pin 刚体销尖点
        mju_zero(d_->qfrc_applied, m_->nv);
        const double fn = std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]);
        if (fn > 1e-9)
        {
            const double tq0[3] = {0.0, 0.0, 0.0};
            mj_applyFT(m_, d_, F, tq0, tip, pin_body_id_, d_->qfrc_applied);
        }

        // 辨识参数：重力前馈 g_hat(q) + 摩擦补偿 tau_f_hat(qd)
        panda::ArmVector q = panda::ArmVector::Zero();
        panda::ArmVector qd = panda::ArmVector::Zero();
        for (int k = 0; k < panda::kNumArmJoints; ++k)
        {
            const size_t i = static_cast<size_t>(k);
            q[i] = d_->qpos[teach_info_.qpos_adr[i]];
            qd[i] = d_->qvel[teach_info_.dof_adr[i]];
            teach_scratch_->qpos[teach_info_.qpos_adr[i]] = q[i];
            teach_scratch_->qvel[teach_info_.dof_adr[i]] = 0.0;
        }
        mj_forward(m_, teach_scratch_);
        const Eigen::Matrix<double, panda::kNumArmJoints, panda::kGravityParamDim> Yg =
            panda::gravity_regressor(m_, teach_scratch_, teach_info_);
        const panda::ArmVector tau_g = Yg * teach_pi_g_;
        const panda::ArmVector tau_f = panda::friction_compensation(teach_fp_, qd);
        const double alpha = teach_mode_ ? teach_alpha_ : 0.0;
        const double damp = teach_mode_ ? teach_d_ : 0.0;
        for (int k = 0; k < panda::kNumArmJoints; ++k)
        {
            const int aid = teach_act_ids_[static_cast<size_t>(k)];
            double tau = tau_g[k] + alpha * tau_f[k] - damp * qd[k];
            const double lim = m_->actuator_forcerange[2 * aid + 1];
            tau = std::clamp(tau, -0.98 * lim, 0.98 * lim);
            d_->ctrl[aid] = tau;
        }
    }

    // 投影 TCP 到窗口坐标（供 2D 叠加圈命中 + 绘制）
    bool Viewer::teach_project_tcp(float& sx, float& sy) const
    {
        if (eef_site_ < 0 || !d_) return false;
        const double* tcp = d_->site_xpos + 3 * eef_site_;
        return project_world_to_screen(window_, &scn_, tcp, sx, sy);
    }

    // 2D 叠加圈 + 期望位姿 + 力箭头
    void Viewer::draw_teach_overlay()
    {
        if (!teach_mode_ || eef_site_ < 0 || !d_) return;

        float sx = 0.0f, sy = 0.0f;
        if (!teach_project_tcp(sx, sy)) return;
        overlay_x_ = sx;
        overlay_y_ = sy;

        ImDrawList* dl = ImGui::GetForegroundDrawList();
        const ImU32 red = IM_COL32(255, 50, 50, 230);
        const ImU32 white = IM_COL32(255, 255, 255, 130);
        const ImU32 green = IM_COL32(50, 200, 50, 180);

        // 实际 TCP：白色描边 + 红色填充
        dl->AddCircle(ImVec2(overlay_x_, overlay_y_), overlay_radius_ + 2.0f, white, 0, 2.5f);
        dl->AddCircleFilled(ImVec2(overlay_x_, overlay_y_), overlay_radius_, red);

        // 期望 TCP（偏离 > 0.01 才显示）
        double dev = 0.0;
        const double* tcp = d_->site_xpos + 3 * eef_site_;
        for (int k = 0; k < 3; ++k)
        {
            const double e = teach_target_pos_[k] - tcp[k];
            dev += e * e;
        }
        dev = std::sqrt(dev);
        if (dev > 0.01)
        {
            float gx = 0.0f, gy = 0.0f;
            if (project_world_to_screen(window_, &scn_, teach_target_pos_, gx, gy))
            {
                dl->AddCircleFilled(ImVec2(gx, gy), overlay_radius_ * 0.7f, green, 0);
                dl->AddCircle(ImVec2(gx, gy), overlay_radius_ * 0.7f + 1.0f,
                              IM_COL32(255, 255, 255, 80), 0, 1.5f);
            }
        }

        // 虚拟力箭头 + 力大小
        if (teach_dragging_)
        {
            const double fmag = std::sqrt(virtual_wrench_[0] * virtual_wrench_[0] +
                                          virtual_wrench_[1] * virtual_wrench_[1] +
                                          virtual_wrench_[2] * virtual_wrench_[2]);
            const double max_len = 0.25;
            const double min_len = 0.04;
            const double arrow_len = std::clamp((teach_torque_mode_ ? 0.008 : 0.004) * fmag,
                                                min_len, max_len);
            double end[3];
            if (fmag > 1e-9)
            {
                end[0] = tcp[0] + virtual_wrench_[0] / fmag * arrow_len;
                end[1] = tcp[1] + virtual_wrench_[1] / fmag * arrow_len;
                end[2] = tcp[2] + virtual_wrench_[2] / fmag * arrow_len;
            }
            else
            {
                end[0] = tcp[0]; end[1] = tcp[1]; end[2] = tcp[2] + arrow_len;
            }

            float ax = 0.0f, ay = 0.0f;
            if (project_world_to_screen(window_, &scn_, end, ax, ay))
            {
                dl->AddLine(ImVec2(overlay_x_, overlay_y_), ImVec2(ax, ay),
                            IM_COL32(0, 210, 255, 240), 3.5f);
                dl->AddCircleFilled(ImVec2(ax, ay), 6.0f, IM_COL32(0, 230, 255, 250), 0);
                dl->AddCircle(ImVec2(ax, ay), 6.0f, IM_COL32(255, 255, 255, 180), 0, 1.5f);
                char ftext[32];
                std::snprintf(ftext, sizeof(ftext), "F=%.3f N", fmag);
                dl->AddText(ImVec2(ax + 8.0f, ay - 8.0f), IM_COL32(255, 255, 255, 220), ftext);
            }
        }
    }

    //==========================================================================
    // 清理
    //==========================================================================
    void Viewer::shutdown()
    {
        if (window_)
        {
            ImGui_ImplOpenGL3_Shutdown();
            ImGui_ImplGlfw_Shutdown();
            ImGui::DestroyContext();
        }
        if (teach_scratch_)
        {
            mj_deleteData(teach_scratch_);
            teach_scratch_ = nullptr;
        }
        if (m_)
        {
            mjv_freeScene(&scn_);
            mjr_freeContext(&con_);
            mj_deleteData(d_);
            mj_deleteModel(m_);
            m_ = nullptr;
            d_ = nullptr;
        }
        if (window_)
        {
            glfwDestroyWindow(window_);
            window_ = nullptr;
            glfwTerminate();
        }
    }
}
}

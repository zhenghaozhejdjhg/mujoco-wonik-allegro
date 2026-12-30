//==============================================================================
// viewer.hpp —— 主查看器（复刻 RobotLab / MuJoCo Studio 界面）
//   顶部主菜单栏 + 工具栏 + 左面板(Options/Help) + 右面板(Explorer/Inspector)
//   + 底部 Console + 状态栏 + 3D 视口 + 视图罗盘
//==============================================================================
#pragma once

#include <mujoco/mujoco.h>

#include <GLFW/glfw3.h>

#include <array>
#include <string>
#include <vector>

#include "control/dynamics.h"
#include "theme.hpp"

namespace fangzhen
{
namespace viewer
{
    class Viewer
    {
    public:
        Viewer();
        ~Viewer();

        // 完整主循环（关窗即退出）
        void run(int argc = 0, const char** argv = nullptr);

    private:
        // ---- 生命周期 ----
        void init_window();
        void init_imgui();
        void load_model(int index);
        void shutdown();

        // ---- 每帧 ----
        bool render_frame();

        // ---- UI 面板 ----
        void draw_top_bar();
        void draw_toolbar();
        void draw_status_bar();
        void draw_options_panel();
        void draw_options_content();
        void draw_help_tab();
        void draw_right_panel();
        void draw_explorer_content();
        void draw_inspector_content();
        void draw_console_panel();
        void draw_console_tab();
        void draw_view_gizmo();

        // ---- 3D 交互 ----
        void frame_camera();

        // ---- 示教模式（拖动末端红球 → 导纳滤波 → IK）----
        void teach_toggle();
        void teach_control_step();
        void teach_apply_virtual_force(double dx, double dy);
        bool teach_project_tcp(float& sx, float& sy) const;
        void draw_teach_overlay();
        // ---- 示教模式：阶段三辨识参数力矩拖动（Panda + pin 力矩场景）----
        void teach_torque_control_step();

        // ---- GLFW 回调 ----
        static void key_callback(GLFWwindow* w, int key, int sc, int act, int mods);
        static void cursor_callback(GLFWwindow* w, double x, double y);
        static void button_callback(GLFWwindow* w, int button, int act, int mods);
        static void scroll_callback(GLFWwindow* w, double dx, double dy);
        static void resize_callback(GLFWwindow* w, int width, int height);

        // ---- 状态 ----
        mjModel* m_ = nullptr;
        mjData* d_ = nullptr;
        mjvCamera cam_;
        mjvOption opt_;
        mjvScene scn_;
        mjrContext con_;
        GLFWwindow* window_ = nullptr;

        int cur_model_ = 0;
        bool paused_ = true;
        double speed_ = 1.0;

        // 相机拖拽
        bool button_left_ = false;
        bool button_middle_ = false;
        bool button_right_ = false;
        double lastx_ = 0.0;
        double lasty_ = 0.0;

        // 3D 视口关节拖动（MuJoCo 扰动：Ctrl+左键拖动 body）
        mjvPerturb perturb_;
        int        perturb_active_ = 0;   // 当前是否有扰动处于激活
        double     drag_start_x_ = 0.0;
        double     drag_start_y_ = 0.0;

        // ---- 示教模式状态 ----
        bool teach_mode_ = false;          // 是否开启示教模式
        bool teach_dragging_ = false;      // 是否正在拖动末端红球
        int  eef_site_ = -1;               // 末端 site 索引（-1 = 无）
        double teach_target_pos_[3] = {0.0, 0.0, 0.0};   // 期望 TCP 位置
        double teach_target_quat_[4] = {1.0, 0.0, 0.0, 0.0}; // 期望 TCP 姿态
        double adm_vel_[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // 导纳速度（线+角）
        double virtual_wrench_[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // 虚拟力/力矩
        // 导纳参数（运动学/IK 示教模式）
        double teach_mass_ = 0.5;
        double teach_damping_ = 12.0;
        double teach_rot_mass_ = 0.2;
        double teach_rot_damping_ = 3.0;
        // 辨识参数力矩拖动模式（Panda + pin 力矩场景）
        bool teach_torque_mode_ = false;
        double teach_alpha_ = 1.0;         // 摩擦补偿比例 alpha
        double teach_d_ = 8.0;             // 阻尼 D (N·m·s/rad)
        double teach_anchor_[3] = {0.0, 0.0, 0.0};
        double teach_force_[3] = {0.0, 0.0, 0.0};
        panda::DynamicsModelInfo teach_info_{};
        Eigen::Matrix<double, panda::kGravityParamDim, 1> teach_pi_g_ =
            Eigen::Matrix<double, panda::kGravityParamDim, 1>::Zero();
        panda::FrictionParams teach_fp_{};
        mjData* teach_scratch_ = nullptr;
        std::array<int, panda::kNumArmJoints> teach_act_ids_{};
        int pin_body_id_ = -1;
        // 2D 叠加圈缓存（屏幕投影）
        float overlay_x_ = 0.0f;
        float overlay_y_ = 0.0f;
        float overlay_radius_ = 12.0f;

        // UI 状态
        float ui_scale_ = 1.0f;
        ui::Theme ui_theme_ = ui::Theme::Dark;
        bool show_options_panel_ = true;
        bool show_help_tab_ = false;
        bool show_explorer_panel_ = true;
        bool show_inspector_panel_ = true;
        // 前若干帧持续请求选中 Inspector 标签（ImGui tab 布局延迟计算，单帧请求易失效）
        int force_inspector_tab_frames_ = 8;
        bool show_status_bar_ = true;
        bool show_toolbar_ = true;
        bool show_console_ = true;
        bool show_view_gizmo_ = true;
        float right_panel_width_ = 320.0f;
        float options_width_ = 300.0f;
        float bottom_panel_height_ = 160.0f;
        float top_bar_height_ = 0.0f;

        // Console
        std::vector<std::string> console_log_;
        char console_input_[256] = {0};
        bool console_focus_ = false;
        std::vector<std::string> console_history_;
        int console_history_pos_ = -1;

        // 选中关节
        int selected_joint_ = 0;

        // 帧率
        double fps_ = 0.0;
        double frame_time_ = 0.0;
        int step_count_ = 0;

        // 调试截图（--shot）：渲染 N 帧后抓取帧缓冲存 BMP 并退出
        bool shot_mode_ = false;
        int shot_delay_ = 60;
        int frame_cnt_ = 0;
        void save_framebuffer_bmp(const char* path);

        static constexpr double kFramePeriod = 1.0 / 100.0;
    };
}
}

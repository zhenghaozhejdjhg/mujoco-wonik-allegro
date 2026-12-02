//==============================================================================
// wonik-allegro-sim
// 精简 MuJoCo 仿真查看器：加载 wonik-allegro 灵巧手 MJCF 模型并可视化。
// 基于 MuJoCo 4.0.1 官方 basic.cc 示例改写。
//
// 用法：
//   wonik_allegro_sim [model.xml]
//   缺省加载编译期写入的源模型绝对路径（见 cmake/model_path.h）
//==============================================================================
#include <cstdio>
#include <cstring>
#include <string>

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include "model_path.h"  // WONIK_DEFAULT_MODEL（CMake 生成）

// ---- MuJoCo 数据结构 -------------------------------------------------------
static mjModel*   m   = nullptr;
static mjData*    d   = nullptr;
static mjvCamera  cam;
static mjvOption  opt;
static mjvScene   scn;
static mjrContext con;

// ---- 鼠标交互 ---------------------------------------------------------------
static bool   button_left   = false;
static bool   button_middle = false;
static bool   button_right  = false;
static double lastx = 0.0;
static double lasty = 0.0;

// ---- 运行状态 ---------------------------------------------------------------
static bool   paused    = false;   // 空格：暂停 / 恢复物理仿真
static int    sel_joint = 0;       // 当前选中关节（模型内关节序号）
static double qpos_step = 0.05;    // 每按一次方向键调整的弧度


static void print_help() {
    std::printf(
        "\n"
        "  ==================== wonik-allegro-sim ====================\n"
        "  鼠标：  左键旋转 | 右键平移 | 中键/滚轮 缩放\n"
        "  键盘：\n"
        "    SPACE       暂停 / 恢复物理仿真\n"
        "    BACKSPACE   复位仿真\n"
        "    TAB         循环选择关节\n"
        "    LEFT/RIGHT  微调选中关节角度（运动学演示）\n"
        "    ESC         退出\n"
        "  ============================================================\n\n");
}


// 键盘回调
static void keyboard(GLFWwindow* window, int key, int scancode, int act, int mods) {
    if (act != GLFW_PRESS && act != GLFW_REPEAT) {
        return;
    }

    switch (key) {
        case GLFW_KEY_ESCAPE:
            glfwSetWindowShouldClose(window, true);
            break;

        case GLFW_KEY_BACKSPACE:
            mj_resetData(m, d);
            mj_forward(m, d);
            std::printf("仿真已复位\n");
            break;

        case GLFW_KEY_SPACE:
            paused = !paused;
            std::printf("仿真 %s\n", paused ? "已暂停" : "运行中");
            break;

        case GLFW_KEY_TAB: {
            if (m->njnt == 0) {
                break;
            }
            sel_joint = (sel_joint + 1) % static_cast<int>(m->njnt);
            const char* jname = mj_id2name(m, mjOBJ_JOINT, sel_joint);
            std::printf("选中关节 [%d/%d]: %s\n", sel_joint,
                        static_cast<int>(m->njnt), jname ? jname : "?");
            break;
        }

        case GLFW_KEY_LEFT:
        case GLFW_KEY_RIGHT: {
            if (m->njnt == 0) {
                break;
            }
            int jtype = m->jnt_type[sel_joint];
            // 仅支持铰链 / 滑轨（1 个 qpos 维度）的简单演示
            if (jtype != mjJNT_HINGE && jtype != mjJNT_SLIDE) {
                std::printf("该关节不支持方向键微调\n");
                break;
            }
            int    qadr  = m->jnt_qposadr[sel_joint];
            double delta = (key == GLFW_KEY_RIGHT) ? qpos_step : -qpos_step;
            d->qpos[qadr] += delta;
            if (m->jnt_limited[sel_joint]) {
                double lo = m->jnt_range[2 * sel_joint];
                double hi = m->jnt_range[2 * sel_joint + 1];
                if (d->qpos[qadr] < lo) d->qpos[qadr] = lo;
                if (d->qpos[qadr] > hi) d->qpos[qadr] = hi;
            }
            mj_forward(m, d);
            break;
        }

        default:
            break;
    }
}


// 鼠标按键回调
static void mouse_button(GLFWwindow* window, int button, int act, int mods) {
    button_left   = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    button_middle = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
    button_right  = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);
    glfwGetCursorPos(window, &lastx, &lasty);
}


// 鼠标移动回调
static void mouse_move(GLFWwindow* window, double xpos, double ypos) {
    if (!button_left && !button_middle && !button_right) {
        return;
    }
    double dx = xpos - lastx;
    double dy = ypos - lasty;
    lastx = xpos;
    lasty = ypos;

    int width, height;
    glfwGetWindowSize(window, &width, &height);

    bool mod_shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                      glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);

    mjtMouse action;
    if (button_right) {
        action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
    } else if (button_left) {
        action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
    } else {
        action = mjMOUSE_ZOOM;
    }
    mjv_moveCamera(m, action, dx / height, dy / height, &cam);
}


// 滚轮回调
static void scroll(GLFWwindow* window, double xoffset, double yoffset) {
    mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &cam);
}


int main(int argc, const char** argv) {
    // 模型路径：命令行参数 > 编译期写入的源目录绝对路径
    // 注意：不要使用构建目录下拷贝的副本——本机企业加密软件会把
    // 构建期拷贝出的 STL 重新加密，导致 MuJoCo 无法解析。
    std::string model_path = WONIK_DEFAULT_MODEL;
    if (argc >= 2) {
        model_path = argv[1];
    }

    // 加载并编译模型
    char error[1000] = "Could not load model";
    m = mj_loadXML(model_path.c_str(), nullptr, error, 1000);
    if (!m) {
        std::fprintf(stderr, "加载模型失败: %s\n%s\n", model_path.c_str(), error);
        return 1;
    }
    d = mj_makeData(m);

    // 初始化 GLFW
    if (!glfwInit()) {
        mju_error("GLFW 初始化失败");
    }
    std::string title = "wonik-allegro-sim - " + std::string(m->names);
    GLFWwindow* window = glfwCreateWindow(1280, 900, title.c_str(), nullptr, nullptr);
    if (!window) {
        mju_error("GLFW 窗口创建失败");
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // 初始化可视化结构
    mjv_defaultCamera(&cam);
    mjv_defaultOption(&opt);
    mjv_defaultScene(&scn);
    mjr_defaultContext(&con);

    // 优先使用模型内 fixed_view 相机作为初始视角
    int fixed_id = mj_name2id(m, mjOBJ_CAMERA, "fixed_view");
    if (fixed_id >= 0) {
        cam.type = mjCAMERA_FIXED;
        cam.fixedcamid = fixed_id;
    } else {
        cam.type = mjCAMERA_FREE;
    }

    mjv_makeScene(m, &scn, 2000);
    mjr_makeContext(m, &con, mjFONTSCALE_150);

    // 注册回调
    glfwSetKeyCallback(window, keyboard);
    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetScrollCallback(window, scroll);

    print_help();
    std::printf("模型: %s  关节数: %d\n", model_path.c_str(),
                static_cast<int>(m->njnt));

    // 主循环
    while (!glfwWindowShouldClose(window)) {
        if (!paused) {
            mjtNum simstart = d->time;
            while (d->time - simstart < 1.0 / 60.0) {
                mj_step(m, d);
            }
        }

        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

        mjv_updateScene(m, d, &opt, nullptr, &cam, mjCAT_ALL, &scn);
        mjr_render(viewport, &scn, &con);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // 释放资源
    mjv_freeScene(&scn);
    mjr_freeContext(&con);
    mj_deleteData(d);
    mj_deleteModel(m);
    glfwTerminate();

    return 0;
}

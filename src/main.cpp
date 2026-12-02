//==============================================================================
// fangzhen —— 精简 C++ MuJoCo 仿真查看器（多模型）
// 加载 MJCF 模型并可视化，运行中可切换多个模型。
// 基于 MuJoCo 4.0.1 官方 basic.cc 示例改写。
//
// 用法：
//   wonik_allegro_sim [-m <模型名>] [model.xml]
//   缺省加载模型注册表中第一个模型（见 cmake/model_path.h）。
//   运行中可用数字键 1/2/... 或 M 循环切换模型。
//==============================================================================
#include <cstdio>
#include <cstring>
#include <string>

#if defined(_WIN32)
#include <windows.h>  // SetConsoleOutputCP / SetConsoleCP（控制台 UTF-8）
#endif

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include "model_path.h"  // fangzhen::kModels（CMake 生成）

using fangzhen::kModels;
using fangzhen::kModelCount;

// ---- MuJoCo 数据结构 -------------------------------------------------------
static mjModel*    m      = nullptr;
static mjData*     d      = nullptr;
static mjvCamera   cam;
static mjvOption   opt;
static mjvScene    scn;
static mjrContext  con;
static GLFWwindow* window = nullptr;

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
static int    cur_model = 0;       // 当前模型在注册表中的下标

static const double kFrameTime = 1.0 / 60.0;


// 按注册表下标加载模型，替换当前场景；成功返回 true
static bool load_model(int index) {
    if (index < 0 || index >= kModelCount) {
        return false;
    }
    const char* path = kModels[index].path;

    // 先加载新模型，成功后再释放旧模型，避免失败时黑屏
    char error[1000] = "Could not load model";
    mjModel* new_m = mj_loadXML(path, nullptr, error, 1000);
    if (!new_m) {
        std::fprintf(stderr, "加载模型失败 [%s]: %s\n%s\n",
                     kModels[index].name, path, error);
        return false;
    }
    mjData* new_d = mj_makeData(new_m);

    // 释放旧资源
    if (m) {
        mjv_freeScene(&scn);
        mjr_freeContext(&con);
        mj_deleteData(d);
        mj_deleteModel(m);
    }

    m = new_m;
    d = new_d;
    cur_model = index;
    sel_joint = 0;

    // 重建可视化结构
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

    // 更新窗口标题
    if (window) {
        std::string title = "fangzhen - " + std::string(kModels[index].name) +
                            " - " + std::string(m->names);
        glfwSetWindowTitle(window, title.c_str());
    }

    std::printf("已切换模型 [%d/%d] %s\n  路径: %s\n  关节数: %d  执行器: %d\n",
                index + 1, kModelCount, kModels[index].name, path,
                static_cast<int>(m->njnt), static_cast<int>(m->nu));
    return true;
}


static void print_help() {
    std::printf(
        "\n"
        "  ====================== fangzhen ======================\n"
        "  鼠标：  左键旋转 | 右键平移 | 中键/滚轮 缩放\n"
        "  键盘：\n"
        "    1/2/...     切换到对应序号的模型\n"
        "    M           循环切换模型\n"
        "    SPACE       暂停 / 恢复物理仿真\n"
        "    BACKSPACE   复位仿真\n"
        "    TAB         循环选择关节\n"
        "    LEFT/RIGHT  微调选中关节角度（运动学演示）\n"
        "    ESC         退出\n"
        "  ======================================================\n\n");
    std::printf("  可用模型（%d）：\n", kModelCount);
    for (int i = 0; i < kModelCount; ++i) {
        std::printf("    [%d] %s\n", i + 1, kModels[i].name);
    }
    std::printf("\n");
}


// 键盘回调
static void keyboard(GLFWwindow* window, int key, int scancode, int act, int mods) {
    if (act != GLFW_PRESS && act != GLFW_REPEAT) {
        return;
    }

    // 数字键 1-9：切换到对应序号的模型
    if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) {
        int idx = key - GLFW_KEY_1;
        if (idx < kModelCount) {
            load_model(idx);
        } else {
            std::printf("没有第 %d 个模型（共 %d 个）\n", idx + 1, kModelCount);
        }
        return;
    }

    switch (key) {
        case GLFW_KEY_ESCAPE:
            glfwSetWindowShouldClose(window, true);
            break;

        case GLFW_KEY_M:
            load_model((cur_model + 1) % kModelCount);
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
#if defined(_WIN32)
    // Windows 控制台默认按 GBK 解码，而本程序输出 UTF-8 中文，
    // 会把「鼠标」显示成「榧犳爣」这类乱码。这里把控制台输入/输出
    // 代码页切到 UTF-8（65001），并让标准输出使用 UTF-8。
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif

    // ---- 解析命令行：-m <模型名> 或 直接给 [model.xml] ----
    int         start = -1;   // 起始模型下标（-1 = 未指定）
    std::string custom_path;  // 命令行直接指定的模型文件
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) {
            std::string name = argv[++i];
            for (int k = 0; k < kModelCount; ++k) {
                if (name == kModels[k].name) {
                    start = k;
                    break;
                }
            }
            if (start < 0) {
                std::fprintf(stderr, "未知模型: %s\n可用模型：\n", name.c_str());
                for (int k = 0; k < kModelCount; ++k) {
                    std::fprintf(stderr, "  %s\n", kModels[k].name);
                }
                return 2;
            }
        } else if (!a.empty() && a[0] != '-') {
            custom_path = a;
        }
    }

    // 初始化 GLFW（先建窗口，load_model 会据其更新标题）
    if (!glfwInit()) {
        mju_error("GLFW 初始化失败");
    }
    window = glfwCreateWindow(1280, 900, "fangzhen", nullptr, nullptr);
    if (!window) {
        mju_error("GLFW 窗口创建失败");
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // 注册回调
    glfwSetKeyCallback(window, keyboard);
    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetScrollCallback(window, scroll);

    print_help();

    // 若命令行直接给了模型文件，则加载它；否则从注册表加载
    bool ok = false;
    if (!custom_path.empty()) {
        char error[1000] = "Could not load model";
        m = mj_loadXML(custom_path.c_str(), nullptr, error, 1000);
        if (!m) {
            std::fprintf(stderr, "加载模型失败: %s\n%s\n", custom_path.c_str(), error);
            glfwTerminate();
            return 1;
        }
        d = mj_makeData(m);
        mjv_defaultCamera(&cam);
        mjv_defaultOption(&opt);
        mjv_defaultScene(&scn);
        mjr_defaultContext(&con);
        int fixed_id = mj_name2id(m, mjOBJ_CAMERA, "fixed_view");
        if (fixed_id >= 0) {
            cam.type = mjCAMERA_FIXED;
            cam.fixedcamid = fixed_id;
        } else {
            cam.type = mjCAMERA_FREE;
        }
        mjv_makeScene(m, &scn, 2000);
        mjr_makeContext(m, &con, mjFONTSCALE_150);
        std::string title = "fangzhen - " + std::string(m->names);
        glfwSetWindowTitle(window, title.c_str());
        std::printf("已加载模型: %s  关节数: %d\n", custom_path.c_str(),
                    static_cast<int>(m->njnt));
        ok = true;
    } else {
        ok = load_model(start >= 0 ? start : 0);
    }

    if (!ok) {
        glfwTerminate();
        return 1;
    }

    // 主循环
    while (!glfwWindowShouldClose(window)) {
        if (!paused) {
            mjtNum simstart = d->time;
            while (d->time - simstart < kFrameTime) {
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

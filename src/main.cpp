//==============================================================================
// fangzhen —— 精简 C++ MuJoCo 仿真查看器（RobotLab / MuJoCo Studio 风格界面）
//
// 界面复刻自参考项目 mujoco_simulate（RobotLab）：
//   顶部主菜单栏 + 工具栏，左侧 Options/Help，右侧 Explorer/Inspector，
//   底部 Console + 状态栏，中央 3D 视口 + 视图罗盘。
//
// 用法：
//   wonik_allegro_sim [-m <模型名>] [model.xml]
//==============================================================================
#include <cstdio>

#if defined(_WIN32)
#include <windows.h>  // SetConsoleOutputCP / SetConsoleCP（控制台 UTF-8）
#endif

#include "viewer.hpp"

int main(int argc, const char** argv)
{
#if defined(_WIN32)
    // Windows 控制台默认按 GBK 解码，而本程序输出 UTF-8 中文，
    // 这里把控制台输入/输出代码页切到 UTF-8（65001）。
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif

    (void)argc;
    (void)argv;

    fangzhen::viewer::Viewer viewer;
    viewer.run(argc, argv);

    return 0;
}

// Windows 控制台默认按 GBK 解码，这里切到 UTF-8（65001）以正确显示中文输出。
#pragma once

#if defined(_WIN32)
#include <windows.h>

inline void init_console_utf8()
{
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
}
#else
inline void init_console_utf8() {}
#endif

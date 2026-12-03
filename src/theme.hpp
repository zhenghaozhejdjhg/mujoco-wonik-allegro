//==============================================================================
// theme.hpp —— ImGui 主题（复刻 MuJoCo Studio：Light / Dark / Classic）
//==============================================================================
#pragma once

#include <string_view>

struct ImFont;

namespace fangzhen
{
namespace ui
{
    enum class Theme
    {
        Light,
        Dark,
        Classic,
    };

    // 应用主题（重置 ImGuiStyle 后设置颜色/圆角/间距，并按 dpi_scale 缩放）
    void apply_theme(Theme theme, float dpi_scale);

    // 加载 Studio 同款字体（Atkinson Hyperlegible Next + FontAwesome 图标）
    void load_fonts();

    // Studio 等宽字体（加载失败时为 nullptr），用于状态栏等需要稳定列宽的位置
    ImFont* mono_font();

    // 显示名："Light" / "Dark" / "Classic"
    const char* theme_name(Theme theme);

    // 持久化名："light" / "dark" / "classic"
    const char* theme_to_string(Theme theme);

    // 从持久化名解析，大小写不敏感；无法识别时返回 fallback
    Theme theme_from_string(std::string_view name, Theme fallback = Theme::Dark);
}
}

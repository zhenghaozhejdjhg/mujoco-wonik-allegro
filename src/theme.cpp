//==============================================================================
// theme.cpp —— ImGui 主题实现
// 移植自 MuJoCo Studio 4.0.1 主题（Apache-2.0，源自 studio/ux/theme.cc），
// 与参考项目 mujoco_simulate/rctl/src/viewer/studio_theme.cpp 保持一致。
//==============================================================================
#include "theme.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>

#include "imgui/imgui.h"

namespace fangzhen
{
namespace ui
{
    namespace
    {
        ImFont* g_mono_font = nullptr;

        float truncf(float v) { return std::floor(v); }

        ImVec2 trunc2(float x, float y) { return ImVec2(truncf(x), truncf(y)); }
    }

    void apply_theme(Theme theme, float dpi_scale)
    {
        ImGuiStyle& s = ImGui::GetStyle();
        s = ImGuiStyle();
        s.FontScaleDpi = dpi_scale;
        ImVec4* c = s.Colors;

        if (theme == Theme::Dark)
        {
            ImGui::StyleColorsDark(&s);

            // Cool slate backgrounds with subtle blue undertone.
            c[ImGuiCol_Text] = ImVec4(0.92, 0.93, 0.95, 1.00);
            c[ImGuiCol_TextDisabled] = ImVec4(0.45, 0.47, 0.50, 1.00);
            c[ImGuiCol_WindowBg] = ImVec4(0.16, 0.17, 0.19, 1.00);
            c[ImGuiCol_ChildBg] = ImVec4(0.16, 0.17, 0.19, 1.00);
            c[ImGuiCol_PopupBg] = ImVec4(0.24, 0.25, 0.28, 1.00);
            c[ImGuiCol_Border] = ImVec4(0.10, 0.10, 0.12, 0.40);
            c[ImGuiCol_BorderShadow] = ImVec4(0.00, 0.00, 0.00, 0.00);

            c[ImGuiCol_FrameBg] = ImVec4(0.22, 0.23, 0.26, 1.00);
            c[ImGuiCol_FrameBgHovered] = ImVec4(0.26, 0.27, 0.30, 1.00);
            c[ImGuiCol_FrameBgActive] = ImVec4(0.30, 0.31, 0.35, 1.00);

            c[ImGuiCol_TitleBg] = ImVec4(0.12, 0.13, 0.15, 1.00);
            c[ImGuiCol_TitleBgActive] = ImVec4(0.14, 0.15, 0.17, 1.00);
            c[ImGuiCol_TitleBgCollapsed] = ImVec4(0.12, 0.13, 0.15, 0.90);
            c[ImGuiCol_MenuBarBg] = ImVec4(0.12, 0.13, 0.15, 1.00);

            c[ImGuiCol_ScrollbarBg] = ImVec4(0.00, 0.00, 0.00, 0.00);
            c[ImGuiCol_ScrollbarGrab] = ImVec4(0.34, 0.35, 0.38, 1.00);
            c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.42, 0.43, 0.46, 1.00);
            c[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.55, 0.56, 0.60, 1.00);

            c[ImGuiCol_CheckMark] = ImVec4(0.35, 0.50, 0.72, 1.00);
            c[ImGuiCol_SliderGrab] = ImVec4(0.28, 0.40, 0.58, 1.00);
            c[ImGuiCol_SliderGrabActive] = ImVec4(0.35, 0.50, 0.72, 1.00);

            c[ImGuiCol_Button] = ImVec4(0.28, 0.29, 0.33, 1.00);
            c[ImGuiCol_ButtonHovered] = ImVec4(0.34, 0.36, 0.40, 1.00);
            c[ImGuiCol_ButtonActive] = ImVec4(0.32, 0.45, 0.66, 1.00);

            c[ImGuiCol_Header] = ImVec4(0.22, 0.23, 0.26, 1.00);
            c[ImGuiCol_HeaderHovered] = ImVec4(0.32, 0.36, 0.42, 0.60);
            c[ImGuiCol_HeaderActive] = ImVec4(0.36, 0.41, 0.48, 0.85);

            c[ImGuiCol_Separator] = ImVec4(0.08, 0.08, 0.10, 0.50);
            c[ImGuiCol_SeparatorHovered] = ImVec4(0.36, 0.41, 0.48, 0.50);
            c[ImGuiCol_SeparatorActive] = ImVec4(0.36, 0.41, 0.48, 0.80);

            c[ImGuiCol_ResizeGrip] = ImVec4(0.36, 0.41, 0.48, 0.25);
            c[ImGuiCol_ResizeGripHovered] = ImVec4(0.36, 0.41, 0.48, 0.67);
            c[ImGuiCol_ResizeGripActive] = ImVec4(0.36, 0.41, 0.48, 0.95);

            c[ImGuiCol_PlotLines] = ImVec4(0.35, 0.50, 0.72, 1.00);
            c[ImGuiCol_PlotLinesHovered] = ImVec4(1.00, 0.43, 0.35, 1.00);
            c[ImGuiCol_PlotHistogram] = ImVec4(0.35, 0.50, 0.72, 1.00);
            c[ImGuiCol_PlotHistogramHovered] = ImVec4(0.36, 0.41, 0.48, 1.00);
            c[ImGuiCol_TextSelectedBg] = ImVec4(0.32, 0.36, 0.42, 0.50);
            c[ImGuiCol_ModalWindowDimBg] = ImVec4(0.00, 0.00, 0.00, 0.50);
            c[ImGuiCol_DragDropTarget] = ImVec4(0.35, 0.50, 0.72, 0.90);
            c[ImGuiCol_NavCursor] = ImVec4(0.36, 0.41, 0.48, 1.00);
            c[ImGuiCol_NavWindowingHighlight] = ImVec4(1.00, 1.00, 1.00, 0.70);
            c[ImGuiCol_NavWindowingDimBg] = ImVec4(0.00, 0.00, 0.00, 0.30);

            c[ImGuiCol_DockingEmptyBg] = ImVec4(0.14, 0.15, 0.17, 1.00);
            c[ImGuiCol_Tab] = ImVec4(0.16, 0.17, 0.19, 1.00);
            c[ImGuiCol_TabHovered] = ImVec4(0.32, 0.36, 0.42, 0.60);
            c[ImGuiCol_TabSelected] = ImVec4(0.22, 0.23, 0.26, 1.00);
            c[ImGuiCol_TabDimmed] = ImVec4(0.14, 0.15, 0.17, 1.00);
            c[ImGuiCol_TabDimmedSelected] = ImVec4(0.20, 0.21, 0.24, 1.00);
            c[ImGuiCol_DockingPreview] = ImVec4(0.36, 0.41, 0.48, 0.40);
            c[ImGuiCol_TableRowBg] = ImVec4(0.16, 0.17, 0.19, 1.00);
            c[ImGuiCol_TableRowBgAlt] = ImVec4(0.20, 0.21, 0.24, 1.00);
        }
        else if (theme == Theme::Light)
        {
            ImGui::StyleColorsLight(&s);

            const ImVec4 text = ImVec4(0.14, 0.15, 0.18, 1.00);
            const ImVec4 text_dim = ImVec4(0.45, 0.47, 0.50, 1.00);
            const ImVec4 bg = ImVec4(0.96, 0.96, 0.97, 1.00);
            const ImVec4 surface = ImVec4(1.00, 1.00, 1.00, 1.00);
            const ImVec4 border = ImVec4(0.82, 0.83, 0.85, 1.00);
            const ImVec4 input = ImVec4(0.93, 0.93, 0.95, 1.00);
            const ImVec4 accent = ImVec4(0.38, 0.60, 0.90, 1.00);
            const ImVec4 accent_hover = ImVec4(0.38, 0.60, 0.90, 0.18);
            const ImVec4 accent_dim = ImVec4(0.38, 0.60, 0.90, 0.10);
            const ImVec4 header = ImVec4(0.90, 0.91, 0.92, 1.00);
            const ImVec4 grab = ImVec4(0.70, 0.71, 0.73, 1.00);

            c[ImGuiCol_Text] = text;
            c[ImGuiCol_TextDisabled] = text_dim;
            c[ImGuiCol_WindowBg] = bg;
            c[ImGuiCol_ChildBg] = bg;
            c[ImGuiCol_PopupBg] = ImVec4(0.94, 0.94, 0.95, 1.00);
            c[ImGuiCol_Border] = border;
            c[ImGuiCol_BorderShadow] = ImVec4(0.00, 0.00, 0.00, 0.00);

            c[ImGuiCol_FrameBg] = input;
            c[ImGuiCol_FrameBgHovered] = accent_hover;
            c[ImGuiCol_FrameBgActive] = ImVec4(0.38, 0.60, 0.90, 0.30);

            c[ImGuiCol_TitleBg] = header;
            c[ImGuiCol_TitleBgActive] = ImVec4(0.88, 0.89, 0.90, 1.00);
            c[ImGuiCol_TitleBgCollapsed] = ImVec4(0.92, 0.93, 0.94, 0.90);
            c[ImGuiCol_MenuBarBg] = header;

            c[ImGuiCol_ScrollbarBg] = ImVec4(0.00, 0.00, 0.00, 0.00);
            c[ImGuiCol_ScrollbarGrab] = grab;
            c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.56, 0.57, 0.60, 1.00);
            c[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.42, 0.43, 0.46, 1.00);

            c[ImGuiCol_CheckMark] = accent;
            c[ImGuiCol_SliderGrab] = accent;
            c[ImGuiCol_SliderGrabActive] = ImVec4(0.30, 0.52, 0.82, 1.00);

            c[ImGuiCol_Button] = ImVec4(0.86, 0.87, 0.89, 1.00);
            c[ImGuiCol_ButtonHovered] = accent_hover;
            c[ImGuiCol_ButtonActive] = accent;
            c[ImGuiCol_Header] = header;
            c[ImGuiCol_HeaderHovered] = accent_hover;
            c[ImGuiCol_HeaderActive] = ImVec4(0.38, 0.60, 0.90, 0.30);

            c[ImGuiCol_Separator] = border;
            c[ImGuiCol_SeparatorHovered] = accent;
            c[ImGuiCol_SeparatorActive] = accent;

            c[ImGuiCol_ResizeGrip] = accent_dim;
            c[ImGuiCol_ResizeGripHovered] = accent_hover;
            c[ImGuiCol_ResizeGripActive] = accent;

            c[ImGuiCol_Tab] = bg;
            c[ImGuiCol_TabHovered] = accent_hover;
            c[ImGuiCol_TabSelected] = surface;
            c[ImGuiCol_TabDimmed] = bg;
            c[ImGuiCol_TabDimmedSelected] = ImVec4(0.97, 0.97, 0.98, 1.00);
            c[ImGuiCol_DockingEmptyBg] = header;
            c[ImGuiCol_DockingPreview] = ImVec4(0.22, 0.47, 0.82, 0.30);

            c[ImGuiCol_TextSelectedBg] = accent_hover;
            c[ImGuiCol_DragDropTarget] = accent;
            c[ImGuiCol_NavCursor] = accent;
            c[ImGuiCol_ModalWindowDimBg] = ImVec4(0.00, 0.00, 0.00, 0.30);
            c[ImGuiCol_TableRowBg] = surface;
            c[ImGuiCol_TableRowBgAlt] = ImVec4(0.92, 0.92, 0.94, 1.00);
        }
        else
        {
            ImGui::StyleColorsDark(&s);
            const ImVec4 black = ImVec4(0.00, 0.00, 0.00, 1.0);
            const ImVec4 window = ImVec4(0.25, 0.25, 0.25, 1.0);
            const ImVec4 font_active = ImVec4(1.00, 1.00, 1.00, 1.0);
            const ImVec4 font_inactive = ImVec4(0.50, 0.50, 0.50, 1.0);
            const ImVec4 thumb = ImVec4(0.12, 0.12, 0.12, 1.0);
            const ImVec4 section = ImVec4(0.40, 0.15, 0.15, 1.0);
            const ImVec4 button = ImVec4(0.60, 0.40, 0.40, 1.0);
            const ImVec4 check = ImVec4(0.40, 0.40, 0.70, 1.0);
            const ImVec4 frame = ImVec4(0.40, 0.30, 0.40, 1.0);
            const ImVec4 slider = ImVec4(0.60, 0.40, 0.60, 1.0);

            c[ImGuiCol_WindowBg] = window;
            c[ImGuiCol_ChildBg] = black;
            c[ImGuiCol_PopupBg] = window;
            c[ImGuiCol_Text] = font_active;
            c[ImGuiCol_TextDisabled] = font_inactive;
            c[ImGuiCol_CheckMark] = font_active;
            c[ImGuiCol_Header] = section;
            c[ImGuiCol_HeaderHovered] = section;
            c[ImGuiCol_HeaderActive] = section;
            c[ImGuiCol_TitleBgActive] = window;
            c[ImGuiCol_ScrollbarBg] = window;
            c[ImGuiCol_ScrollbarGrab] = thumb;
            c[ImGuiCol_ScrollbarGrabHovered] = thumb;
            c[ImGuiCol_ScrollbarGrabActive] = thumb;
            c[ImGuiCol_FrameBg] = frame;
            c[ImGuiCol_FrameBgHovered] = frame;
            c[ImGuiCol_FrameBgActive] = frame;
            c[ImGuiCol_SliderGrab] = slider;
            c[ImGuiCol_SliderGrabActive] = slider;
            c[ImGuiCol_Button] = window;
            c[ImGuiCol_ButtonHovered] = button;
            c[ImGuiCol_ButtonActive] = button;
            c[ImGuiCol_Tab] = window;
            c[ImGuiCol_TabHovered] = check;
            c[ImGuiCol_TabSelected] = check;
            c[ImGuiCol_TabDimmed] = window;
            c[ImGuiCol_TabDimmedSelected] = check;
        }

        const float scale = s.FontScaleDpi;
        const float rounding = 3.0f;
        const int hspacing = 3;
        const int vspacing = 2;

        s.DisplaySafeAreaPadding = ImVec2(0, 0);
        s.WindowPadding = trunc2(6.0f * scale, 6.0f * scale);
        s.FramePadding = trunc2(hspacing * scale, 4.0f * scale);
        s.ItemSpacing = trunc2(hspacing * scale, vspacing * scale);
        s.ItemInnerSpacing = trunc2(hspacing * scale, vspacing * scale);
        s.WindowRounding = truncf(rounding * scale);
        s.FrameRounding = truncf(rounding * scale);
        s.TabRounding = truncf(rounding * scale);
        s.ScrollbarRounding = truncf(rounding * scale);
        s.ChildRounding = truncf(rounding * scale);
        s.GrabRounding = truncf(rounding * scale);
        s.PopupRounding = truncf(rounding * scale);
        s.WindowBorderSize = 0.0f;
        s.FrameBorderSize = 1.0f;
        s.PopupBorderSize = 1.0f;
        s.IndentSpacing = truncf(10.0f * scale);
        s.ScrollbarSize = truncf(10.0f * scale);
        s.GrabMinSize = truncf(5.0f * scale);
        s.WindowMenuButtonPosition = ImGuiDir_None;
        s.TabCloseButtonMinWidthSelected = 0.0f;
        s.DockingNodeHasCloseButton = false;
    }

    void load_fonts()
    {
        ImGuiIO& io = ImGui::GetIO();

        const char* main_path = "assets/fonts/AtkinsonHyperlegibleNext[wght].ttf";
        ImFont* main_font = io.Fonts->AddFontFromFileTTF(main_path, 16.0f);
        if (!main_font)
        {
            std::printf("[font] 加载 UI 字体失败 '%s'，使用 ImGui 默认字体\n", main_path);
            io.Fonts->AddFontDefault();
            return;
        }

        // 合并中文字体（微软雅黑），使界面中文可正常显示（否则显示为 ???）
        // msyh.ttc 是字体集合，FontNo=0 取「Microsoft YaHei」。
        {
            ImFontConfig cjk_cfg;
            cjk_cfg.MergeMode = true;
            cjk_cfg.PixelSnapH = true;
            cjk_cfg.FontNo = 0;
            const char* cjk_path = "C:/Windows/Fonts/msyh.ttc";
            if (!io.Fonts->AddFontFromFileTTF(cjk_path, 16.0f, &cjk_cfg,
                                              io.Fonts->GetGlyphRangesChineseSimplifiedCommon()))
            {
                std::printf("[font] 加载中文字体失败 '%s'（中文将显示为 ?）\n", cjk_path);
            }
        }

        ImFontConfig icon_cfg;
        icon_cfg.MergeMode = true;
        icon_cfg.PixelSnapH = true;
        static const ImWchar icon_ranges[] = {0xF000, 0xF8FF, 0};
        if (!io.Fonts->AddFontFromFileTTF("assets/fonts/fontawesome-webfont.ttf",
                                          13.0f, &icon_cfg, icon_ranges))
        {
            std::printf("[font] 加载图标字体失败 'assets/fonts/fontawesome-webfont.ttf'\n");
        }

        // Studio 同款等宽字体（状态栏等需要稳定列宽的位置使用）
        g_mono_font = io.Fonts->AddFontFromFileTTF(
            "assets/fonts/AtkinsonHyperlegibleMono-Regular.ttf", 14.0f);
        if (!g_mono_font)
        {
            std::printf("[font] 加载等宽字体失败 'assets/fonts/AtkinsonHyperlegibleMono-Regular.ttf'\n");
        }
    }

    ImFont* mono_font()
    {
        return g_mono_font;
    }

    const char* theme_name(Theme theme)
    {
        switch (theme)
        {
        case Theme::Light:   return "Light";
        case Theme::Dark:    return "Dark";
        case Theme::Classic: return "Classic";
        }
        return "Dark";
    }

    const char* theme_to_string(Theme theme)
    {
        switch (theme)
        {
        case Theme::Light:   return "light";
        case Theme::Dark:    return "dark";
        case Theme::Classic: return "classic";
        }
        return "dark";
    }

    Theme theme_from_string(std::string_view name, Theme fallback)
    {
        std::string lower(name);
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (lower == "light")   return Theme::Light;
        if (lower == "dark")    return Theme::Dark;
        if (lower == "classic") return Theme::Classic;
        return fallback;
    }
}
}

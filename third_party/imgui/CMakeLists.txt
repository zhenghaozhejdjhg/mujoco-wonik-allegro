#===============================================================================
# Dear ImGui 1.92.9b (docking) + ImPlot 1.0
#
# 作为 fangzhen 的内部依赖源码构建（复用参考项目 mujoco_simulate/imgui）。
# 代码统一使用 "imgui/imgui.h" 形式，因此 include 根需包含 include/。
#===============================================================================
add_library(imgui STATIC)
add_library(imgui::imgui ALIAS imgui)

target_include_directories(imgui
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/imgui>
)

file(GLOB SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
)
target_sources(imgui PRIVATE ${SOURCES})

set_target_properties(imgui PROPERTIES DEBUG_POSTFIX d)

find_package(OpenGL REQUIRED)

if(WIN32)
    target_include_directories(imgui PUBLIC
        ${GLFW_DIR}/include
        ${GLEW_DIR}/include
    )
    target_link_libraries(imgui PUBLIC
        ${GLFW_DIR}/lib/glfw3.lib
        ${GLEW_DIR}/lib/glew32s.lib
        opengl32.lib
    )
    if(MSVC)
        target_compile_options(imgui PRIVATE /bigobj /utf-8)
    endif()
elseif(UNIX)
    find_package(glfw3 REQUIRED)
    find_package(GLEW REQUIRED)
    target_link_libraries(imgui PUBLIC
        glfw
        OpenGL::OpenGL
        GLEW::GLEW
        dl
    )
endif()

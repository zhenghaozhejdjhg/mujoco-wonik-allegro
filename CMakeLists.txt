#===============================================================================
# wonik-allegro-sim  ——  精简 C++ MuJoCo 仿真查看器
#
# 依赖（默认根目录 D:/develop，可用 -DMUJOCO_DEPS_ROOT=... 覆盖）：
#   <root>/mujoco-4.0.1        MuJoCo 4.0.1（include/ + lib/mujoco.lib + bin/mujoco.dll）
#   <root>/glfw-3.4-msvc       GLFW 3.4（include/ + lib/glfw3.lib）
#   <root>/glew-2.2.0-msvc     GLEW 2.2.0（include/ + lib/glew32s.lib，静态链接）
#
# 构建：
#   cmake -S . -B build -G "Visual Studio 17 2022" -A x64
#   cmake --build build --config Release
# 运行（工作目录须为项目根，模型用相对路径）：
#   build/Release/wonik_allegro_sim.exe
#===============================================================================
cmake_minimum_required(VERSION 3.16)
project(wonik-allegro-sim VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# VS 多配置生成器默认输出到 build/<Config>/，统一后便于运行
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY        ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG  ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin)

#-------------------------------------------------------------------------------
# 依赖路径解析（环境变量 > 默认值，均可通过 -D 覆盖）
#-------------------------------------------------------------------------------
if(DEFINED ENV{MUJOCO_DEPS_ROOT})
    set(MUJOCO_DEPS_ROOT "$ENV{MUJOCO_DEPS_ROOT}" CACHE PATH "依赖根目录")
else()
    set(MUJOCO_DEPS_ROOT "D:/develop" CACHE PATH "依赖根目录")
endif()

set(MUJOCO_DIR "${MUJOCO_DEPS_ROOT}/mujoco-4.0.1"  CACHE PATH "MuJoCo 安装目录")
set(GLFW_DIR   "${MUJOCO_DEPS_ROOT}/glfw-3.4-msvc" CACHE PATH "GLFW 安装目录")
set(GLEW_DIR   "${MUJOCO_DEPS_ROOT}/glew-2.2.0-msvc" CACHE PATH "GLEW 安装目录")

foreach(_dep_dir "${MUJOCO_DIR}" "${GLFW_DIR}" "${GLEW_DIR}")
    if(NOT EXISTS "${_dep_dir}")
        message(FATAL_ERROR
            "依赖目录不存在: ${_dep_dir}\n"
            "请用 -DMUJOCO_DEPS_ROOT=<路径> 指定依赖根目录，"
            "或分别用 -DMUJOCO_DIR= -DGLFW_DIR= -DGLEW_DIR= 覆盖。")
    endif()
endforeach()

message(STATUS "MuJoCo : ${MUJOCO_DIR}")
message(STATUS "GLFW   : ${GLFW_DIR}")
message(STATUS "GLEW   : ${GLEW_DIR}")

#-------------------------------------------------------------------------------
# 第三方：Dear ImGui (docking) + ImPlot（项目内源码依赖）
#-------------------------------------------------------------------------------
add_subdirectory(third_party/imgui EXCLUDE_FROM_ALL)

#-------------------------------------------------------------------------------
# 可执行目标
#-------------------------------------------------------------------------------
add_executable(wonik_allegro_sim
    src/main.cpp
    src/viewer.cpp
    src/theme.cpp
)

#-------------------------------------------------------------------------------
# 可视化仿真模型注册表
#   新增模型步骤：
#     1) 把模型目录放到 model/<名称>/，其 MJCF 为 model/<名称>/<名称>.xml
#     2) 在下面的列表加一行 <名称>
#   程序运行时可用数字键（1、2、…）或 -m <名称> 切换模型。
#   列表顺序即模型编号：第 1 个 = 默认打开模型。
#-------------------------------------------------------------------------------
set(FANGZHEN_MODELS
    "universal-robots-ur5e"
    "wonik-allegro"
    "unitree-g1"
    "leap-hand"
    "franka-emika-panda"
)
list(LENGTH FANGZHEN_MODELS FANGZHEN_MODEL_COUNT)
set(FANGZHEN_MODEL_ENTRIES "")
foreach(_model ${FANGZHEN_MODELS})
    if(_model STREQUAL "franka-emika-panda")
        # Panda 使用阶段三力矩拖动场景：带销、关节摩擦与力矩电机，与辨识参数匹配
        set(_model_path "${CMAKE_SOURCE_DIR}/panda_assembly/scenes/panda_pin_torque_vis.xml")
    else()
        set(_model_path "${CMAKE_SOURCE_DIR}/model/${_model}/${_model}.xml")
    endif()
    string(APPEND FANGZHEN_MODEL_ENTRIES
        "    { \"${_model}\", \"${_model_path}\" },\n")
endforeach()

# 生成 model_path.h：把模型注册表（名称 + 源目录绝对路径）写入程序。
# 说明：某些环境（企业透明加密）会把构建期拷贝出的资源重新加密，
# 导致 MuJoCo 无法读取；因此程序默认直接从源目录加载。
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/model_path.h.in"
    "${CMAKE_BINARY_DIR}/generated/model_path.h"
    @ONLY
)

message(STATUS "模型(${FANGZHEN_MODEL_COUNT}) : ${FANGZHEN_MODELS}")

target_include_directories(wonik_allegro_sim PRIVATE
    "${CMAKE_BINARY_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src"
    "${MUJOCO_DIR}/include"
    "${GLFW_DIR}/include"
    "${GLEW_DIR}/include"
)

target_link_directories(wonik_allegro_sim PRIVATE
    "${MUJOCO_DIR}/lib"
    "${GLFW_DIR}/lib"
    "${GLEW_DIR}/lib"
)

find_package(OpenGL REQUIRED)
find_package(Threads REQUIRED)

# GLEW 静态库：必须定义 GLEW_STATIC，且要在 opengl32 之前
target_compile_definitions(wonik_allegro_sim PRIVATE GLEW_STATIC)

target_link_libraries(wonik_allegro_sim PRIVATE
    imgui::imgui
    mujoco
    glfw3
    glew32s
    OpenGL::GL
    Threads::Threads
)

if(MSVC)
    target_compile_options(wonik_allegro_sim PRIVATE /W3 /bigobj /utf-8)
    target_compile_definitions(wonik_allegro_sim PRIVATE NOMINMAX)
    # MuJoCo 为动态库（mujoco.lib 是导入库），运行时需要 mujoco.dll
    target_compile_definitions(wonik_allegro_sim PRIVATE MUJOCO_DLL)
endif()

#-------------------------------------------------------------------------------
# 构建后处理：拷贝运行时 DLL 与模型资源到输出目录
#-------------------------------------------------------------------------------
if(WIN32)
    # MuJoCo 动态库
    add_custom_command(TARGET wonik_allegro_sim POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MUJOCO_DIR}/bin/mujoco.dll"
                "$<TARGET_FILE_DIR:wonik_allegro_sim>"
        COMMENT "拷贝 mujoco.dll"
    )
    # MuJoCo 插件目录（可选，缺失不报错）
    if(EXISTS "${MUJOCO_DIR}/bin/mujoco_plugin")
        add_custom_command(TARGET wonik_allegro_sim POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${MUJOCO_DIR}/bin/mujoco_plugin"
                    "$<TARGET_FILE_DIR:wonik_allegro_sim>/mujoco_plugin"
            COMMENT "拷贝 mujoco_plugin"
        )
    endif()
endif()

# 拷贝模型目录到输出目录（可选）。
# 警告：若系统装有企业透明加密软件（如 E-SafeNet/亿赛通），拷贝出的 STL
# 会被重新加密，MuJoCo 将无法读取。故默认关闭；如确认环境无此问题，
# 可用 -DCOPY_MODEL_TO_OUTPUT=ON 开启。
option(COPY_MODEL_TO_OUTPUT "把 model/ 拷贝到输出目录（加密环境请勿开启）" OFF)
if(COPY_MODEL_TO_OUTPUT)
    add_custom_command(TARGET wonik_allegro_sim POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${CMAKE_SOURCE_DIR}/model"
                "$<TARGET_FILE_DIR:wonik_allegro_sim>/model"
        COMMENT "拷贝 model 目录"
    )
endif()

# Panda 力引导装配仿真（C++ 核心库与 Function 指令）
add_subdirectory(panda_assembly)

# 查看器的 Panda 示教拖动复用 panda_core 的动力学回归与摩擦模型（阶段三辨识参数）
target_link_libraries(wonik_allegro_sim PRIVATE panda_core)

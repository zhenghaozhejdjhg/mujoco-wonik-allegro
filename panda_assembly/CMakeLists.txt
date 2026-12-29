#===============================================================================
# panda_assembly —— Franka Panda 力引导自主装配仿真（C++ 版）
#
# 由根 CMakeLists.txt 通过 add_subdirectory(panda_assembly) 引入。
# 依赖：MuJoCo C++ SDK（${MUJOCO_DIR}）与 Eigen（${EIGEN3_DIR}，默认
#       ${MUJOCO_DEPS_ROOT}/Eigen3-3.4/include/eigen3）。
#
# 构建产物（输出到 build/bin，与查看器同目录）：
#   panda_sim_smoke.exe            阶段一：最小仿真循环
#   panda_check_jacobian.exe       阶段一：销尖几何雅可比校验
#   panda_track_trajectories.exe   阶段一：直线 / 圆形 / 8 字轨迹跟踪
#   panda_compare_solvers.exe      阶段二：COD / DLS / 自适应 DLS / 零空间 / QP 对比
#   panda_view_compare.exe         阶段二：5 台 Panda 并排的 3D 实时对比演示（GLFW/OpenGL）
#===============================================================================

set(EIGEN3_DIR "${MUJOCO_DEPS_ROOT}/Eigen3-3.4/include/eigen3"
    CACHE PATH "Eigen 头文件目录（其下应有 Eigen/Dense）")
if(NOT EXISTS "${EIGEN3_DIR}/Eigen/Dense")
    message(FATAL_ERROR
        "找不到 Eigen 头文件: ${EIGEN3_DIR}/Eigen/Dense\n"
        "请用 -DEIGEN3_DIR=<路径> 指定。")
endif()

add_library(panda_core STATIC
    simulation/scene.cpp
    control/kinematics.cpp
    control/ik_solvers.cpp
    control/scenarios.cpp
)

# 运行期模型与输出目录直接写入程序（避免依赖当前工作目录，也规避加密软件对拷贝资源的二次加密）
target_compile_definitions(panda_core PUBLIC
    PANDA_ASSEMBLY_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)

target_include_directories(panda_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${EIGEN3_DIR}"
    "${MUJOCO_DIR}/include"
)

target_link_directories(panda_core PUBLIC "${MUJOCO_DIR}/lib")
target_link_libraries(panda_core PUBLIC mujoco)

if(MSVC)
    target_compile_options(panda_core PUBLIC /W3 /utf-8)
    target_compile_definitions(panda_core PUBLIC NOMINMAX MUJOCO_DLL _CRT_SECURE_NO_WARNINGS)
endif()

# 三条 Function 指令，各自独立文件夹
set(PANDA_COMMANDS
    sim_smoke
    check_jacobian
    track_trajectories
    compare_solvers
)

foreach(_cmd ${PANDA_COMMANDS})
    add_executable(panda_${_cmd} "Function/${_cmd}/main.cpp")
    target_link_libraries(panda_${_cmd} PRIVATE panda_core)

    if(WIN32)
        add_custom_command(TARGET panda_${_cmd} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MUJOCO_DIR}/bin/mujoco.dll"
                    "$<TARGET_FILE_DIR:panda_${_cmd}>"
            COMMENT "拷贝 mujoco.dll"
        )
    endif()
endforeach()

#-------------------------------------------------------------------------------
# 3D 对比演示（需要 GLFW / OpenGL；与查看器使用同一套依赖）
#-------------------------------------------------------------------------------
add_executable(panda_view_compare "Function/view_compare/main.cpp")
target_include_directories(panda_view_compare PRIVATE "${GLFW_DIR}/include")
target_link_directories(panda_view_compare PRIVATE "${GLFW_DIR}/lib")
target_link_libraries(panda_view_compare PRIVATE panda_core glfw3 OpenGL::GL)
if(WIN32)
    add_custom_command(TARGET panda_view_compare POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MUJOCO_DIR}/bin/mujoco.dll"
                "$<TARGET_FILE_DIR:panda_view_compare>"
        COMMENT "拷贝 mujoco.dll"
    )
endif()

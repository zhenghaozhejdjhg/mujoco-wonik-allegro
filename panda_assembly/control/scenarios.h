// 阶段二 · 四个测试场景定义（compare_solvers 与 view_compare 共用）。
#pragma once

#include <Eigen/Dense>

#include <functional>
#include <string>
#include <vector>

#include "simulation/scene.h"

namespace panda {

struct Scenario {
    std::string name;
    std::string description;
    double duration = 0.0;
    ArmVector q_start = ArmVector::Zero();
    // 输入 t，输出期望销尖位置 p_d、线速度 v_d、姿态 R_d、角速度 w_d（均为基座系）
    std::function<void(double, Eigen::Vector3d&, Eigen::Vector3d&, Eigen::Matrix3d&, Eigen::Vector3d&)>
        eval;
};

// 五次平滑起停：返回 (s, ds/dtau)，tau 截断到 [0, 1]
void smoothstep(double tau, double& s, double& ds);

// 需要传入已加载单机场景的 PandaScene（内部会临时设置关节角，返回前恢复 home）
std::vector<Scenario> build_scenarios(PandaScene& scene);

}  // namespace panda

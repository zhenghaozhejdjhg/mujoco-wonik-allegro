// 销尖工具系运动学：姿态误差、几何雅可比（文档公式）、DLS 速度逆解。
#pragma once

#include <Eigen/Dense>

#include "simulation/scene.h"

namespace panda {

using Twist = Eigen::Matrix<double, 6, 1>;
using Jacobian = Eigen::Matrix<double, 6, kNumArmJoints>;

Eigen::Vector3d rotation_vector(const Eigen::Matrix3d& R);

// 旋转向量 -> 旋转矩阵（Rodrigues），用于姿态插值
Eigen::Matrix3d rotation_matrix_from_vector(const Eigen::Vector3d& w);

struct PoseError {
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();  // 位置误差（基座系，m）
    Eigen::Vector3d rot = Eigen::Vector3d::Zero();  // 姿态误差旋转向量（基座系，rad）
};

// e_p = p_des - p，e_R = rotvec(R_des * R^T)
PoseError pose_error(const Eigen::Vector3d& p_des, const Eigen::Matrix3d& R_des,
                     const Eigen::Vector3d& p, const Eigen::Matrix3d& R);

// 按文档公式 J_i = [z_i x (p_T - p_i); z_i] 计算 6x7 销尖几何雅可比（基座系）
Jacobian geometric_jacobian(const PandaScene& scene);

// MuJoCo mj_jacSite 的 6x7 版本（只取七轴臂列），用于交叉检查
Jacobian mujoco_jacobian(const PandaScene& scene);

// 阻尼最小二乘速度逆解：dq = J^T (J J^T + lambda^2 I)^-1 twist
Eigen::Matrix<double, kNumArmJoints, 1> dls_velocity(const Jacobian& J, const Twist& twist,
                                                     double damping);

}  // namespace panda

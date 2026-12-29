// 阶段三 · 动力学辨识公共工具：重力/刚体动力学回归矩阵、摩擦模型、SVD 最小二乘。
#pragma once

#include <mujoco/mujoco.h>

#include <Eigen/Dense>

#include <array>
#include <string>
#include <vector>

#include "simulation/scene.h"

namespace panda {

constexpr int kGravityParamDim = 28;  // 7 组 × [m, hx, hy, hz]（每组 4 参数，在 link 系）
constexpr int kRbdParamDim = 70;      // 7 组 × [m, h(3), I_o(6)]（每组 10 参数）
constexpr int kDynParamDim = 77;      // 70 刚体参数 + 7 电枢惯量

// 7 个刚体组：link1..link6 单刚体 + link7 组（link7 + hand + 左右手指 + pin 视为刚体组）
struct DynamicsModelInfo {
    std::array<int, kNumArmJoints> link_body_ids{};  // link1..link7
    std::array<int, kNumArmJoints> joint_ids{};      // joint1..joint7
    std::array<int, kNumArmJoints> dof_adr{};
    std::array<int, kNumArmJoints> qpos_adr{};
    std::vector<int> group7_bodies;                  // link7, hand, left_finger, right_finger, pin
    Eigen::Vector3d gravity = Eigen::Vector3d(0.0, 0.0, -9.81);
};

DynamicsModelInfo make_dynamics_model_info(const mjModel* m);

// 以下回归矩阵都要求 d 的运动学已对当前 q 刷新（mj_forward / mj_kinematics 之后）
// 重力保持力矩回归矩阵 Y_g：7×28，满足 tau_hold = Y_g * pi_g
Eigen::Matrix<double, kNumArmJoints, kGravityParamDim>
gravity_regressor(const mjModel* m, const mjData* d, const DynamicsModelInfo& info);

// 刚体逆动力学回归矩阵 Y_rbd：7×77（含 7 个电枢惯量列），
// 满足 M qdd + C(q,qd)qd + g(q) = Y_rbd * pi_rbd
Eigen::Matrix<double, kNumArmJoints, kDynParamDim>
dynamics_regressor(const mjModel* m, const mjData* d, const DynamicsModelInfo& info,
                   const ArmVector& qd, const ArmVector& qacc);

struct FrictionParams {
    ArmVector fc = ArmVector::Zero();  // 库仑摩擦 N·m
    ArmVector fv = ArmVector::Zero();  // 黏性摩擦 N·m·s/rad
};

// 库仑+黏性摩擦模型（精确符号，用于拟合预测）
ArmVector friction_torque(const FrictionParams& p, const ArmVector& qd);

// 拖动补偿用摩擦模型：符号用 tanh(qd/0.02) 平滑，避免零速换向抖振
ArmVector friction_compensation(const FrictionParams& p, const ArmVector& qd);

// link7 刚体组在 link7 坐标系下的真实合成惯量（质量、一阶矩、关于 link7 原点的惯量）
struct GroupInertia {
    double mass = 0.0;
    Eigen::Vector3d first_moment = Eigen::Vector3d::Zero();
    Eigen::Matrix3d inertia_origin = Eigen::Matrix3d::Zero();
};
GroupInertia link7_group_true_inertia(const mjModel* m, const mjData* d,
                                      const DynamicsModelInfo& info);

struct LeastSquaresResult {
    Eigen::VectorXd x;
    int rank = 0;
    double s_max = 0.0;
    double condition = 0.0;
    double residual_rms = 0.0;
};

// 截断 SVD 最小二乘：A x ≈ b，忽略小于 rel_tol * s_max 的奇异值
LeastSquaresResult solve_truncated_svd(const Eigen::MatrixXd& A, const Eigen::VectorXd& b,
                                       double rel_tol = 1e-6);

std::string json_num(double v, int prec = 8);
std::string json_eigen(const Eigen::VectorXd& v, int prec = 6);
std::string json_eigen3(const Eigen::Vector3d& v, int prec = 6);

}  // namespace panda

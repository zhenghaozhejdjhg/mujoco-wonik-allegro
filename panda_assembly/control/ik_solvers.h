// 阶段二 · 速度级冗余逆解器：COD、DLS、自适应 DLS、零空间控制、带约束速度级 QP。
#pragma once

#include <Eigen/Dense>

#include "control/kinematics.h"

namespace panda {

enum class SolverStatus { Ok = 0, Infeasible = 1, Timeout = 2, NonFinite = 3 };

const char* status_name(SolverStatus status);

struct SolverConfig {
    // 任务行归一化参考尺度（线速度 m/s，角速度 rad/s）：W = diag(1/s_v, 1/s_v, 1/s_v, 1/s_w, 1/s_w, 1/s_w)
    double lin_scale = 0.1;
    double ang_scale = 0.5;

    // DLS 固定阻尼
    double dls_lambda = 0.05;

    // 自适应 DLS：lambda(sigma_min) = lambda_max / (1 + (sigma_min / sigma_thresh)^power)
    double adaptive_lambda_max = 0.25;
    double adaptive_sigma_thresh = 0.25;
    double adaptive_power = 4.0;

    // 零空间次要任务：接近限位时产生背离限位的排斥速度
    // z_i = gain * (1/(d_lo + eps) - 1/(d_hi + eps))，d_lo/d_hi 为距下/上限距离
    double nullspace_gain = 0.02;
    double nullspace_eps = 0.02;

    // 带约束 QP：min ||W(J x - v)||^2 + lambda^2 ||x||^2 + mu ||x - x_prev||^2
    double qp_lambda = 0.05;
    double qp_mu = 0.05;
    double qp_qd_max = 1.5;      // 关节速度限幅 rad/s
    double qp_a_max = 30.0;      // 关节加速度限幅 rad/s^2
    double qp_margin = 0.08;     // 位置预测余量（rad）
    int qp_max_iter = 100;       // 有效集法最大迭代次数（超过记为 Timeout）
    double qp_tol = 1e-10;       // 步长收敛阈值
};

struct SolverOutput {
    ArmVector dq = ArmVector::Zero();
    SolverStatus status = SolverStatus::Ok;
    double damping_used = 0.0;   // DLS / 自适应 DLS 实际阻尼；其他方法为 0
    int iterations = 0;          // QP 坐标下降迭代次数；其他方法为 0
    double solve_time_us = 0.0;  // 求解耗时（微秒）
    double sigma_min = 0.0;      // 自适应 DLS 内部 SVD 的最小奇异值；其他方法为 0
};

// 任务行归一化矩阵 W（6x6）
Eigen::Matrix<double, 6, 6> task_scale(const SolverConfig& cfg);

// 归一化任务雅可比的最小奇异值（用于记录与自适应阻尼）
double min_singular_value(const Jacobian& J, const SolverConfig& cfg);

// COD 最小范数最小二乘：J_s x ≈ v_s（Eigen CompleteOrthogonalDecomposition）
SolverOutput solve_cod(const Jacobian& J, const Twist& twist, const SolverConfig& cfg);

// 固定阻尼 DLS：x = J_s^T (J_s J_s^T + lambda^2 I)^-1 v_s
SolverOutput solve_dls(const Jacobian& J, const Twist& twist, const SolverConfig& cfg);

// 自适应 DLS：按 J_s 的 SVD 最小奇异值平滑调整阻尼
SolverOutput solve_adaptive_dls(const Jacobian& J, const Twist& twist, const SolverConfig& cfg);

// 零空间控制：主任务 DLS + (I - J^+ J) * z，z 在接近限位时把关节推离限位
SolverOutput solve_nullspace(const Jacobian& J, const Twist& twist, const ArmVector& q,
                             const ArmVector& q_min, const ArmVector& q_max,
                             const SolverConfig& cfg);

// 带约束速度级 QP：速度/加速度/位置预测约束统一为逐关节上下界，有效集法精确求解
SolverOutput solve_qp(const Jacobian& J, const Twist& twist, const ArmVector& q,
                      const ArmVector& q_min, const ArmVector& q_max,
                      const ArmVector& x_prev, double dt, const SolverConfig& cfg);

}  // namespace panda

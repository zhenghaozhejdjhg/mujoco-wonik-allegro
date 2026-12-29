#include "control/ik_solvers.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>

namespace panda {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point start)
{
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

// 求解 box-QP：min 0.5 x^T H x + g^T x, s.t. lb <= x <= ub（H 对称正定）
// 原始有效集法：维护工作集 W（固定在边界的变量），自由变量上解等式子问题；
// 步长撞到边界则把该变量加入 W，自由方向收敛后按乘子符号释放最违反约束的变量，直至 KKT 成立。
// 返回迭代次数；超过 max_iter 或出现数值问题返回 -1
int solve_box_qp(const Eigen::Matrix<double, kNumArmJoints, kNumArmJoints>& H,
                 const Eigen::Matrix<double, kNumArmJoints, 1>& g,
                 const Eigen::Matrix<double, kNumArmJoints, 1>& lb,
                 const Eigen::Matrix<double, kNumArmJoints, 1>& ub,
                 Eigen::Matrix<double, kNumArmJoints, 1>& x, int max_iter, double tol)
{
    constexpr int n = kNumArmJoints;
    for (int i = 0; i < n; ++i) {
        x[i] = std::clamp(x[i], lb[i], ub[i]);
    }
    std::array<bool, n> fixed{};
    for (int i = 0; i < n; ++i) {
        fixed[static_cast<size_t>(i)] = (ub[i] - lb[i]) <= 1e-12;
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        const ArmVector grad = H * x + g;

        std::array<int, n> free_idx{};
        int nf = 0;
        for (int i = 0; i < n; ++i) {
            if (!fixed[static_cast<size_t>(i)]) {
                free_idx[static_cast<size_t>(nf++)] = i;
            }
        }

        // 自由变量子问题：H_ff p_f = -grad_f
        ArmVector p = ArmVector::Zero();
        double p_max = 0.0;
        if (nf > 0) {
            Eigen::MatrixXd Hff(nf, nf);
            Eigen::VectorXd rhs(nf);
            for (int a = 0; a < nf; ++a) {
                const int i = free_idx[static_cast<size_t>(a)];
                rhs[a] = -grad[i];
                for (int b = 0; b < nf; ++b) {
                    Hff(a, b) = H(i, free_idx[static_cast<size_t>(b)]);
                }
            }
            const Eigen::VectorXd pf = Hff.ldlt().solve(rhs);
            if (!pf.allFinite()) {
                return -1;
            }
            for (int a = 0; a < nf; ++a) {
                const int i = free_idx[static_cast<size_t>(a)];
                p[i] = pf[a];
                p_max = std::max(p_max, std::abs(pf[a]));
            }
        }

        if (p_max <= tol) {
            // 自由方向已收敛：检查工作集乘子符号，若违反则释放最严重的一个
            int release = -1;
            double worst = tol;
            for (int i = 0; i < n; ++i) {
                if (!fixed[static_cast<size_t>(i)]) continue;
                if ((ub[i] - lb[i]) <= 1e-12) continue;
                const bool at_lb = x[i] <= lb[i] + 1e-12;
                const bool at_ub = x[i] >= ub[i] - 1e-12;
                // 下界要求 grad >= 0；上界要求 grad <= 0
                if (at_lb && -grad[i] > worst) {
                    worst = -grad[i];
                    release = i;
                }
                if (at_ub && grad[i] > worst) {
                    worst = grad[i];
                    release = i;
                }
            }
            if (release < 0) {
                return iter + 1;  // KKT 成立
            }
            fixed[static_cast<size_t>(release)] = false;
            continue;
        }

        // 沿下降方向步进，撞到边界则把该变量固定
        double alpha = 1.0;
        int blocking = -1;
        for (int a = 0; a < nf; ++a) {
            const int i = free_idx[static_cast<size_t>(a)];
            double t = 1.0;
            if (p[i] > 1e-15) {
                t = (ub[i] - x[i]) / p[i];
            } else if (p[i] < -1e-15) {
                t = (lb[i] - x[i]) / p[i];
            }
            if (t < alpha) {
                alpha = t;
                blocking = i;
            }
        }
        alpha = std::clamp(alpha, 0.0, 1.0);
        x += alpha * p;
        for (int i = 0; i < n; ++i) {
            x[i] = std::clamp(x[i], lb[i], ub[i]);
        }
        if (blocking >= 0 && alpha < 1.0) {
            fixed[static_cast<size_t>(blocking)] = true;
        }
    }
    return -1;
}

bool all_finite(const ArmVector& v)
{
    for (int i = 0; i < kNumArmJoints; ++i) {
        if (!std::isfinite(v[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

const char* status_name(SolverStatus status)
{
    switch (status) {
        case SolverStatus::Ok:
            return "ok";
        case SolverStatus::Infeasible:
            return "infeasible";
        case SolverStatus::Timeout:
            return "timeout";
        case SolverStatus::NonFinite:
            return "nonfinite";
    }
    return "unknown";
}

Eigen::Matrix<double, 6, 6> task_scale(const SolverConfig& cfg)
{
    Eigen::Matrix<double, 6, 6> W = Eigen::Matrix<double, 6, 6>::Zero();
    W.diagonal() << 1.0 / cfg.lin_scale, 1.0 / cfg.lin_scale, 1.0 / cfg.lin_scale,
        1.0 / cfg.ang_scale, 1.0 / cfg.ang_scale, 1.0 / cfg.ang_scale;
    return W;
}

double min_singular_value(const Jacobian& J, const SolverConfig& cfg)
{
    const Jacobian Js = task_scale(cfg) * J;
    Eigen::JacobiSVD<Jacobian> svd(Js, Eigen::ComputeFullU | Eigen::ComputeFullV);
    return svd.singularValues().minCoeff();
}
//COD最小范数最小二乘解
SolverOutput solve_cod(const Jacobian& J, const Twist& twist, const SolverConfig& cfg)
{
    const auto start = Clock::now();
    SolverOutput out;
    const Eigen::Matrix<double, 6, 6> W = task_scale(cfg);
    const Jacobian Js = W * J;//当前构型的销尖几何雅可比（6×7）
    const Twist vs = W * twist;//期望任务速度

    // Eigen 的 COD：在变换后的坐标中置零秩亏方向分量，得到最小范数最小二乘解
    const auto cod = Js.completeOrthogonalDecomposition();
    out.dq = cod.solve(vs);
    out.solve_time_us = elapsed_us(start);
    out.status = all_finite(out.dq) ? SolverStatus::Ok : SolverStatus::NonFinite;
    return out;
}

SolverOutput solve_dls(const Jacobian& J, const Twist& twist, const SolverConfig& cfg)
{
    const auto start = Clock::now();
    SolverOutput out;
    const Eigen::Matrix<double, 6, 6> W = task_scale(cfg);
    const Jacobian Js = W * J;
    const Twist vs = W * twist;

    out.dq = dls_velocity(Js, vs, cfg.dls_lambda);
    out.damping_used = cfg.dls_lambda;
    out.solve_time_us = elapsed_us(start);
    out.status = all_finite(out.dq) ? SolverStatus::Ok : SolverStatus::NonFinite;
    return out;
}

SolverOutput solve_adaptive_dls(const Jacobian& J, const Twist& twist, const SolverConfig& cfg)
{
    const auto start = Clock::now();
    SolverOutput out;
    const Eigen::Matrix<double, 6, 6> W = task_scale(cfg);
    const Jacobian Js = W * J;
    const Twist vs = W * twist;

    Eigen::JacobiSVD<Jacobian> svd(Js, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix<double, 6, 1> s = svd.singularValues();
    const double sigma_min = s.minCoeff();
    out.sigma_min = sigma_min;

    // 随最小奇异值平滑增大阻尼：sigma_min 越小阻尼越接近 lambda_max
    const double ratio = sigma_min / cfg.adaptive_sigma_thresh;
    const double lambda =
        cfg.adaptive_lambda_max / (1.0 + std::pow(ratio, cfg.adaptive_power));
    out.damping_used = lambda;

    Eigen::Matrix<double, 6, 1> coeff = Eigen::Matrix<double, 6, 1>::Zero();
    for (int i = 0; i < 6; ++i) {
        const double si = s[i];
        coeff[i] = si / (si * si + lambda * lambda) * svd.matrixU().col(i).dot(vs);
    }
    out.dq = svd.matrixV().leftCols<6>() * coeff;
    out.solve_time_us = elapsed_us(start);
    out.status = all_finite(out.dq) ? SolverStatus::Ok : SolverStatus::NonFinite;
    return out;
}

SolverOutput solve_nullspace(const Jacobian& J, const Twist& twist, const ArmVector& q,
                             const ArmVector& q_min, const ArmVector& q_max,
                             const SolverConfig& cfg)
{
    const auto start = Clock::now();
    SolverOutput out;
    const Eigen::Matrix<double, 6, 6> W = task_scale(cfg);
    const Jacobian Js = W * J;
    const Twist vs = W * twist;

    // 阻尼伪逆 J^+ = J_s^T (J_s J_s^T + lambda^2 I)^-1
    const Eigen::Matrix<double, 6, 6> A =
        Js * Js.transpose() + cfg.dls_lambda * cfg.dls_lambda * Eigen::Matrix<double, 6, 6>::Identity();
    const Eigen::Matrix<double, kNumArmJoints, 6> J_pinv =
        Js.transpose() * A.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());
    out.damping_used = cfg.dls_lambda;

    const ArmVector dq_task = J_pinv * vs;

    // 次要任务：接近限位时产生背离限位的排斥速度（远离上/下限的对称形式）
    ArmVector z = ArmVector::Zero();
    for (int i = 0; i < kNumArmJoints; ++i) {
        const double d_lo = std::max(q[i] - q_min[i], 0.0);
        const double d_hi = std::max(q_max[i] - q[i], 0.0);
        z[i] = cfg.nullspace_gain *
               (1.0 / (d_lo + cfg.nullspace_eps) - 1.0 / (d_hi + cfg.nullspace_eps));
    }
    const Eigen::Matrix<double, kNumArmJoints, kNumArmJoints> N =
        Eigen::Matrix<double, kNumArmJoints, kNumArmJoints>::Identity() - J_pinv * Js;
    out.dq = dq_task + N * z;

    out.solve_time_us = elapsed_us(start);
    out.status = all_finite(out.dq) ? SolverStatus::Ok : SolverStatus::NonFinite;
    return out;
}

SolverOutput solve_qp(const Jacobian& J, const Twist& twist, const ArmVector& q,
                      const ArmVector& q_min, const ArmVector& q_max,
                      const ArmVector& x_prev, double dt, const SolverConfig& cfg)
{
    const auto start = Clock::now();
    SolverOutput out;
    const Eigen::Matrix<double, 6, 6> W = task_scale(cfg);
    const Jacobian Js = W * J;
    const Twist vs = W * twist;

    // 目标：min ||J_s x - v_s||^2 + lambda^2 ||x||^2 + mu ||x - x_prev||^2
    //      = 0.5 x^T H x + g^T x + const
    const Eigen::Matrix<double, kNumArmJoints, kNumArmJoints> H =
        Js.transpose() * Js +
        (cfg.qp_lambda * cfg.qp_lambda + cfg.qp_mu) *
            Eigen::Matrix<double, kNumArmJoints, kNumArmJoints>::Identity();
    const ArmVector g = -Js.transpose() * vs - cfg.qp_mu * x_prev;

    // 速度、加速度（相对上周期下发速度）、位置预测三类约束统一折叠为逐关节上下界
    ArmVector lb = ArmVector::Zero();
    ArmVector ub = ArmVector::Zero();
    for (int i = 0; i < kNumArmJoints; ++i) {
        const double lb_vel = -cfg.qp_qd_max;
        const double ub_vel = cfg.qp_qd_max;
        const double lb_acc = x_prev[i] - cfg.qp_a_max * dt;
        const double ub_acc = x_prev[i] + cfg.qp_a_max * dt;
        const double lb_pos = (q_min[i] + cfg.qp_margin - q[i]) / dt;
        const double ub_pos = (q_max[i] - cfg.qp_margin - q[i]) / dt;
        lb[i] = std::max({lb_vel, lb_acc, lb_pos});
        ub[i] = std::min({ub_vel, ub_acc, ub_pos});
        if (!std::isfinite(lb[i]) || !std::isfinite(ub[i])) {
            out.status = SolverStatus::NonFinite;
            out.solve_time_us = elapsed_us(start);
            return out;
        }
        if (lb[i] > ub[i] + 1e-12) {
            // 无可行解：记录并中止该次试验（由调用方处置）
            out.status = SolverStatus::Infeasible;
            out.solve_time_us = elapsed_us(start);
            return out;
        }
        if (lb[i] > ub[i]) {
            lb[i] = ub[i] = 0.5 * (lb[i] + ub[i]);
        }
    }

    ArmVector x = x_prev;  // 以 x_prev 作热启动
    const int iter = solve_box_qp(H, g, lb, ub, x, cfg.qp_max_iter, cfg.qp_tol);
    out.dq = x;
    out.solve_time_us = elapsed_us(start);
    out.iterations = (iter < 0) ? cfg.qp_max_iter : iter;

    if (!all_finite(out.dq)) {
        out.status = SolverStatus::NonFinite;
    } else if (iter < 0) {
        out.status = SolverStatus::Timeout;
    } else {
        out.status = SolverStatus::Ok;
    }
    return out;
}

}  // namespace panda

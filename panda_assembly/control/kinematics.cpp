#include "control/kinematics.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace panda {

Eigen::Vector3d rotation_vector(const Eigen::Matrix3d& R)
{
    // 由四元数恢复轴角，保证 [-pi, pi] 且对单位阵/近 pi 都稳定
    Eigen::Quaterniond q(R);
    q.normalize();
    const Eigen::Vector3d v = q.vec();
    const double n = v.norm();
    if (n < 1e-12) {
        return Eigen::Vector3d::Zero();
    }
    double angle = 2.0 * std::atan2(n, q.w());
    if (angle > EIGEN_PI) {
        angle -= 2.0 * EIGEN_PI;
    }
    return v * (angle / n);
}

Eigen::Matrix3d rotation_matrix_from_vector(const Eigen::Vector3d& w)
{
    const double angle = w.norm();
    if (angle < 1e-12) {
        return Eigen::Matrix3d::Identity();
    }
    return Eigen::AngleAxisd(angle, w / angle).toRotationMatrix();
}

PoseError pose_error(const Eigen::Vector3d& p_des, const Eigen::Matrix3d& R_des,
                     const Eigen::Vector3d& p, const Eigen::Matrix3d& R)
{
    PoseError err;
    err.pos = p_des - p;
    err.rot = rotation_vector(R_des * R.transpose());
    return err;
}

Jacobian geometric_jacobian(const PandaScene& scene)
{
    const mjData* d = scene.data;
    const Eigen::Vector3d p_tip =
        Eigen::Map<const Eigen::Vector3d>(d->site_xpos + 3 * scene.tool_site_id);

    Jacobian J = Jacobian::Zero();
    for (int k = 0; k < kNumArmJoints; ++k) {
        const int jid = scene.arm_joint_ids[static_cast<size_t>(k)];
        const Eigen::Vector3d z = Eigen::Map<const Eigen::Vector3d>(d->xaxis + 3 * jid);
        const Eigen::Vector3d p_i = Eigen::Map<const Eigen::Vector3d>(d->xanchor + 3 * jid);
        J.block<3, 1>(0, k) = z.cross(p_tip - p_i);
        J.block<3, 1>(3, k) = z;
    }
    return J;
}

Jacobian mujoco_jacobian(const PandaScene& scene)
{
    const int nv = static_cast<int>(scene.model->nv);
    std::vector<double> jacp(static_cast<size_t>(3 * nv), 0.0);
    std::vector<double> jacr(static_cast<size_t>(3 * nv), 0.0);
    mj_jacSite(scene.model, scene.data, jacp.data(), jacr.data(), scene.tool_site_id);

    // MuJoCo 布局为 [3][nv]：jacp[row * nv + dof]
    Jacobian J = Jacobian::Zero();
    for (int k = 0; k < kNumArmJoints; ++k) {
        const int dof = scene.arm_dof_adr[static_cast<size_t>(k)];
        J(0, k) = jacp[0 * nv + dof];
        J(1, k) = jacp[1 * nv + dof];
        J(2, k) = jacp[2 * nv + dof];
        J(3, k) = jacr[0 * nv + dof];
        J(4, k) = jacr[1 * nv + dof];
        J(5, k) = jacr[2 * nv + dof];
    }
    return J;
}

Eigen::Matrix<double, kNumArmJoints, 1> dls_velocity(const Jacobian& J, const Twist& twist,
                                                     double damping)
{
    const Eigen::Matrix<double, 6, 6> A =
        J * J.transpose() + damping * damping * Eigen::Matrix<double, 6, 6>::Identity();
    const Twist y = A.ldlt().solve(twist);
    return J.transpose() * y;
}

}  // namespace panda

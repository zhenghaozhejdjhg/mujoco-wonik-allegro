#include "control/dynamics.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace panda {
namespace {

Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
         -v.y(), v.x(), 0.0;
    return S;
}

Eigen::Matrix3d sym6_to_mat(const Eigen::Matrix<double, 6, 1>& v)
{
    // 顺序: xx, yy, zz, xy, xz, yz
    Eigen::Matrix3d M;
    M << v[0], v[3], v[4],
         v[3], v[1], v[5],
         v[4], v[5], v[2];
    return M;
}

Eigen::Matrix<double, 6, 1> mat_to_sym6(const Eigen::Matrix3d& M)
{
    Eigen::Matrix<double, 6, 1> v;
    v << M(0, 0), M(1, 1), M(2, 2), M(0, 1), M(0, 2), M(1, 2);
    return v;
}

Eigen::Matrix3d body_rot(const mjData* d, int body_id)
{
    return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(d->xmat + 9 * body_id);
}

Eigen::Vector3d body_pos(const mjData* d, int body_id)
{
    return Eigen::Map<const Eigen::Vector3d>(d->xpos + 3 * body_id);
}

}  // namespace

DynamicsModelInfo make_dynamics_model_info(const mjModel* m)
{
    DynamicsModelInfo info;
    for (int k = 0; k < kNumArmJoints; ++k) {
        const std::string lname = "link" + std::to_string(k + 1);
        const std::string jname = "joint" + std::to_string(k + 1);
        const int bid = mj_name2id(m, mjOBJ_BODY, lname.c_str());
        const int jid = mj_name2id(m, mjOBJ_JOINT, jname.c_str());
        if (bid < 0 || jid < 0) {
            throw std::runtime_error("动力学模型缺少 " + lname + " / " + jname);
        }
        info.link_body_ids[static_cast<size_t>(k)] = bid;
        info.joint_ids[static_cast<size_t>(k)] = jid;
        info.dof_adr[static_cast<size_t>(k)] = static_cast<int>(m->jnt_dofadr[jid]);
        info.qpos_adr[static_cast<size_t>(k)] = static_cast<int>(m->jnt_qposadr[jid]);
    }
    for (const char* name : {"link7", "hand", "left_finger", "right_finger", "pin"}) {
        const int bid = mj_name2id(m, mjOBJ_BODY, name);
        if (bid < 0) {
            throw std::runtime_error(std::string("动力学模型缺少刚体: ") + name);
        }
        info.group7_bodies.push_back(bid);
    }
    info.gravity = Eigen::Vector3d(m->opt.gravity[0], m->opt.gravity[1], m->opt.gravity[2]);
    return info;
}

Eigen::Matrix<double, kNumArmJoints, kGravityParamDim>
gravity_regressor(const mjModel* m, const mjData* d, const DynamicsModelInfo& info)
{
    (void)m;
    Eigen::Matrix<double, kNumArmJoints, kGravityParamDim> Y =
        Eigen::Matrix<double, kNumArmJoints, kGravityParamDim>::Zero();
    const Eigen::Vector3d g = info.gravity;

    for (int gidx = 0; gidx < kNumArmJoints; ++gidx) {
        const int body = info.link_body_ids[static_cast<size_t>(gidx)];
        const Eigen::Matrix3d R = body_rot(d, body);
        const Eigen::Vector3d p_g = body_pos(d, body);
        const int col0 = gidx * 4;

        for (int j = 0; j <= gidx; ++j) {
            const int jid = info.joint_ids[static_cast<size_t>(j)];
            const Eigen::Vector3d a_j = Eigen::Map<const Eigen::Vector3d>(d->xaxis + 3 * jid);
            const Eigen::Vector3d p_j = Eigen::Map<const Eigen::Vector3d>(d->xanchor + 3 * jid);
            const Eigen::Vector3d r = p_g - p_j;

            // 保持力矩 = a_j · [ r × (-g) ] 对质量；a_j · [ (R e_k) × (-g) ] 对一阶矩
            Y(j, col0 + 0) = a_j.dot(r.cross(-g));
            for (int k = 0; k < 3; ++k) {
                const Eigen::Vector3d Rk = R.col(k);
                Y(j, col0 + 1 + k) = a_j.dot(Rk.cross(-g));
            }
        }
    }
    return Y;
}

Eigen::Matrix<double, kNumArmJoints, kDynParamDim>
dynamics_regressor(const mjModel* m, const mjData* d, const DynamicsModelInfo& info,
                   const ArmVector& qd, const ArmVector& qacc)
{
    (void)m;
    Eigen::Matrix<double, kNumArmJoints, kDynParamDim> Y =
        Eigen::Matrix<double, kNumArmJoints, kDynParamDim>::Zero();
    const Eigen::Vector3d g = info.gravity;

    // 递归求 link1..link7 的角速度、角加速度与 body 原点加速度（基座 link0 固定）
    std::array<Eigen::Vector3d, kNumArmJoints> omega;
    std::array<Eigen::Vector3d, kNumArmJoints> alpha;
    std::array<Eigen::Vector3d, kNumArmJoints> a_origin;
    std::array<Eigen::Vector3d, kNumArmJoints> p_origin;
    std::array<Eigen::Matrix3d, kNumArmJoints> R_body;

    for (int k = 0; k < kNumArmJoints; ++k) {
        const int bid = info.link_body_ids[static_cast<size_t>(k)];
        const int jid = info.joint_ids[static_cast<size_t>(k)];
        R_body[static_cast<size_t>(k)] = body_rot(d, bid);
        p_origin[static_cast<size_t>(k)] = body_pos(d, bid);

        const Eigen::Vector3d a_axis = Eigen::Map<const Eigen::Vector3d>(d->xaxis + 3 * jid);
        Eigen::Vector3d w_p = Eigen::Vector3d::Zero();
        Eigen::Vector3d al_p = Eigen::Vector3d::Zero();
        Eigen::Vector3d a_p = Eigen::Vector3d::Zero();
        Eigen::Vector3d p_p = Eigen::Vector3d::Zero();
        if (k > 0) {
            w_p = omega[static_cast<size_t>(k - 1)];
            al_p = alpha[static_cast<size_t>(k - 1)];
            a_p = a_origin[static_cast<size_t>(k - 1)];
            p_p = p_origin[static_cast<size_t>(k - 1)];
        }
        omega[static_cast<size_t>(k)] = w_p + a_axis * qd[k];
        alpha[static_cast<size_t>(k)] = al_p + a_axis * qacc[k] + w_p.cross(a_axis * qd[k]);
        const Eigen::Vector3d r = p_origin[static_cast<size_t>(k)] - p_p;
        a_origin[static_cast<size_t>(k)] =
            a_p + al_p.cross(r) + w_p.cross(w_p.cross(r));
    }

    for (int gidx = 0; gidx < kNumArmJoints; ++gidx) {
        const int idx = (gidx < 6) ? gidx : 6;
        const Eigen::Matrix3d R = R_body[static_cast<size_t>(idx)];
        const Eigen::Vector3d p_o = p_origin[static_cast<size_t>(idx)];
        const Eigen::Vector3d w = omega[static_cast<size_t>(idx)];
        const Eigen::Vector3d al = alpha[static_cast<size_t>(idx)];
        const Eigen::Vector3d a = a_origin[static_cast<size_t>(idx)];
        const Eigen::Matrix3d B = skew(al) + skew(w) * skew(w);
        const int col0 = gidx * 10;

        for (int j = 0; j <= gidx; ++j) {
            const int jid = info.joint_ids[static_cast<size_t>(j)];
            const Eigen::Vector3d a_j = Eigen::Map<const Eigen::Vector3d>(d->xaxis + 3 * jid);
            const Eigen::Vector3d p_j = Eigen::Map<const Eigen::Vector3d>(d->xanchor + 3 * jid);
            const Eigen::Vector3d r = p_o - p_j;

            // 质量列
            const Eigen::Vector3d F_m = a - g;
            Y(j, col0 + 0) = a_j.dot(r.cross(F_m));

            // 一阶矩 h 三列（body 系）
            for (int k = 0; k < 3; ++k) {
                const Eigen::Vector3d Rk = R.col(k);
                const Eigen::Vector3d F_h = B * Rk;
                const Eigen::Vector3d N_h = Rk.cross(a - g);
                Y(j, col0 + 1 + k) = a_j.dot(r.cross(F_h) + N_h);
            }

            // 关于 body 原点的惯量 I_o 六列
            for (int k = 0; k < 6; ++k) {
                Eigen::Matrix<double, 6, 1> basis = Eigen::Matrix<double, 6, 1>::Zero();
                basis[k] = 1.0;
                const Eigen::Matrix3d E = sym6_to_mat(basis);
                const Eigen::Matrix3d Iw = R * E * R.transpose();
                const Eigen::Vector3d N = Iw * al + w.cross(Iw * w);
                Y(j, col0 + 4 + k) = a_j.dot(N);
            }
        }
    }

    // 电枢惯量（转子反射惯量）对角项：tau_armature,j = I_a,j * qdd_j
    for (int j = 0; j < kNumArmJoints; ++j) {
        Y(j, kRbdParamDim + j) = qacc[j];
    }
    return Y;
}

ArmVector friction_torque(const FrictionParams& p, const ArmVector& qd)
{
    ArmVector out = ArmVector::Zero();
    for (int i = 0; i < kNumArmJoints; ++i) {
        const double v = qd[i];
        double sgn = 0.0;
        if (v > 1e-9) {
            sgn = 1.0;
        } else if (v < -1e-9) {
            sgn = -1.0;
        }
        out[i] = p.fc[i] * sgn + p.fv[i] * v;
    }
    return out;
}

ArmVector friction_compensation(const FrictionParams& p, const ArmVector& qd)
{
    ArmVector out = ArmVector::Zero();
    constexpr double kSmooth = 0.02;
    for (int i = 0; i < kNumArmJoints; ++i) {
        out[i] = p.fc[i] * std::tanh(qd[i] / kSmooth) + p.fv[i] * qd[i];
    }
    return out;
}

GroupInertia link7_group_true_inertia(const mjModel* m, const mjData* d,
                                      const DynamicsModelInfo& info)
{
    GroupInertia out;
    const int ref = info.link_body_ids[6];
    const Eigen::Matrix3d R_ref = body_rot(d, ref);
    const Eigen::Vector3d p_ref = body_pos(d, ref);

    for (int bid : info.group7_bodies) {
        const double mass = m->body_mass[bid];
        const Eigen::Vector3d p_com_w = Eigen::Map<const Eigen::Vector3d>(d->xipos + 3 * bid);
        const Eigen::Matrix3d R_com_w =
            Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(d->ximat + 9 * bid);
        const Eigen::Vector3d inertia_diag =
            Eigen::Map<const Eigen::Vector3d>(m->body_inertia + 3 * bid);
        const Eigen::Matrix3d I_com_w =
            R_com_w * inertia_diag.asDiagonal().toDenseMatrix() * R_com_w.transpose();
        const Eigen::Vector3d p_rel = R_ref.transpose() * (p_com_w - p_ref);
        const Eigen::Matrix3d I_com_ref = R_ref.transpose() * I_com_w * R_ref;

        out.mass += mass;
        out.first_moment += mass * p_rel;
        out.inertia_origin += I_com_ref +
            mass * (p_rel.squaredNorm() * Eigen::Matrix3d::Identity() - p_rel * p_rel.transpose());
    }
    return out;
}

LeastSquaresResult solve_truncated_svd(const Eigen::MatrixXd& A, const Eigen::VectorXd& b,
                                       double rel_tol)
{
    LeastSquaresResult res;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd s = svd.singularValues();
    if (s.size() == 0 || s[0] <= 0.0) {
        res.x = Eigen::VectorXd::Zero(A.cols());
        return res;
    }
    res.s_max = s[0];
    int rank = 0;
    for (int i = 0; i < s.size(); ++i) {
        if (s[i] > rel_tol * s[0]) {
            ++rank;
        }
    }
    res.rank = rank;
    res.x = Eigen::VectorXd::Zero(A.cols());
    if (rank > 0) {
        const Eigen::VectorXd coeff =
            (svd.matrixU().leftCols(rank).transpose() * b).cwiseQuotient(s.head(rank));
        res.x = svd.matrixV().leftCols(rank) * coeff;
        res.condition = s[0] / s[rank - 1];
    }
    const Eigen::VectorXd residual = A * res.x - b;
    res.residual_rms = residual.norm() / std::sqrt(static_cast<double>(A.rows()));
    return res;
}

std::string json_num(double v, int prec)
{
    std::ostringstream oss;
    oss << std::setprecision(prec) << std::defaultfloat << v;
    return oss.str();
}

std::string json_eigen(const Eigen::VectorXd& v, int prec)
{
    std::ostringstream oss;
    oss << "[";
    for (int i = 0; i < v.size(); ++i) {
        oss << (i ? ", " : "") << json_num(v[i], prec);
    }
    oss << "]";
    return oss.str();
}

std::string json_eigen3(const Eigen::Vector3d& v, int prec)
{
    return json_eigen(Eigen::VectorXd(v), prec);
}

}  // namespace panda

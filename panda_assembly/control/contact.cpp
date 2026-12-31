#include "control/contact.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>

#include "control/kinematics.h"

namespace panda {
namespace {

constexpr double kPi = 3.14159265358979323846;

int plate_mocap_id(const mjModel* m)
{
    const int bid = mj_name2id(m, mjOBJ_BODY, "plate");
    if (bid < 0) return -1;
    return m->body_mocapid[bid];
}

}  // namespace

std::string ContactScenario::name() const
{
    switch (terrain) {
        case ContactTerrain::Flat: return "flat";
        case ContactTerrain::Slope: return "slope";
        case ContactTerrain::Undulation: return "undulation";
    }
    return "flat";
}

Eigen::Vector3d terrain_normal(const ContactScenario& sc)
{
    if (sc.terrain == ContactTerrain::Slope) {
        const double th = sc.slope_angle;
        return Eigen::Vector3d(0.0, -std::sin(th), std::cos(th));
    }
    return Eigen::Vector3d(0.0, 0.0, 1.0);
}

Eigen::Matrix3d terrain_tool_rotation(const ContactScenario& sc, const Eigen::Matrix3d& R_home)
{
    if (sc.terrain == ContactTerrain::Slope) {
        const double th = sc.slope_angle;
        Eigen::Matrix3d Rx;
        Rx << 1.0, 0.0, 0.0,
              0.0, std::cos(th), -std::sin(th),
              0.0, std::sin(th), std::cos(th);
        return Rx * R_home;
    }
    return R_home;
}

double terrain_contact_height(const ContactScenario& sc)
{
    const Eigen::Vector3d n = terrain_normal(sc);
    return kPlateTopZ + kTipSphereRadius / n.z();
}

void reset_plate_pose(const mjModel* m, mjData* d, const ContactScenario& sc)
{
    const int mid = plate_mocap_id(m);
    if (mid < 0) return;
    if (sc.terrain == ContactTerrain::Slope) {
        const double th = sc.slope_angle;
        const Eigen::Vector3d n_up(0.0, -std::sin(th), std::cos(th));
        const Eigen::Vector3d t_dir(0.0, std::cos(th), std::sin(th));
        const Eigen::Vector3d p0(kContactHomeX, 0.0, kPlateTopZ);
        const Eigen::Vector3d center = p0 + 0.02 * t_dir - 0.02 * n_up;
        d->mocap_pos[3 * mid + 0] = center.x();
        d->mocap_pos[3 * mid + 1] = center.y();
        d->mocap_pos[3 * mid + 2] = center.z();
        d->mocap_quat[4 * mid + 0] = std::cos(0.5 * th);
        d->mocap_quat[4 * mid + 1] = std::sin(0.5 * th);
        d->mocap_quat[4 * mid + 2] = 0.0;
        d->mocap_quat[4 * mid + 3] = 0.0;
    } else {
        // Flat / Undulation：水平平板，默认上表面 z = 0.30
        d->mocap_pos[3 * mid + 0] = 0.55;
        d->mocap_pos[3 * mid + 1] = 0.02;
        d->mocap_pos[3 * mid + 2] = kPlateTopZ - 0.02;
        d->mocap_quat[4 * mid + 0] = 1.0;
        d->mocap_quat[4 * mid + 1] = 0.0;
        d->mocap_quat[4 * mid + 2] = 0.0;
        d->mocap_quat[4 * mid + 3] = 0.0;
    }
}

void update_plate_for_undulation(const mjModel* m, mjData* d, const ContactScenario& sc,
                                 double y_nom)
{
    if (sc.terrain != ContactTerrain::Undulation) return;
    const int mid = plate_mocap_id(m);
    if (mid < 0) return;
    const double z = kPlateTopZ - 0.02 +
                     sc.undulation_amp * std::sin(2.0 * kPi * y_nom / sc.undulation_lambda);
    d->mocap_pos[3 * mid + 0] = 0.55;
    d->mocap_pos[3 * mid + 1] = 0.02;
    d->mocap_pos[3 * mid + 2] = z;
}

Eigen::Vector3d pin_contact_force_world(const mjModel* m, const mjData* d, int pin_geom_id)
{
    Eigen::Vector3d F = Eigen::Vector3d::Zero();
    for (int i = 0; i < d->ncon; ++i) {
        const mjContact& c = d->contact[i];
        if (c.geom1 != pin_geom_id && c.geom2 != pin_geom_id) continue;
        mjtNum cf[6] = {0, 0, 0, 0, 0, 0};
        mj_contactForce(m, d, i, cf);
        const Eigen::Matrix3d frame =
            Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(c.frame);
        // mj_contactForce 返回接触系下作用在 geom2 上的力
        Eigen::Vector3d fw = frame.transpose() * Eigen::Vector3d(cf[0], cf[1], cf[2]);
        if (c.geom2 != pin_geom_id) fw = -fw;  // pin 是 geom1 时取反，得到作用在 pin 上的力
        F += fw;
    }
    return F;
}

double contact_normal_force(const mjModel* m, const mjData* d, int pin_geom_id,
                            const Eigen::Vector3d& n_up, Eigen::Vector3d* force_world)
{
    const Eigen::Vector3d F = pin_contact_force_world(m, d, pin_geom_id);
    if (force_world) *force_world = F;
    return F.dot(n_up);
}

bool load_gravity_params_csv(const std::string& path,
                             Eigen::Matrix<double, kGravityParamDim, 1>& pi)
{
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::getline(in, line);
    std::stringstream ss(line);
    std::string tok;
    int idx = 0;
    while (std::getline(ss, tok, ',')) {
        if (idx >= kGravityParamDim) break;
        pi[idx++] = std::stod(tok);
    }
    return idx == kGravityParamDim;
}

bool load_friction_params_csv(const std::string& path, FrictionParams& fp)
{
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::getline(in, line);  // 表头
    int count = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> cols;
        while (std::getline(ss, tok, ',')) cols.push_back(tok);
        if (cols.size() < 3) continue;
        const int j = std::stoi(cols[0]) - 1;
        if (j < 0 || j >= kNumArmJoints) continue;
        fp.fc[static_cast<size_t>(j)] = std::stod(cols[1]);
        fp.fv[static_cast<size_t>(j)] = std::stod(cols[2]);
        ++count;
    }
    return count == kNumArmJoints;
}

bool load_dynamics_params_csv(const std::string& path,
                              Eigen::Matrix<double, kDynParamDim, 1>& pi)
{
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::getline(in, line);
    std::stringstream ss(line);
    std::string tok;
    int idx = 0;
    while (std::getline(ss, tok, ',')) {
        if (idx >= kDynParamDim) break;
        pi[idx++] = std::stod(tok);
    }
    return idx == kDynParamDim;
}

ArmVector gravity_hat(const mjModel* m, mjData* scratch, const DynamicsModelInfo& info,
                      const Eigen::Matrix<double, kGravityParamDim, 1>& pi_g, const ArmVector& q)
{
    for (int k = 0; k < kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        scratch->qpos[info.qpos_adr[i]] = q[i];
        scratch->qvel[info.dof_adr[i]] = 0.0;
    }
    mj_forward(m, scratch);
    return gravity_regressor(m, scratch, info) * pi_g;
}

ArmVector bias_hat(const mjModel* m, mjData* scratch, const DynamicsModelInfo& info,
                   const Eigen::Matrix<double, kDynParamDim, 1>& pi_dyn,
                   const FrictionParams& fp, const ArmVector& q, const ArmVector& qd)
{
    for (int k = 0; k < kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        scratch->qpos[info.qpos_adr[i]] = q[i];
        scratch->qvel[info.dof_adr[i]] = qd[i];
    }
    mj_forward(m, scratch);
    const ArmVector h_rbd =
        dynamics_regressor(m, scratch, info, qd, ArmVector::Zero()) * pi_dyn;
    return h_rbd + friction_compensation(fp, qd);
}

ArmVector solve_tool_ik(const mjModel* m, mjData* scratch,
                        const std::array<int, kNumArmJoints>& qpos_adr,
                        const std::array<int, kNumArmJoints>& dof_adr, int site_id,
                        const Eigen::Vector3d& p_des, const Eigen::Matrix3d& R_des,
                        const ArmVector& q_init, const ArmVector& q_min, const ArmVector& q_max,
                        int iterations, double damping)
{
    ArmVector q = q_init;
    const int nv = m->nv;
    std::vector<double> jacp(static_cast<size_t>(3 * nv), 0.0);
    std::vector<double> jacr(static_cast<size_t>(3 * nv), 0.0);
    for (int it = 0; it < iterations; ++it) {
        for (int k = 0; k < kNumArmJoints; ++k) {
            scratch->qpos[qpos_adr[static_cast<size_t>(k)]] = q[k];
        }
        mj_kinematics(m, scratch);
        mj_comPos(m, scratch);
        const Eigen::Vector3d p =
            Eigen::Map<const Eigen::Vector3d>(scratch->site_xpos + 3 * site_id);
        const Eigen::Matrix3d R =
            Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(scratch->site_xmat +
                                                                           9 * site_id);
        const PoseError err = pose_error(p_des, R_des, p, R);
        if (err.pos.norm() < 1e-7 && err.rot.norm() < 1e-6) break;
        mj_jacSite(m, scratch, jacp.data(), jacr.data(), site_id);
        Jacobian J = Jacobian::Zero();
        for (int k = 0; k < kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            const int dof = dof_adr[i];
            J(0, k) = jacp[static_cast<size_t>(0 * nv + dof)];
            J(1, k) = jacp[static_cast<size_t>(1 * nv + dof)];
            J(2, k) = jacp[static_cast<size_t>(2 * nv + dof)];
            J(3, k) = jacr[static_cast<size_t>(0 * nv + dof)];
            J(4, k) = jacr[static_cast<size_t>(1 * nv + dof)];
            J(5, k) = jacr[static_cast<size_t>(2 * nv + dof)];
        }
        Twist twist;
        twist.head<3>() = err.pos;
        twist.tail<3>() = err.rot;
        const Eigen::Matrix<double, 6, 6> A =
            J * J.transpose() + damping * damping * Eigen::Matrix<double, 6, 6>::Identity();
        const ArmVector dq = J.transpose() * A.ldlt().solve(twist);
        const double dn = dq.norm();
        const ArmVector step = (dn > 0.08) ? ArmVector(dq * (0.08 / dn)) : dq;
        q += step;
        for (int k = 0; k < kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            q[k] = std::clamp(q[k], q_min[i] + 0.005, q_max[i] - 0.005);
        }
    }
    return q;
}

TipTrajectorySample sample_tip_trajectory(double t, const Eigen::Vector3d& p_home,
                                          const ContactTrajectoryConfig& cfg)
{
    TipTrajectorySample out;
    const double z0 = p_home.z();
    double z = cfg.z_end;
    double vz = 0.0;
    if (cfg.t_desc2 <= cfg.t_desc1 + 1e-9) {
        if (t < cfg.t_desc1) {
            const double a = 0.5 * (1.0 - std::cos(kPi * t / cfg.t_desc1));
            z = z0 + (cfg.z_end - z0) * a;
            vz = (cfg.z_end - z0) * 0.5 * kPi / cfg.t_desc1 *
                 std::sin(kPi * t / cfg.t_desc1);
        }
    } else if (t < cfg.t_desc1) {
        const double a = 0.5 * (1.0 - std::cos(kPi * t / cfg.t_desc1));
        z = z0 + (cfg.z_mid - z0) * a;
        vz = (cfg.z_mid - z0) * 0.5 * kPi / cfg.t_desc1 * std::sin(kPi * t / cfg.t_desc1);
    } else if (t < cfg.t_desc2) {
        const double dur = cfg.t_desc2 - cfg.t_desc1;
        const double tt = t - cfg.t_desc1;
        const double a = 0.5 * (1.0 - std::cos(kPi * tt / dur));
        z = cfg.z_mid + (cfg.z_end - cfg.z_mid) * a;
        vz = (cfg.z_end - cfg.z_mid) * 0.5 * kPi / dur * std::sin(kPi * tt / dur);
    }

    double y = 0.0;
    double vy = 0.0;
    if (t >= cfg.t_y_start) {
        const double dy = cfg.speed * (t - cfg.t_y_start);
        if (dy < cfg.y_max) {
            y = dy;
            vy = cfg.speed;
        } else {
            y = cfg.y_max;
            vy = 0.0;
        }
    }
    out.p = Eigen::Vector3d(p_home.x(), y, z);
    out.v = Eigen::Vector3d(0.0, vy, vz);
    out.y_nom = y;
    return out;
}

}  // namespace panda

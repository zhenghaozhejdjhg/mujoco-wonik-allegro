#include "control/scenarios.h"

#include <algorithm>
#include <cmath>

#include "control/kinematics.h"

namespace panda {
namespace {

constexpr double kPi = 3.14159265358979323846;

ToolPose pose_at(PandaScene& scene, const ArmVector& q)
{
    scene.set_arm_q(q);
    return scene.tool_pose();
}

}  // namespace

void smoothstep(double tau, double& s, double& ds)
{
    tau = std::clamp(tau, 0.0, 1.0);
    s = tau * tau * (3.0 - 2.0 * tau);
    ds = 6.0 * tau * (1.0 - tau);
}

std::vector<Scenario> build_scenarios(PandaScene& scene)
{
    std::vector<Scenario> scenarios;

    const ArmVector q_home = scene.home_q;
    const ToolPose home = pose_at(scene, q_home);
    const Eigen::Vector3d p0 = home.p;
    const Eigen::Matrix3d R0 = home.R;

    // 1) 正常姿态：home 出发，水平圆 r = 0.08 m，4.0 s
    {
        const double r = 0.08;
        const double T = 4.0;
        const Eigen::Vector3d center = p0 - Eigen::Vector3d(r, 0.0, 0.0);
        Scenario sc;
        sc.name = "normal";
        sc.description = "正常姿态：home 出发水平圆 r=0.08 m，4.0 s";
        sc.duration = T;
        sc.q_start = q_home;
        sc.eval = [R0, center, r, T](double t, Eigen::Vector3d& p, Eigen::Vector3d& v,
                                     Eigen::Matrix3d& R, Eigen::Vector3d& w) {
            double s = 0.0, ds = 0.0;
            smoothstep(t / T, s, ds);
            const double phi = 2.0 * kPi * s;
            const double dphi = 2.0 * kPi * ds / T;
            p = center + r * Eigen::Vector3d(std::cos(phi), std::sin(phi), 0.0);
            v = r * dphi * Eigen::Vector3d(-std::sin(phi), std::cos(phi), 0.0);
            R = R0;
            w = Eigen::Vector3d::Zero();
        };
        scenarios.push_back(sc);
    }

    // 2) 逐渐伸直：沿 +x 平移 0.132 m（可达边界附近，归一化 sigma_min 从 0.81 降到约 0.054），4.0 s
    {
        const Eigen::Vector3d delta(0.132, 0.0, 0.0);
        const double T = 4.0;
        Scenario sc;
        sc.name = "stretch";
        sc.description = "逐渐伸直：沿 +x 0.132 m 逼近可达边界，4.0 s";
        sc.duration = T;
        sc.q_start = q_home;
        sc.eval = [p0, R0, delta, T](double t, Eigen::Vector3d& p, Eigen::Vector3d& v,
                                     Eigen::Matrix3d& R, Eigen::Vector3d& w) {
            double s = 0.0, ds = 0.0;
            smoothstep(t / T, s, ds);
            p = p0 + s * delta;
            v = delta * (ds / T);
            R = R0;
            w = Eigen::Vector3d::Zero();
        };
        scenarios.push_back(sc);
    }

    // 3) 接近关节限位：joint4 从 -0.35 rad 推向 -0.03 rad（超出 joint4 上限 -0.0698 rad），3.0 s
    {
        ArmVector q_start = q_home;
        q_start[3] = -0.35;
        ArmVector q_goal = q_home;
        q_goal[3] = -0.03;
        const ToolPose start = pose_at(scene, q_start);
        const ToolPose goal = pose_at(scene, q_goal);
        const Eigen::Vector3d rot_total = rotation_vector(goal.R * start.R.transpose());
        const Eigen::Vector3d dp = goal.p - start.p;
        const double T = 3.0;
        Scenario sc;
        sc.name = "near_limit";
        sc.description = "接近关节限位：joint4 由 -0.35 rad 推向限位外 -0.03 rad（上限 -0.0698），3.0 s";
        sc.duration = T;
        sc.q_start = q_start;
        sc.eval = [start, dp, rot_total, T](double t, Eigen::Vector3d& p, Eigen::Vector3d& v,
                                            Eigen::Matrix3d& R, Eigen::Vector3d& w) {
            double s = 0.0, ds = 0.0;
            smoothstep(t / T, s, ds);
            p = start.p + s * dp;
            v = dp * (ds / T);
            R = rotation_matrix_from_vector(s * rot_total) * start.R;
            w = rot_total * (ds / T);
        };
        scenarios.push_back(sc);
    }

    // 4) 短时不可达目标：1.0 s 推过可达边界（+x 0.145 m，残差约 4.6 mm / 1.3°）+ 0.6 s 保持 + 1.0 s 返回，共 2.6 s
    {
        const Eigen::Vector3d p_un = p0 + Eigen::Vector3d(0.145, 0.0, 0.0);
        const double T1 = 1.0;
        const double hold = 0.6;
        const double T2 = 1.0;
        Scenario sc;
        sc.name = "unreachable";
        sc.description = "短时不可达：推向可达边界外（+x 0.145 m）0.6 s 再返回，2.6 s";
        sc.duration = T1 + hold + T2;
        sc.q_start = q_home;
        sc.eval = [p0, R0, p_un, T1, hold, T2](double t, Eigen::Vector3d& p, Eigen::Vector3d& v,
                                               Eigen::Matrix3d& R, Eigen::Vector3d& w) {
            const Eigen::Vector3d dp = p_un - p0;
            if (t <= T1) {
                double s = 0.0, ds = 0.0;
                smoothstep(t / T1, s, ds);
                p = p0 + s * dp;
                v = dp * (ds / T1);
            } else if (t <= T1 + hold) {
                p = p_un;
                v = Eigen::Vector3d::Zero();
            } else {
                double s = 0.0, ds = 0.0;
                smoothstep((t - T1 - hold) / T2, s, ds);
                p = p_un - s * dp;
                v = -dp * (ds / T2);
            }
            R = R0;
            w = Eigen::Vector3d::Zero();
        };
        scenarios.push_back(sc);
    }

    scene.set_arm_q(q_home);  // 恢复 home 状态
    return scenarios;
}

}  // namespace panda

// 阶段四 · 恒力与柔顺接触公共工具：
//   - mocap 平板地形（水平 / 缓坡 / 小幅高度起伏）
//   - 销尖接触力测量（世界系合力与法向分量）
//   - 阶段三辨识参数加载与前馈（重力 g_hat、速度相关偏置 h_hat）
//   - 位置接口 IK 辅助与名义接触轨迹
#pragma once

#include <mujoco/mujoco.h>

#include <Eigen/Dense>

#include <array>
#include <string>

#include "control/dynamics.h"
#include "simulation/scene.h"

namespace panda {

constexpr double kPlateTopZ = 0.30;          // 平板默认上表面高度 m
constexpr double kTipSphereRadius = 0.005;   // 销尖球形接触头半径 m（球心位于 pin_tip site）
constexpr double kSlopeAngleRad = 0.0523598776;  // 缓坡 3°
constexpr double kUndulationAmp = 0.0015;    // 高度起伏幅值 1.5 mm
constexpr double kUndulationLambda = 0.02;   // 高度起伏波长 20 mm
constexpr double kContactHomeX = 0.5545;     // home 销尖 x（平板参考点）

enum class ContactTerrain { Flat, Slope, Undulation };

struct ContactScenario {
    ContactTerrain terrain = ContactTerrain::Flat;
    double slope_angle = kSlopeAngleRad;
    double undulation_amp = kUndulationAmp;
    double undulation_lambda = kUndulationLambda;

    std::string name() const;
};

// 平板表面法向（向上单位向量，基座系）
Eigen::Vector3d terrain_normal(const ContactScenario& sc);

// 工具期望姿态：缓坡时销轴与坡面法向对齐（R_x(theta) * R_home）
Eigen::Matrix3d terrain_tool_rotation(const ContactScenario& sc, const Eigen::Matrix3d& R_home);

// 平板上销尖 site 的名义接触高度（球心高度）
double terrain_contact_height(const ContactScenario& sc);

// 设置 mocap 平板初始位姿（每次 reset 后调用）
void reset_plate_pose(const mjModel* m, mjData* d, const ContactScenario& sc);

// 起伏地形：按名义切向坐标 y_nom 更新平板高度（其他地形无操作）
void update_plate_for_undulation(const mjModel* m, mjData* d, const ContactScenario& sc,
                                 double y_nom);

// 销尖接触合力（世界系，作用在 pin 上）
Eigen::Vector3d pin_contact_force_world(const mjModel* m, const mjData* d, int pin_geom_id);

// 接触力在法向 n_up 上的分量（向上为正）
double contact_normal_force(const mjModel* m, const mjData* d, int pin_geom_id,
                            const Eigen::Vector3d& n_up,
                            Eigen::Vector3d* force_world = nullptr);

// 阶段三辨识参数文件加载（runs/phase3/...）
bool load_gravity_params_csv(const std::string& path,
                             Eigen::Matrix<double, kGravityParamDim, 1>& pi);
bool load_friction_params_csv(const std::string& path, FrictionParams& fp);
bool load_dynamics_params_csv(const std::string& path,
                              Eigen::Matrix<double, kDynParamDim, 1>& pi);

// 重力前馈 g_hat(q)（位置接口导纳控制用）
ArmVector gravity_hat(const mjModel* m, mjData* scratch, const DynamicsModelInfo& info,
                      const Eigen::Matrix<double, kGravityParamDim, 1>& pi_g, const ArmVector& q);

// 速度相关偏置前馈 ĥ(q,qd) = C(q,qd)qd + g(q) + τ̂_f(qd)（力矩接口用）
// 刚体偏置来自辨识的 77 参数模型（qacc=0 回归），摩擦来自辨识库仑+黏性模型
ArmVector bias_hat(const mjModel* m, mjData* scratch, const DynamicsModelInfo& info,
                   const Eigen::Matrix<double, kDynParamDim, 1>& pi_dyn,
                   const FrictionParams& fp, const ArmVector& q, const ArmVector& qd);

// 位置接口 IK：给定目标销尖位姿，阻尼最小二乘迭代求关节角
ArmVector solve_tool_ik(const mjModel* m, mjData* scratch,
                        const std::array<int, kNumArmJoints>& qpos_adr,
                        const std::array<int, kNumArmJoints>& dof_adr, int site_id,
                        const Eigen::Vector3d& p_des, const Eigen::Matrix3d& R_des,
                        const ArmVector& q_init, const ArmVector& q_min, const ArmVector& q_max,
                        int iterations = 3, double damping = 0.05);

// 名义接触轨迹：分段余弦下降到 z_end，随后切向沿 +y 直线运动
struct ContactTrajectoryConfig {
    double z_end = 0.305;
    double z_mid = 0.335;
    double t_desc1 = 0.6;     // 第一段下降结束
    double t_desc2 = 1.8;     // 第二段下降结束（到达 z_end）；<= t_desc1 时按单段处理
    double t_y_start = 2.2;   // 切向运动开始
    double y_max = 0.04;      // 切向直线长度 m
    double speed = 0.01;      // 切向速度 m/s
};

struct TipTrajectorySample {
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    Eigen::Vector3d v = Eigen::Vector3d::Zero();
    double y_nom = 0.0;
};

TipTrajectorySample sample_tip_trajectory(double t, const Eigen::Vector3d& p_home,
                                          const ContactTrajectoryConfig& cfg);

}  // namespace panda

// Panda 仿真场景：加载 MJCF、按关节名建立七轴索引表、复位与基础步进。
#pragma once

#include <mujoco/mujoco.h>

#include <Eigen/Dense>

#include <array>
#include <string>
#include <vector>

namespace panda {

constexpr int kNumArmJoints = 7;
using ArmVector = Eigen::Matrix<double, kNumArmJoints, 1>;

struct ToolPose {
    Eigen::Vector3d p = Eigen::Vector3d::Zero();  // 销尖位置（基座系，m）
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();  // 销尖姿态（基座系）
};

class PandaScene {
public:
    PandaScene() = default;
    ~PandaScene();
    PandaScene(const PandaScene&) = delete;
    PandaScene& operator=(const PandaScene&) = delete;

    // 加载 panda_assembly/ 下的场景（默认 scenes/panda_pin.xml），失败抛 std::runtime_error
    void load(const std::string& scene_rel = "scenes/panda_pin.xml");

    // 复位到第 0 个关键帧（home），若无关键帧则回落零位
    void reset();

    ArmVector arm_q() const;
    ArmVector arm_qd() const;

    // 只做运动学/派生量刷新（不推进物理），供雅可比与构型检查使用；mj_forward 会更新 cdof 等
    void set_arm_q(const ArmVector& q);

    ToolPose tool_pose() const;

    void step(int n = 1);

    mjModel* model = nullptr;
    mjData* data = nullptr;

    // 七轴臂索引表（joint1~joint7 与对应执行器；夹爪不计入）
    std::array<int, kNumArmJoints> arm_joint_ids{};
    std::array<int, kNumArmJoints> arm_qpos_adr{};
    std::array<int, kNumArmJoints> arm_dof_adr{};
    std::array<int, kNumArmJoints> arm_ctrl_adr{};
    ArmVector arm_q_min = ArmVector::Zero();
    ArmVector arm_q_max = ArmVector::Zero();
    std::vector<int> gripper_ctrl_adr;

    int tool_site_id = -1;
    std::string tool_site_name;
    int home_key_id = -1;
    ArmVector home_q = ArmVector::Zero();
    std::vector<double> home_ctrl;

    double timestep = 0.0;        // 物理步长 s（场景中为 0.5 ms）
    double control_period = 0.0;  // 控制周期 s（文档规定 2 ms）
    int substeps = 0;             // 每控制周期的物理步数
};

}  // namespace panda

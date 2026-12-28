#include "simulation/scene.h"

#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>

namespace panda {
namespace {

// 七轴关节与执行器名称（与 configs/franka_panda_model.json 一致）；夹爪不计入七轴逆解
constexpr std::array<const char*, kNumArmJoints> kArmJointNames{
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"};
constexpr std::array<const char*, kNumArmJoints> kArmActuatorNames{
    "joint1_act", "joint2_act", "joint3_act", "joint4_act",
    "joint5_act", "joint6_act", "joint7_act"};
constexpr const char* kToolSiteName = "pin_tip";
constexpr const char* kHomeKeyName = "home";

// 控制周期 2 ms（与 configs/panda_pin_tool.json 的 physics.control_period_s 一致）
constexpr double kControlPeriod = 0.002;

}  // namespace

PandaScene::~PandaScene()
{
    if (data) {
        mj_deleteData(data);
    }
    if (model) {
        mj_deleteModel(model);
    }
}

void PandaScene::load(const std::string& scene_rel)
{
    const std::filesystem::path scene_path =
        std::filesystem::path(PANDA_ASSEMBLY_ROOT) / scene_rel;

    char error[1000] = "Could not load model";
    model = mj_loadXML(scene_path.string().c_str(), nullptr, error, sizeof(error));
    if (!model) {
        throw std::runtime_error("加载场景失败 [" + scene_path.string() + "]: " + error);
    }
    data = mj_makeData(model);

    std::set<int> arm_ctrl_set;
    for (int k = 0; k < kNumArmJoints; ++k) {
        const int jid = mj_name2id(model, mjOBJ_JOINT, kArmJointNames[k]);
        const int aid = mj_name2id(model, mjOBJ_ACTUATOR, kArmActuatorNames[k]);
        if (jid < 0 || aid < 0) {
            throw std::runtime_error(std::string("模型缺少关节/执行器: ") +
                                     kArmJointNames[k] + " / " + kArmActuatorNames[k]);
        }
        arm_joint_ids[k] = jid;
        arm_qpos_adr[k] = static_cast<int>(model->jnt_qposadr[jid]);
        arm_dof_adr[k] = static_cast<int>(model->jnt_dofadr[jid]);
        arm_ctrl_adr[k] = aid;
        arm_q_min[k] = model->jnt_range[2 * jid + 0];
        arm_q_max[k] = model->jnt_range[2 * jid + 1];
        arm_ctrl_set.insert(aid);
    }

    tool_site_name = kToolSiteName;
    tool_site_id = mj_name2id(model, mjOBJ_SITE, kToolSiteName);
    if (tool_site_id < 0) {
        throw std::runtime_error(std::string("场景中找不到工具 site: ") + kToolSiteName);
    }

    home_key_id = mj_name2id(model, mjOBJ_KEY, kHomeKeyName);
    if (home_key_id < 0 && model->nkey > 0) {
        home_key_id = 0;
    }
    if (home_key_id >= 0) {
        for (int k = 0; k < kNumArmJoints; ++k) {
            home_q[k] = model->key_qpos[home_key_id * model->nq + arm_qpos_adr[k]];
        }
        home_ctrl.resize(static_cast<size_t>(model->nu));
        for (int i = 0; i < model->nu; ++i) {
            home_ctrl[static_cast<size_t>(i)] = model->key_ctrl[home_key_id * model->nu + i];
        }
    } else {
        home_ctrl.assign(static_cast<size_t>(model->nu), 0.0);
    }

    for (int i = 0; i < model->nu; ++i) {
        if (arm_ctrl_set.find(i) == arm_ctrl_set.end()) {
            gripper_ctrl_adr.push_back(i);
        }
    }

    timestep = model->opt.timestep;
    control_period = kControlPeriod;
    substeps = static_cast<int>(std::lround(control_period / timestep));
    if (substeps < 1 || std::abs(substeps * timestep - control_period) > 1e-9) {
        throw std::runtime_error("物理步长与控制周期不整除，请检查场景 option.timestep");
    }

    reset();
}

void PandaScene::reset()
{
    if (home_key_id >= 0) {
        mj_resetDataKeyframe(model, data, home_key_id);
    } else {
        mj_resetData(model, data);
    }
    mj_forward(model, data);
}

ArmVector PandaScene::arm_q() const
{
    ArmVector q;
    for (int k = 0; k < kNumArmJoints; ++k) {
        q[k] = data->qpos[arm_qpos_adr[k]];
    }
    return q;
}

ArmVector PandaScene::arm_qd() const
{
    ArmVector qd;
    for (int k = 0; k < kNumArmJoints; ++k) {
        qd[k] = data->qvel[arm_dof_adr[k]];
    }
    return qd;
}

void PandaScene::set_arm_q(const ArmVector& q)
{
    for (int k = 0; k < kNumArmJoints; ++k) {
        data->qpos[arm_qpos_adr[k]] = q[k];
    }
    // 必须用 mj_forward：mj_jacSite 依赖 mj_comPos 计算的 cdof，仅 mj_kinematics 不够
    mj_forward(model, data);
}

ToolPose PandaScene::tool_pose() const
{
    ToolPose pose;
    const double* p = data->site_xpos + 3 * tool_site_id;
    pose.p = Eigen::Vector3d(p[0], p[1], p[2]);

    // MuJoCo 的 xmat 为行主序 3x3
    const double* m = data->site_xmat + 9 * tool_site_id;
    pose.R = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(m);
    return pose;
}

void PandaScene::step(int n)
{
    for (int i = 0; i < n; ++i) {
        mj_step(model, data);
    }
}

}  // namespace panda

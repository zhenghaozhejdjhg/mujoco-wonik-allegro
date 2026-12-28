// 阶段一 · 最小仿真循环：加载无工装 Panda + 固定销场景 → 复位 → 步进 → 读取状态。
//
// 运行：
//     build\bin\panda_sim_smoke.exe
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/console.h"
#include "simulation/scene.h"

namespace {

template <typename Derived>
std::string fmt_vec(const Eigen::MatrixBase<Derived>& v, int prec = 4)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v.transpose();
    return oss.str();
}

std::string fmt_vec(const std::vector<int>& v)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        oss << (i ? ", " : "") << v[i];
    }
    oss << "]";
    return oss.str();
}

}  // namespace

int main()
{
    init_console_utf8();

    panda::PandaScene scene;
    try {
        scene.load();
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }

    const mjModel* m = scene.model;
    mjData* d = scene.data;

    std::cout << "== 阶段一 · 最小仿真循环（无工装 + 法兰固定销 10 mm）==\n";
    std::cout << "场景: PandaScene  nq=" << m->nq << " nv=" << m->nv << " nu=" << m->nu
              << " nbody=" << m->nbody << " ngeom=" << m->ngeom << "\n";
    std::cout << std::fixed << std::setprecision(2)
              << "物理步长: " << scene.timestep * 1000.0 << " ms  控制周期: "
              << scene.control_period * 1000.0 << " ms  每周期物理步: " << scene.substeps << "\n";

    std::cout << "\n-- 七轴关节映射 --\n";
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const int jid = scene.arm_joint_ids[static_cast<size_t>(k)];
        const int aid = scene.arm_ctrl_adr[static_cast<size_t>(k)];
        std::cout << "  Q(" << k << ") " << std::left << std::setw(7)
                  << mj_id2name(m, mjOBJ_JOINT, jid)
                  << " qpos_adr=" << scene.arm_qpos_adr[static_cast<size_t>(k)]
                  << " dof_adr=" << scene.arm_dof_adr[static_cast<size_t>(k)]
                  << " actuator=" << std::left << std::setw(12)
                  << mj_id2name(m, mjOBJ_ACTUATOR, aid)
                  << std::fixed << std::setprecision(4)
                  << " range=[" << scene.arm_q_min[k] << ", " << scene.arm_q_max[k] << "]\n";
    }

    std::cout << "夹爪执行器索引: " << fmt_vec(scene.gripper_ctrl_adr) << "（保持 home 张开值 [";
    for (size_t i = 0; i < scene.gripper_ctrl_adr.size(); ++i) {
        std::cout << (i ? ", " : "")
                  << std::fixed << std::setprecision(3)
                  << scene.home_ctrl[static_cast<size_t>(scene.gripper_ctrl_adr[i])];
    }
    std::cout << "]）\n";

    std::cout << "\n-- 工具/销检查 --\n";
    const int pin_body_id = mj_name2id(m, mjOBJ_BODY, "pin");
    const int pin_geom_id = mj_name2id(m, mjOBJ_GEOM, "pin_geom");
    if (pin_body_id < 0 || pin_geom_id < 0) {
        std::cerr << "[error] 场景中缺少 pin 体或 pin_geom 几何\n";
        return 1;
    }
    std::cout << "工具 site: " << scene.tool_site_name << " (id=" << scene.tool_site_id << ")\n";
    std::cout << "销几何: type=" << m->geom_type[pin_geom_id] << std::fixed << std::setprecision(4)
              << " size=[" << m->geom_size[3 * pin_geom_id + 0] << ", "
              << m->geom_size[3 * pin_geom_id + 1] << "]"
              << " pos=[" << m->geom_pos[3 * pin_geom_id + 0] << ", "
              << m->geom_pos[3 * pin_geom_id + 1] << ", "
              << m->geom_pos[3 * pin_geom_id + 2] << "]\n";
    std::cout << std::setprecision(6) << "销质量: " << m->body_mass[pin_body_id]
              << " kg  惯量: [" << std::setprecision(12)
              << m->body_inertia[3 * pin_body_id + 0] << ", "
              << m->body_inertia[3 * pin_body_id + 1] << ", "
              << m->body_inertia[3 * pin_body_id + 2] << "]\n";

    std::cout << "\n-- home 状态 --\n";
    const panda::ToolPose pose0 = scene.tool_pose();
    std::cout << "home q (rad): " << fmt_vec(scene.arm_q()) << "\n";
    std::cout << "销尖工具系位置: " << fmt_vec(pose0.p) << "  工具轴 +z: " << fmt_vec(pose0.R.col(2))
              << "  接触数: " << d->ncon << "\n";

    std::cout << "\n-- 步进 0.5 s（位置伺服保持 home 指令）--\n";
    scene.step(1000);
    const panda::ToolPose pose1 = scene.tool_pose();
    const double q_drift = (scene.arm_q() - scene.home_q).cwiseAbs().maxCoeff();
    const double tip_drift_mm = (pose1.p - pose0.p).norm() * 1000.0;
    bool finite = true;
    for (int i = 0; i < m->nq && finite; ++i) {
        finite = std::isfinite(d->qpos[i]);
    }
    for (int i = 0; i < m->nv && finite; ++i) {
        finite = std::isfinite(d->qvel[i]);
    }

    std::cout << std::fixed << std::setprecision(3) << "仿真时间: " << d->time
              << " s  接触数: " << d->ncon << "  状态有限: " << (finite ? "True" : "False") << "\n";
    std::cout << std::fixed << std::setprecision(4) << "关节最大偏移: " << q_drift
              << " rad  销尖偏移: " << std::setprecision(2) << tip_drift_mm
              << " mm（位置伺服无重力补偿的静差）\n";
    std::cout << std::setprecision(4) << "销尖当前位置: " << fmt_vec(pose1.p) << "\n";

    const bool ok = finite && d->ncon == 0 && tip_drift_mm < 20.0;
    std::cout << (ok ? "\n[PASS] 最小仿真循环正常\n" : "\n[FAIL] 最小仿真循环异常\n");
    return ok ? 0 : 1;
}

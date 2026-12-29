// 阶段三 · 重力与负载辨识。
//
// 流程：
//   1) 在位置控制场景（带真实关节摩擦）下，对多个姿态双向接近并稳定，
//      记录保持力矩 tau+ / tau-，取平均抵消静摩擦，得到近似重力保持力矩；
//   2) 用 7 组刚体（link1..link6 + link7 工具组）的重力回归矩阵做截断 SVD 最小二乘，
//      辨识 28 个重力参数（每组质量 + 一阶矩），其中 link7 组即工具/负载合成参数；
//   3) 在留出姿态上比较预测重力力矩与仿真真实重力力矩（qfrc_bias, qd=0）。
//
// 真实参数与辨识参数分开保存：
//   runs/phase3/true_params.json                     （仿真真实参数）
//   runs/phase3/identify_gravity/gravity_params.csv  （控制器估计参数，28 个）
//
// 运行：build\bin\panda_identify_gravity.exe
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/console.h"
#include "control/dynamics.h"
#include "simulation/scene.h"

namespace {

using panda::ArmVector;
using panda::DynamicsModelInfo;

constexpr int kNumTrainPoses = 36;
constexpr int kNumHeldoutPoses = 12;
constexpr int kNumPayloadPoses = 24;
constexpr double kMarginRad = 0.15;
constexpr double kApproachOffsetRad = 0.02;
constexpr double kSettleQd = 1.0e-4;
constexpr int kMaxSettleSteps = 3000;  // 1.5 s
constexpr int kStableChecks = 5;

struct HoldSample {
    ArmVector q_avg = ArmVector::Zero();
    ArmVector tau_plus = ArmVector::Zero();
    ArmVector tau_minus = ArmVector::Zero();
    ArmVector tau_avg = ArmVector::Zero();
    ArmVector half_width = ArmVector::Zero();
    bool ok = false;
};

std::string fix(double v, int prec)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

// 判断目标姿态是否安全（远离限位、无接触、重力矩在电机能力内）
bool pose_is_safe(panda::PandaScene& scene, const ArmVector& q)
{
    const mjModel* m = scene.model;
    mjData* d = scene.data;
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        if (q[i] < scene.arm_q_min[i] + kMarginRad || q[i] > scene.arm_q_max[i] - kMarginRad) {
            return false;
        }
        d->qpos[scene.arm_qpos_adr[i]] = q[i];
    }
    mj_forward(m, d);
    if (d->ncon != 0) {
        return false;
    }
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        const int aid = scene.arm_ctrl_adr[i];
        const double lim = m->actuator_forcerange[2 * aid + 1];
        if (std::abs(d->qfrc_bias[scene.arm_dof_adr[i]]) > 0.7 * lim) {
            return false;
        }
    }
    return true;
}

std::vector<ArmVector> generate_poses(panda::PandaScene& scene, int count, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::vector<ArmVector> poses;
    int attempts = 0;
    while (static_cast<int>(poses.size()) < count && attempts < 20000) {
        ++attempts;
        ArmVector q;
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            std::uniform_real_distribution<double> dist(scene.arm_q_min[i] + kMarginRad,
                                                        scene.arm_q_max[i] - kMarginRad);
            q[i] = dist(rng);
        }
        if (pose_is_safe(scene, q)) {
            poses.push_back(q);
        }
    }
    if (static_cast<int>(poses.size()) < count) {
        throw std::runtime_error("安全姿态采样不足");
    }
    return poses;
}

// 位置控制下双向接近并稳定，返回双向平均保持力矩
HoldSample sample_hold(panda::PandaScene& scene, const ArmVector& q_target)
{
    HoldSample out;
    const mjModel* m = scene.model;
    mjData* d = scene.data;

    for (int dir_idx = 0; dir_idx < 2; ++dir_idx) {
        const double dir = (dir_idx == 0) ? 1.0 : -1.0;
        scene.reset();  // home + qvel=0
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            const double q0 = std::clamp(q_target[i] + dir * kApproachOffsetRad,
                                         scene.arm_q_min[i] + 1e-4,
                                         scene.arm_q_max[i] - 1e-4);
            d->qpos[scene.arm_qpos_adr[i]] = q0;
            d->qvel[scene.arm_dof_adr[i]] = 0.0;
            d->ctrl[scene.arm_ctrl_adr[i]] = q_target[i];
        }
        mj_forward(m, d);

        bool settled = false;
        int stable = 0;
        for (int step = 0; step < kMaxSettleSteps; ++step) {
            scene.step(1);
            if (step % 10 == 9) {
                if (scene.arm_qd().cwiseAbs().maxCoeff() < kSettleQd) {
                    if (++stable >= kStableChecks) {
                        settled = true;
                        break;
                    }
                } else {
                    stable = 0;
                }
            }
        }
        if (!settled) {
            return out;
        }
        mj_forward(m, d);
        if (d->ncon != 0) {
            return out;
        }
        ArmVector q = scene.arm_q();
        ArmVector tau;
        for (int k = 0; k < panda::kNumArmJoints; ++k) {
            const size_t i = static_cast<size_t>(k);
            tau[i] = d->qfrc_actuator[scene.arm_dof_adr[i]];
        }
        if (dir_idx == 0) {
            out.q_avg = q;
            out.tau_plus = tau;
        } else {
            out.q_avg = 0.5 * (out.q_avg + q);
            out.tau_minus = tau;
        }
    }

    out.tau_avg = 0.5 * (out.tau_plus + out.tau_minus);
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        out.half_width[k] = 0.5 * std::abs(out.tau_plus[k] - out.tau_minus[k]);
    }
    out.ok = true;
    return out;
}

struct PoseDataset {
    std::vector<ArmVector> q;
    std::vector<ArmVector> tau_avg;
    std::vector<ArmVector> tau_plus;
    std::vector<ArmVector> tau_minus;
    std::vector<ArmVector> half_width;
};

PoseDataset collect_dataset(panda::PandaScene& scene, int count, uint32_t seed)
{
    PoseDataset ds;
    int attempts = 0;
    while (static_cast<int>(ds.q.size()) < count && attempts < 200) {
        ++attempts;
        const std::vector<ArmVector> candidates = generate_poses(scene, count, seed + attempts * 97u);
        for (const ArmVector& q_target : candidates) {
            if (static_cast<int>(ds.q.size()) >= count) break;
            HoldSample s = sample_hold(scene, q_target);
            if (!s.ok) continue;
            ds.q.push_back(s.q_avg);
            ds.tau_avg.push_back(s.tau_avg);
            ds.tau_plus.push_back(s.tau_plus);
            ds.tau_minus.push_back(s.tau_minus);
            ds.half_width.push_back(s.half_width);
        }
    }
    if (static_cast<int>(ds.q.size()) < count) {
        throw std::runtime_error("有效保持采样姿态不足");
    }
    return ds;
}

Eigen::Matrix<double, panda::kNumArmJoints, panda::kGravityParamDim>
regressor_at(panda::PandaScene& scene, mjData* scratch, const DynamicsModelInfo& info,
             const ArmVector& q)
{
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        scratch->qpos[scene.arm_qpos_adr[i]] = q[i];
        scratch->qvel[scene.arm_dof_adr[i]] = 0.0;
    }
    mj_forward(scene.model, scratch);
    return panda::gravity_regressor(scene.model, scratch, info);
}

// 单个负载刚体（pin）的重力回归矩阵：7×4，参数 [m, hx, hy, hz] 在 pin 体坐标系
Eigen::Matrix<double, panda::kNumArmJoints, 4>
pin_regressor_at(panda::PandaScene& scene, mjData* scratch, const DynamicsModelInfo& info,
                 int pin_body_id, const ArmVector& q)
{
    for (int k = 0; k < panda::kNumArmJoints; ++k) {
        const size_t i = static_cast<size_t>(k);
        scratch->qpos[scene.arm_qpos_adr[i]] = q[i];
        scratch->qvel[scene.arm_dof_adr[i]] = 0.0;
    }
    mj_forward(scene.model, scratch);
    const Eigen::Matrix3d R_pin =
        Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(scratch->xmat + 9 * pin_body_id);
    const Eigen::Vector3d p_pin = Eigen::Map<const Eigen::Vector3d>(scratch->xpos + 3 * pin_body_id);
    Eigen::Matrix<double, panda::kNumArmJoints, 4> Y =
        Eigen::Matrix<double, panda::kNumArmJoints, 4>::Zero();
    for (int j = 0; j < panda::kNumArmJoints; ++j) {
        const int jid = info.joint_ids[static_cast<size_t>(j)];
        const Eigen::Vector3d a_j = Eigen::Map<const Eigen::Vector3d>(scratch->xaxis + 3 * jid);
        const Eigen::Vector3d p_j = Eigen::Map<const Eigen::Vector3d>(scratch->xanchor + 3 * jid);
        const Eigen::Vector3d r = p_pin - p_j;
        Y(j, 0) = a_j.dot(r.cross(-info.gravity));
        for (int k = 0; k < 3; ++k) {
            Y(j, 1 + k) = a_j.dot(R_pin.col(k).cross(-info.gravity));
        }
    }
    return Y;
}

void write_true_params(const std::filesystem::path& path, panda::PandaScene& true_scene,
                       const DynamicsModelInfo& info, const Eigen::Matrix<double, 28, 1>& pi_g,
                       const panda::GroupInertia& tool)
{
    const mjModel* m = true_scene.model;
    std::ofstream js(path);
    js << "{\n";
    js << "  \"note\": \"simulation true dynamics parameters (evaluation only; kept separate from identified params)\",\n";
    js << "  \"source_scene\": \"scenes/panda_pin_torque.xml\",\n";
    js << "  \"joint_frictionloss_nm\": " << panda::json_eigen([&] {
        Eigen::VectorXd v(7);
        for (int k = 0; k < 7; ++k) v[k] = m->dof_frictionloss[info.dof_adr[k]];
        return v;
    }()) << ",\n";
    js << "  \"joint_damping_nms_rad\": " << panda::json_eigen([&] {
        Eigen::VectorXd v(7);
        for (int k = 0; k < 7; ++k) v[k] = m->dof_damping[info.dof_adr[k]];
        return v;
    }()) << ",\n";
    js << "  \"joint_armature_kgm2\": " << panda::json_eigen([&] {
        Eigen::VectorXd v(7);
        for (int k = 0; k < 7; ++k) v[k] = m->dof_armature[info.dof_adr[k]];
        return v;
    }()) << ",\n";
    js << "  \"gravity_params_28\": " << panda::json_eigen(pi_g) << ",\n";
    js << "  \"gravity_param_layout\": \"7 groups (link1..link6, link7+hand+fingers+pin) x [m, hx, hy, hz], h in link frame\",\n";
    js << "  \"tool_load_link7_group\": {\n";
    js << "    \"mass_kg\": " << panda::json_num(tool.mass) << ",\n";
    js << "    \"first_moment_link7_kgm\": " << panda::json_eigen3(tool.first_moment) << ",\n";
    js << "    \"com_link7_m\": " << panda::json_eigen3(tool.mass > 0 ? Eigen::Vector3d(tool.first_moment / tool.mass) : Eigen::Vector3d::Zero()) << ",\n";
    js << "    \"inertia_origin_link7_6\": " << panda::json_eigen([&] {
        Eigen::Matrix<double, 6, 1> v;
        v << tool.inertia_origin(0, 0), tool.inertia_origin(1, 1), tool.inertia_origin(2, 2),
            tool.inertia_origin(0, 1), tool.inertia_origin(0, 2), tool.inertia_origin(1, 2);
        return v;
    }()) << "\n";
    js << "  },\n";
    const int pin_id = mj_name2id(m, mjOBJ_BODY, "pin");
    if (pin_id >= 0) {
        js << "  \"payload_pin\": {\n";
        js << "    \"mass_kg\": " << panda::json_num(m->body_mass[pin_id]) << ",\n";
        js << "    \"com_pin_m\": " << panda::json_eigen3(Eigen::Vector3d(m->body_ipos[3 * pin_id + 0],
                                                                            m->body_ipos[3 * pin_id + 1],
                                                                            m->body_ipos[3 * pin_id + 2]))
           << "\n  },\n";
    }
    js << "  \"joint_torque_limits_nm\": [87, 87, 87, 87, 12, 12, 12]\n";
    js << "}\n";
}

}  // namespace

int main()
{
    init_console_utf8();
    try {
        const std::filesystem::path pkg_root(PANDA_ASSEMBLY_ROOT);
        const std::filesystem::path run_dir = pkg_root / "runs" / "phase3" / "identify_gravity";
        const std::filesystem::path phase3_dir = pkg_root / "runs" / "phase3";
        std::filesystem::create_directories(run_dir);

        // 位置控制采样场景（含真实摩擦）
        panda::PandaScene pos_scene;
        pos_scene.load("scenes/panda_pin_pos_fric.xml");
        const mjModel* m_pos = pos_scene.model;
        const DynamicsModelInfo info = panda::make_dynamics_model_info(m_pos);
        mjData* scratch = mj_makeData(m_pos);
        mj_resetDataKeyframe(m_pos, scratch, 0);

        std::cout << "== 阶段三 · 重力与负载辨识 ==\n";
        std::cout << "采样场景: scenes/panda_pin_pos_fric.xml（位置控制，含真实关节摩擦）\n";
        std::cout << "训练姿态 " << kNumTrainPoses << " 个（双向接近取平均），留出姿态 "
                  << kNumHeldoutPoses << " 个\n";

        // ---- 训练采样 ----
        const PoseDataset train = collect_dataset(pos_scene, kNumTrainPoses, 20261229u);
        const PoseDataset held = collect_dataset(pos_scene, kNumHeldoutPoses, 987654321u);

        // 采样 CSV（长表：pose, joint, q, tau+, tau-, tau_avg, half_width）
        {
            std::ofstream out(run_dir / "samples.csv");
            out << "pose_id,joint,q_rad,tau_plus_nm,tau_minus_nm,tau_avg_nm,half_width_nm\n";
            out << std::fixed << std::setprecision(8);
            for (size_t p = 0; p < train.q.size(); ++p) {
                for (int j = 0; j < panda::kNumArmJoints; ++j) {
                    out << p << "," << (j + 1) << "," << train.q[p][j] << ","
                        << train.tau_plus[p][j] << "," << train.tau_minus[p][j] << ","
                        << train.tau_avg[p][j] << "," << train.half_width[p][j] << "\n";
                }
            }
        }

        // ---- 组装回归矩阵并求解 ----
        const int n_train = static_cast<int>(train.q.size());
        Eigen::MatrixXd A(n_train * panda::kNumArmJoints, panda::kGravityParamDim);
        Eigen::VectorXd b(n_train * panda::kNumArmJoints);
        for (int p = 0; p < n_train; ++p) {
            const auto Y = regressor_at(pos_scene, scratch, info, train.q[static_cast<size_t>(p)]);
            for (int j = 0; j < panda::kNumArmJoints; ++j) {
                const int row = p * panda::kNumArmJoints + j;
                A.row(row) = Y.row(j);
                b[row] = train.tau_avg[static_cast<size_t>(p)][j];
            }
        }
        const panda::LeastSquaresResult ls = panda::solve_truncated_svd(A, b, 1e-6);
        const Eigen::Matrix<double, panda::kGravityParamDim, 1> pi_hat = ls.x;

        // 保存辨识参数（纯参数 CSV，供后续指令加载）
        {
            std::ofstream out(run_dir / "gravity_params.csv");
            out << std::setprecision(12);
            for (int i = 0; i < panda::kGravityParamDim; ++i) {
                out << (i ? "," : "") << pi_hat[i];
            }
            out << "\n";
        }

        // ---- 留出姿态验证（真实重力力矩来自仿真 qfrc_bias, qd=0）----
        panda::PandaScene true_scene;
        true_scene.load("scenes/panda_pin_torque.xml");
        const mjModel* m_true = true_scene.model;
        mjData* d_true = true_scene.data;
        const DynamicsModelInfo info_true = panda::make_dynamics_model_info(m_true);

        struct ValRow {
            int pose;
            int joint;
            double q;
            double tau_true;
            double tau_pred;
        };
        std::vector<ValRow> val_rows;
        double sum_sq = 0.0, max_abs = 0.0;
        std::array<double, panda::kNumArmJoints> joint_sq{};
        std::array<double, panda::kNumArmJoints> joint_max{};
        std::array<int, panda::kNumArmJoints> joint_cnt{};

        for (int p = 0; p < static_cast<int>(held.q.size()); ++p) {
            const ArmVector& q = held.q[static_cast<size_t>(p)];
            for (int k = 0; k < panda::kNumArmJoints; ++k) {
                const size_t i = static_cast<size_t>(k);
                d_true->qpos[true_scene.arm_qpos_adr[i]] = q[i];
                d_true->qvel[true_scene.arm_dof_adr[i]] = 0.0;
            }
            mj_forward(m_true, d_true);
            const auto Y = regressor_at(pos_scene, scratch, info, q);
            const Eigen::Matrix<double, panda::kNumArmJoints, 1> pred = Y * pi_hat;
            for (int k = 0; k < panda::kNumArmJoints; ++k) {
                const size_t i = static_cast<size_t>(k);
                const double tau_true = d_true->qfrc_bias[true_scene.arm_dof_adr[i]];
                const double err = pred[k] - tau_true;
                val_rows.push_back({p, k + 1, q[i], tau_true, pred[k]});
                sum_sq += err * err;
                max_abs = std::max(max_abs, std::abs(err));
                joint_sq[i] += err * err;
                joint_max[i] = std::max(joint_max[i], std::abs(err));
                joint_cnt[i] += 1;
            }
        }
        const double held_rms =
            std::sqrt(sum_sq / static_cast<double>(val_rows.size()));

        {
            std::ofstream out(run_dir / "heldout_validation.csv");
            out << "pose_id,joint,q_rad,tau_true_nm,tau_pred_nm,err_nm\n";
            out << std::fixed << std::setprecision(8);
            for (const ValRow& r : val_rows) {
                out << r.pose << "," << r.joint << "," << r.q << "," << r.tau_true << ","
                    << r.tau_pred << "," << (r.tau_pred - r.tau_true) << "\n";
            }
        }

        // ---- 负载（pin）辨识：有 pin / 无 pin 两次采样做差分，分离工具负载 ----
        panda::PandaScene nopin_scene;
        nopin_scene.load("scenes/panda_nopin_pos_fric.xml");
        const int pin_body_id = mj_name2id(m_pos, mjOBJ_BODY, "pin");
        if (pin_body_id < 0) {
            throw std::runtime_error("模型中找不到 pin 刚体");
        }

        std::vector<ArmVector> payload_q;
        std::vector<ArmVector> payload_tau_pin, payload_tau_nopin, payload_delta;
        std::vector<Eigen::Matrix<double, panda::kNumArmJoints, 4>> payload_Y;
        for (int attempt = 0; attempt < 20 && static_cast<int>(payload_q.size()) < kNumPayloadPoses; ++attempt) {
            const auto candidates = generate_poses(pos_scene, kNumPayloadPoses, 555123u + attempt * 131u);
            for (const ArmVector& q_target : candidates) {
                if (static_cast<int>(payload_q.size()) >= kNumPayloadPoses) break;
                const HoldSample s_pin = sample_hold(pos_scene, q_target);
                if (!s_pin.ok) continue;
                const HoldSample s_no = sample_hold(nopin_scene, q_target);
                if (!s_no.ok) continue;
                const ArmVector q_use = 0.5 * (s_pin.q_avg + s_no.q_avg);
                payload_q.push_back(q_use);
                payload_tau_pin.push_back(s_pin.tau_avg);
                payload_tau_nopin.push_back(s_no.tau_avg);
                payload_delta.push_back(s_pin.tau_avg - s_no.tau_avg);
                payload_Y.push_back(pin_regressor_at(pos_scene, scratch, info, pin_body_id, q_use));
            }
        }
        if (static_cast<int>(payload_q.size()) < 4) {
            throw std::runtime_error("有效负载差分采样姿态不足");
        }

        const int n_payload = static_cast<int>(payload_q.size());
        Eigen::MatrixXd A_pin(n_payload * panda::kNumArmJoints, 4);
        Eigen::VectorXd b_pin(n_payload * panda::kNumArmJoints);
        for (int p = 0; p < n_payload; ++p) {
            for (int j = 0; j < panda::kNumArmJoints; ++j) {
                const int row = p * panda::kNumArmJoints + j;
                A_pin.row(row) = payload_Y[static_cast<size_t>(p)].row(j);
                b_pin[row] = payload_delta[static_cast<size_t>(p)][j];
            }
        }
        const panda::LeastSquaresResult pin_ls = panda::solve_truncated_svd(A_pin, b_pin, 1e-6);
        const Eigen::Matrix<double, 4, 1> pin_pi = pin_ls.x;
        const double payload_mass_est = pin_pi[0];
        const Eigen::Vector3d payload_h_est = pin_pi.segment<3>(1);
        const Eigen::Vector3d payload_com_est =
            payload_mass_est > 1e-9 ? Eigen::Vector3d(payload_h_est / payload_mass_est)
                                    : Eigen::Vector3d::Zero();
        const double payload_mass_true = m_pos->body_mass[pin_body_id];
        const Eigen::Vector3d payload_com_true(m_pos->body_ipos[3 * pin_body_id + 0],
                                               m_pos->body_ipos[3 * pin_body_id + 1],
                                               m_pos->body_ipos[3 * pin_body_id + 2]);
        {
            std::ofstream out(run_dir / "payload_params.csv");
            out << std::setprecision(12);
            for (int i = 0; i < 4; ++i) out << (i ? "," : "") << pin_pi[i];
            out << "\n";
            std::ofstream s(run_dir / "payload_samples.csv");
            s << "pose_id,joint,q_rad,tau_pin_nm,tau_nopin_nm,delta_tau_nm,delta_pred_nm,err_nm\n";
            s << std::fixed << std::setprecision(8);
            for (int p = 0; p < n_payload; ++p) {
                const Eigen::Matrix<double, 7, 1> pred =
                    payload_Y[static_cast<size_t>(p)] * pin_pi;
                for (int j = 0; j < panda::kNumArmJoints; ++j) {
                    s << p << "," << (j + 1) << "," << payload_q[static_cast<size_t>(p)][j] << ","
                      << payload_tau_pin[static_cast<size_t>(p)][j] << ","
                      << payload_tau_nopin[static_cast<size_t>(p)][j] << ","
                      << payload_delta[static_cast<size_t>(p)][j] << "," << pred[j] << ","
                      << (pred[j] - payload_delta[static_cast<size_t>(p)][j]) << "\n";
                }
            }
        }

        // ---- 工具组真实合成参数（用于真实参数文件，不代表可单独辨识）----
        true_scene.reset();
        const panda::GroupInertia tool_true =
            panda::link7_group_true_inertia(m_true, d_true, info_true);

        // 真实重力参数 28 个（写入单独文件）
        Eigen::Matrix<double, 28, 1> pi_g_true = Eigen::Matrix<double, 28, 1>::Zero();
        for (int g = 0; g < 7; ++g) {
            if (g < 6) {
                const int bid = info_true.link_body_ids[static_cast<size_t>(g)];
                const double mass = m_true->body_mass[bid];
                pi_g_true[g * 4 + 0] = mass;
                pi_g_true.segment<3>(g * 4 + 1) =
                    mass * Eigen::Vector3d(m_true->body_ipos[3 * bid + 0],
                                           m_true->body_ipos[3 * bid + 1],
                                           m_true->body_ipos[3 * bid + 2]);
            } else {
                pi_g_true[g * 4 + 0] = tool_true.mass;
                pi_g_true.segment<3>(g * 4 + 1) = tool_true.first_moment;
            }
        }
        write_true_params(phase3_dir / "true_params.json", true_scene, info_true, pi_g_true,
                          tool_true);

        // ---- 汇总 JSON ----
        {
            std::ofstream js(run_dir / "summary.json");
            js << "{\n";
            js << "  \"experiment\": \"gravity_and_load_identification\",\n";
            js << "  \"sampling_scene\": \"scenes/panda_pin_pos_fric.xml\",\n";
            js << "  \"validation_scene\": \"scenes/panda_pin_torque.xml\",\n";
            js << "  \"train_poses\": " << n_train << ", \"heldout_poses\": " << held.q.size() << ",\n";
            js << "  \"param_dim\": " << panda::kGravityParamDim << ", \"rank\": " << ls.rank
               << ", \"condition\": " << panda::json_num(ls.condition) << ",\n";
            js << "  \"train_residual_rms_nm\": " << panda::json_num(ls.residual_rms) << ",\n";
            js << "  \"heldout_rms_nm\": " << panda::json_num(held_rms) << ",\n";
            js << "  \"heldout_max_abs_nm\": " << panda::json_num(max_abs) << ",\n";
            js << "  \"heldout_per_joint_rms_nm\": [";
            for (int j = 0; j < 7; ++j) {
                const double rms = joint_cnt[j] > 0 ? std::sqrt(joint_sq[j] / joint_cnt[j]) : 0.0;
                js << (j ? ", " : "") << panda::json_num(rms);
            }
            js << "],\n";
            js << "  \"heldout_per_joint_max_nm\": [";
            for (int j = 0; j < 7; ++j) {
                js << (j ? ", " : "") << panda::json_num(joint_max[j]);
            }
            js << "],\n";
            js << "  \"gravity_params_28\": " << panda::json_eigen(pi_hat) << ",\n";
            js << "  \"payload_identification\": {\n";
            js << "    \"method\": \"difference of holding torques with pin installed vs no-pin scene\",\n";
            js << "    \"poses\": " << n_payload << ", \"rank\": " << pin_ls.rank
               << ", \"fit_rms_nm\": " << panda::json_num(pin_ls.residual_rms) << ",\n";
            js << "    \"mass_est_kg\": " << panda::json_num(payload_mass_est)
               << ", \"mass_true_kg\": " << panda::json_num(payload_mass_true)
               << ", \"mass_abs_err_kg\": "
               << panda::json_num(std::abs(payload_mass_est - payload_mass_true)) << ",\n";
            js << "    \"com_est_pin_m\": " << panda::json_eigen3(payload_com_est)
               << ", \"com_true_pin_m\": " << panda::json_eigen3(payload_com_true)
               << ", \"com_err_mm\": "
               << panda::json_num((payload_com_est - payload_com_true).norm() * 1000.0) << "\n";
            js << "  },\n";
            js << "  \"link7_group_true\": {\"mass_kg\": " << panda::json_num(tool_true.mass)
               << ", \"note\": \"link7+hand+fingers+pin 合成，与近端连杆存在基参数共线性，不单独报告辨识值\"}\n";
            js << "}\n";
        }

        // ---- 控制台输出 ----
        std::cout << "回归矩阵 " << A.rows() << "x" << A.cols() << "，数值秩 " << ls.rank
                  << "，条件数 " << fix(ls.condition, 2) << "\n";
        std::cout << "训练残差 RMS: " << fix(ls.residual_rms, 4) << " N·m\n";
        std::cout << "留出验证: RMS " << fix(held_rms, 4) << " N·m，最大 " << fix(max_abs, 4)
                  << " N·m\n";
        std::cout << "  关节:    ";
        for (int j = 0; j < 7; ++j) std::cout << std::setw(9) << ("J" + std::to_string(j + 1));
        std::cout << "\n  RMS[N·m]:";
        for (int j = 0; j < 7; ++j) {
            const double rms = joint_cnt[j] > 0 ? std::sqrt(joint_sq[j] / joint_cnt[j]) : 0.0;
            std::cout << std::setw(9) << fix(rms, 4);
        }
        std::cout << "\n  双向半宽平均[N·m]: ";
        double hw_sum = 0.0;
        for (const auto& hw : train.half_width) hw_sum += hw.mean();
        std::cout << fix(hw_sum / static_cast<double>(train.half_width.size()), 4)
                  << "（≈ 静摩擦抵消后的残差尺度）\n";
        std::cout << "负载(pin)差分辨识（有/无 pin 保持力矩差分，" << n_payload << " 姿态，秩 "
                  << pin_ls.rank << "，拟合 RMS " << fix(pin_ls.residual_rms, 4) << " N·m）:\n";
        std::cout << "  质量估计 " << fix(payload_mass_est, 5) << " kg（真实 "
                  << fix(payload_mass_true, 5) << " kg），误差 "
                  << fix(std::abs(payload_mass_est - payload_mass_true), 5) << " kg\n";
        std::cout << "  COM 估计 [" << fix(payload_com_est.x(), 4) << ", "
                  << fix(payload_com_est.y(), 4) << ", " << fix(payload_com_est.z(), 4)
                  << "] m（真实 [" << fix(payload_com_true.x(), 4) << ", "
                  << fix(payload_com_true.y(), 4) << ", " << fix(payload_com_true.z(), 4)
                  << "] m），误差 "
                  << fix((payload_com_est - payload_com_true).norm() * 1000.0, 2) << " mm\n";
        std::cout << "输出目录: " << run_dir.string() << "\n";

        // 调 Matplotlib 绘图
        const std::filesystem::path plotter =
            pkg_root / "Function" / "identify_gravity" / "plot_gravity.py";
        if (std::filesystem::exists(plotter)) {
            std::cout << std::flush;
            const std::string cmd = "py \"" + plotter.string() + "\" \"" + run_dir.string() + "\"";
            if (std::system(cmd.c_str()) != 0) {
                std::cout << "[warn] 自动绘图失败，可手动运行: py \"" << plotter.string() << "\"\n";
            }
        }

        mj_deleteData(scratch);

        const double payload_mass_err = std::abs(payload_mass_est - payload_mass_true);
        const double payload_com_err_mm = (payload_com_est - payload_com_true).norm() * 1000.0;
        const bool ok = std::isfinite(held_rms) && held_rms < 0.25 && max_abs < 1.0 &&
                        payload_mass_err < 0.01 && payload_com_err_mm < 5.0;
        std::cout << (ok ? "\n[PASS] 重力/负载辨识完成，留出姿态力矩预测与负载参数误差达标\n"
                         : "\n[FAIL] 重力预测或负载辨识误差过大\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}

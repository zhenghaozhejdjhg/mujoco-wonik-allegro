// 阶段一 · 销尖几何雅可比校验。
//
// 按开发文档阶段一：
// - 取多组远离关节限位的姿态；
// - 对每个关节单独加、减小角度 eps，用中心差分校验雅可比前三行（线速度）的每一列：
//       J_v,i^FD = (p_T(q + eps*e_i) - p_T(q - eps*e_i)) / (2*eps)
// - 附加用相对旋转向量校验后三行（角速度），并与 MuJoCo mj_jacSite 交叉对照；
// - 误差表与汇总保存到 panda_assembly/runs/phase1/jacobian_check/。
//
// 运行：
//     build\bin\panda_check_jacobian.exe
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/console.h"
#include "control/kinematics.h"
#include "simulation/scene.h"

namespace {

using panda::ArmVector;
using panda::Jacobian;
using panda::PandaScene;

constexpr std::array<double, 4> kEpsList{1e-3, 1e-4, 1e-5, 1e-6};
constexpr std::array<const char*, panda::kNumArmJoints> kJointNames{
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"};

struct PoseCase {
    std::string name;
    ArmVector q;
};

struct Row {
    std::string pose;
    double eps = 0.0;
    int joint_index = 0;
    std::string joint_name;
    Eigen::Vector3d v_analytic = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_fd = Eigen::Vector3d::Zero();
    Eigen::Vector3d w_analytic = Eigen::Vector3d::Zero();
    Eigen::Vector3d w_fd = Eigen::Vector3d::Zero();
    double v_max_abs_err = 0.0;
    double v_rel_err = 0.0;
    double w_max_abs_err = 0.0;
    double w_rel_err = 0.0;
};

struct CaseSummary {
    std::string pose;
    double eps = 0.0;
    double max_v_err = 0.0;
    std::string worst_joint;
    double max_w_err = 0.0;
};

struct PoseMeta {
    std::string name;
    ArmVector q;
    double margin = 0.0;
    Eigen::Vector3d tip_pos = Eigen::Vector3d::Zero();
    double jac_cross_diff = 0.0;
};

std::string sci(double v, int prec = 3)
{
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(prec) << v;
    return oss.str();
}

std::string fmt(double v, int prec = 4)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string json_num(double v)
{
    std::ostringstream oss;
    oss << std::setprecision(10) << std::defaultfloat << v;
    return oss.str();
}

std::string json_vec(const std::vector<double>& v)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        oss << (i ? ", " : "") << json_num(v[i]);
    }
    oss << "]";
    return oss.str();
}

template <typename Derived>
std::string json_eigen(const Eigen::MatrixBase<Derived>& v)
{
    std::ostringstream oss;
    oss << "[";
    for (int i = 0; i < v.size(); ++i) {
        oss << (i ? ", " : "") << json_num(v[i]);
    }
    oss << "]";
    return oss.str();
}

}  // namespace

int main()
{
    init_console_utf8();

    PandaScene scene;
    try {
        scene.load();
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }

    std::vector<PoseCase> poses;
    poses.push_back({"home", scene.home_q});
    poses.push_back({"pose_a", (ArmVector() << -0.40, 0.35, 0.25, -1.75, 0.15, 1.95, 0.45).finished()});
    poses.push_back({"pose_b", (ArmVector() << 0.65, -0.45, -0.60, -2.15, 0.35, 2.25, -0.70).finished()});
    poses.push_back({"pose_c", (ArmVector() << -0.85, 0.65, 0.85, -1.55, -0.45, 1.45, 1.05).finished()});

    std::vector<Row> rows;
    std::vector<PoseMeta> pose_metas;
    std::vector<CaseSummary> case_summaries;

    for (const PoseCase& pc : poses) {
        const double margin = (pc.q - scene.arm_q_min).cwiseMin(scene.arm_q_max - pc.q).minCoeff();
        if (margin < 0.15) {
            std::cerr << "[error] 姿态 " << pc.name << " 距关节限位过近: " << margin << " rad\n";
            return 1;
        }

        scene.set_arm_q(pc.q);
        const panda::ToolPose pose = scene.tool_pose();
        const Jacobian J_geo = panda::geometric_jacobian(scene);
        const Jacobian J_mj = panda::mujoco_jacobian(scene);
        const double jac_cross_diff = (J_geo - J_mj).cwiseAbs().maxCoeff();

        pose_metas.push_back({pc.name, pc.q, margin, pose.p, jac_cross_diff});

        for (double eps : kEpsList) {
            double case_max_v = 0.0;
            double case_max_w = 0.0;
            std::string worst_joint;

            for (int i = 0; i < panda::kNumArmJoints; ++i) {
                ArmVector q_plus = pc.q;
                q_plus[i] += eps;
                scene.set_arm_q(q_plus);
                const panda::ToolPose pose_plus = scene.tool_pose();

                ArmVector q_minus = pc.q;
                q_minus[i] -= eps;
                scene.set_arm_q(q_minus);
                const panda::ToolPose pose_minus = scene.tool_pose();

                Row row;
                row.pose = pc.name;
                row.eps = eps;
                row.joint_index = i;
                row.joint_name = kJointNames[static_cast<size_t>(i)];
                row.v_analytic = J_geo.block<3, 1>(0, i);
                row.w_analytic = J_geo.block<3, 1>(3, i);
                row.v_fd = (pose_plus.p - pose_minus.p) / (2.0 * eps);
                row.w_fd = panda::rotation_vector(pose_plus.R * pose_minus.R.transpose()) / (2.0 * eps);

                const Eigen::Vector3d v_err = row.v_fd - row.v_analytic;
                const Eigen::Vector3d w_err = row.w_fd - row.w_analytic;
                row.v_max_abs_err = v_err.cwiseAbs().maxCoeff();
                row.w_max_abs_err = w_err.cwiseAbs().maxCoeff();
                row.v_rel_err = v_err.norm() / std::max(row.v_analytic.norm(), 1e-12);
                row.w_rel_err = w_err.norm() / std::max(row.w_analytic.norm(), 1e-12);

                if (row.v_max_abs_err > case_max_v) {
                    case_max_v = row.v_max_abs_err;
                    worst_joint = row.joint_name;
                }
                case_max_w = std::max(case_max_w, row.w_max_abs_err);
                rows.push_back(row);
            }
            case_summaries.push_back({pc.name, eps, case_max_v, worst_joint, case_max_w});
        }
    }

    scene.set_arm_q(scene.home_q);

    // ---- 输出目录 ----
    const std::filesystem::path run_dir =
        std::filesystem::path(PANDA_ASSEMBLY_ROOT) / "runs" / "phase1" / "jacobian_check";
    std::filesystem::create_directories(run_dir);
    const std::filesystem::path csv_path = run_dir / "jacobian_error_table.csv";
    const std::filesystem::path summary_path = run_dir / "summary.json";

    // ---- 误差表 CSV ----
    {
        std::ofstream out(csv_path);
        if (!out) {
            std::cerr << "[error] 无法写入 " << csv_path << "\n";
            return 1;
        }
        out << "pose,epsilon_rad,joint_index,joint_name,"
               "Jv_analytic_x,Jv_analytic_y,Jv_analytic_z,Jv_fd_x,Jv_fd_y,Jv_fd_z,"
               "Jv_max_abs_err,Jv_rel_err,"
               "Jw_analytic_x,Jw_analytic_y,Jw_analytic_z,Jw_fd_x,Jw_fd_y,Jw_fd_z,"
               "Jw_max_abs_err,Jw_rel_err\n";
        out << std::setprecision(12) << std::defaultfloat;
        for (const Row& r : rows) {
            out << r.pose << "," << r.eps << "," << r.joint_index << "," << r.joint_name << ","
                << r.v_analytic.x() << "," << r.v_analytic.y() << "," << r.v_analytic.z() << ","
                << r.v_fd.x() << "," << r.v_fd.y() << "," << r.v_fd.z() << ","
                << r.v_max_abs_err << "," << r.v_rel_err << ","
                << r.w_analytic.x() << "," << r.w_analytic.y() << "," << r.w_analytic.z() << ","
                << r.w_fd.x() << "," << r.w_fd.y() << "," << r.w_fd.z() << ","
                << r.w_max_abs_err << "," << r.w_rel_err << "\n";
        }
    }

    // ---- 汇总 JSON ----
    const Row* worst_v = &rows.front();
    const Row* worst_w = &rows.front();
    double max_jac_cross = 0.0;
    for (const Row& r : rows) {
        if (r.v_max_abs_err > worst_v->v_max_abs_err) worst_v = &r;
        if (r.w_max_abs_err > worst_w->w_max_abs_err) worst_w = &r;
    }
    for (const PoseMeta& pm : pose_metas) {
        max_jac_cross = std::max(max_jac_cross, pm.jac_cross_diff);
    }
    {
        std::ofstream js(summary_path);
        js << "{\n";
        js << "  \"scene\": \"scenes/panda_pin.xml\",\n";
        js << "  \"tool_site\": \"" << scene.tool_site_name << "\",\n";
        js << "  \"pose_count\": " << pose_metas.size() << ",\n";
        js << "  \"epsilon_rad_list\": [";
        for (size_t i = 0; i < kEpsList.size(); ++i) {
            js << (i ? ", " : "") << json_num(kEpsList[i]);
        }
        js << "],\n";
        js << "  \"row_count\": " << rows.size() << ",\n";
        js << "  \"poses\": {\n";
        for (size_t i = 0; i < pose_metas.size(); ++i) {
            const PoseMeta& pm = pose_metas[i];
            js << "    \"" << pm.name << "\": {\n";
            js << "      \"q_rad\": " << json_eigen(pm.q) << ",\n";
            js << "      \"min_limit_margin_rad\": " << json_num(pm.margin) << ",\n";
            js << "      \"tip_pos_m\": " << json_eigen(pm.tip_pos) << ",\n";
            js << "      \"jacobian_vs_mj_jacSite_max_abs_diff\": " << json_num(pm.jac_cross_diff) << "\n";
            js << "    }" << (i + 1 < pose_metas.size() ? "," : "") << "\n";
        }
        js << "  },\n";
        js << "  \"worst_case\": {\n";
        js << "    \"linear\": {\"max_abs_err\": " << json_num(worst_v->v_max_abs_err)
           << ", \"pose\": \"" << worst_v->pose << "\", \"epsilon_rad\": " << json_num(worst_v->eps)
           << ", \"joint\": \"" << worst_v->joint_name << "\"},\n";
        js << "    \"angular\": {\"max_abs_err\": " << json_num(worst_w->w_max_abs_err)
           << ", \"pose\": \"" << worst_w->pose << "\", \"epsilon_rad\": " << json_num(worst_w->eps)
           << ", \"joint\": \"" << worst_w->joint_name << "\"},\n";
        js << "    \"jacobian_vs_mj_jacSite_max_abs_diff\": " << json_num(max_jac_cross) << "\n";
        js << "  },\n";
        js << "  \"per_pose_epsilon\": [\n";
        for (size_t i = 0; i < case_summaries.size(); ++i) {
            const CaseSummary& cs = case_summaries[i];
            js << "    {\"pose\": \"" << cs.pose << "\", \"epsilon_rad\": " << json_num(cs.eps)
               << ", \"max_Jv_abs_err\": " << json_num(cs.max_v_err)
               << ", \"worst_joint\": \"" << cs.worst_joint << "\", \"max_Jw_abs_err\": "
               << json_num(cs.max_w_err) << "}" << (i + 1 < case_summaries.size() ? "," : "") << "\n";
        }
        js << "  ]\n";
        js << "}\n";
    }

    // ---- 控制台输出 ----
    std::cout << "== 阶段一 · 销尖几何雅可比中心差分校验 ==\n";
    std::cout << "场景: scenes/panda_pin.xml  工具系: " << scene.tool_site_name
              << "  姿态数: " << poses.size() << "  eps 数: " << kEpsList.size()
              << "  行数: " << rows.size() << "\n";
    std::cout << "\n各姿态距关节限位最小余量 (rad):\n";
    for (const PoseMeta& pm : pose_metas) {
        std::cout << "  " << std::left << std::setw(7) << pm.name << "margin=" << fmt(pm.margin, 3)
                  << "  J_geo vs mj_jacSite max_diff=" << sci(pm.jac_cross_diff) << "\n";
    }

    std::cout << "\n各姿态 × eps 的最大误差（线速度前三行 / 角速度后三行）:\n";
    std::cout << "  " << std::left << std::setw(6) << "pose" << std::right << std::setw(10) << "eps[rad]"
              << std::setw(14) << "max|dv|" << "  " << std::setw(13) << "worst_joint"
              << std::setw(14) << "max|dw|" << "\n";
    for (const CaseSummary& cs : case_summaries) {
        std::ostringstream eps_ss;
        eps_ss << std::scientific << std::setprecision(0) << cs.eps;
        std::cout << "  " << std::left << std::setw(6) << cs.pose << std::right << std::setw(10)
                  << eps_ss.str() << std::setw(14) << sci(cs.max_v_err) << "  "
                  << std::left << std::setw(13) << cs.worst_joint << std::right << std::setw(14)
                  << sci(cs.max_w_err) << "\n";
    }

    std::cout << "\n总体最差:\n";
    std::cout << "  线速度: pose=" << worst_v->pose << " eps=" << sci(worst_v->eps, 0)
              << " joint=" << worst_v->joint_name << " max_abs_err=" << sci(worst_v->v_max_abs_err)
              << " m/rad\n";
    std::cout << "  角速度: pose=" << worst_w->pose << " eps=" << sci(worst_w->eps, 0)
              << " joint=" << worst_w->joint_name << " max_abs_err=" << sci(worst_w->w_max_abs_err)
              << " rad/rad\n";
    std::cout << "  几何雅可比 vs mj_jacSite 最大差异: " << sci(max_jac_cross) << "\n";
    std::cout << "\n误差表: " << csv_path.string() << "\n";
    std::cout << "汇总:   " << summary_path.string() << "\n";

    const bool ok =
        worst_v->v_max_abs_err < 1e-5 && worst_w->w_max_abs_err < 1e-5 && max_jac_cross < 1e-12;
    std::cout << (ok ? "\n[PASS] 雅可比逐列校验通过\n" : "\n[FAIL] 雅可比校验误差偏大\n");
    return ok ? 0 : 1;
}

"""生成阶段二“四种场景 × 五种逆解方法”对比框图（PNG + SVG）。

输出：panda_assembly/runs/phase2/compare_solvers/ik_comparison_diagram.png / .svg
运行：py panda_assembly/Function/compare_solvers/make_diagram.py
"""
from __future__ import annotations

import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PKG_ROOT / "runs" / "phase2" / "compare_solvers"
os.environ.setdefault("MPLCONFIGDIR", str(OUT_DIR / ".mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

METHODS = [
    {
        "key": "cod",
        "label": "COD",
        "color": "#1f77b4",
        "light": "#eaf2fa",
        "formula": r"$\dot{q} = J_s^{+} v_s$",
        "lines": [
            "最小范数最小二乘（Eigen COD）",
            "无阻尼；求解约 2.5 µs",
            "满秩时精确；近奇异按 1/σ_min 放大",
            "unreachable：4.76e4 rad/s 失稳",
        ],
    },
    {
        "key": "dls",
        "label": "DLS",
        "color": "#ff7f0e",
        "light": "#fff3e6",
        "formula": r"$\dot{q} = J_s^{T}(J_s J_s^{T} + \lambda^2 I)^{-1} v_s$",
        "lines": [
            "固定阻尼 λ = 0.05；最快约 0.6 µs",
            "简单稳定，适合中等近奇异",
            "无关节速度 / 位置硬约束",
            "unreachable：22.5 rad/s，轻微越限",
        ],
    },
    {
        "key": "adaptive_dls",
        "label": "自适应 DLS",
        "color": "#2ca02c",
        "light": "#eaf7ea",
        "formula": r"$\lambda(\sigma_{\min})=\lambda_{\max}/(1+(\sigma_{\min}/\sigma_{th})^4)$",
        "lines": [
            "λ_max=0.25, σ_th=0.25；约 5 µs",
            "阻尼随 σ_min 平滑变化、进出连续",
            "无硬约束；SVD 略慢",
            "stretch 削峰；unreachable 12.4 rad/s",
        ],
    },
    {
        "key": "nullspace",
        "label": "零空间控制",
        "color": "#d62728",
        "light": "#fdeeee",
        "formula": r"$\dot{q} = J^{+}v + (I - J^{+}J)z$",
        "lines": [
            "主任务 DLS + 限位排斥次要任务 z",
            "约 1 µs；利用冗余自由度避限位",
            "7 轴对 6 维任务仅剩 1 个冗余 DOF",
            "near_limit 余量 -0.318（改善小）",
        ],
    },
    {
        "key": "qp",
        "label": "带约束 QP",
        "color": "#9467bd",
        "light": "#f3eefa",
        "formula": r"$\min\ \|J_s\dot{q}-v_s\|^2+\lambda^2\|\dot{q}\|^2+\mu\|\dot{q}-\dot{q}_{prev}\|^2$",
        "lines": [
            "s.t. 速度 / 加速度 / 位置预测盒约束",
            "|dq|≤1.5, a≤30, 余量 m=0.08 rad",
            "有效集精确求解，约 2.7 µs",
            "唯一 0 越限；受限时误差略大",
        ],
    },
]

SCENARIOS = [
    {
        "name": "normal",
        "title": "normal · 正常姿态",
        "detail": "水平圆 r=0.08 m / 4 s；可达 √\nσ_min≈0.81，条件良好",
        "cells": [
            ("≈ 重合", "RMS 0.95 mm", "峰值 0.55 rad/s", "ok"),
            ("≈ 重合", "RMS 0.95 mm", "峰值 0.55 rad/s", "ok"),
            ("≈ 重合", "RMS 0.95 mm", "峰值 0.55 rad/s", "ok"),
            ("≈ 重合", "RMS 0.95 mm", "峰值 0.55 rad/s", "ok"),
            ("≈ 重合", "RMS 0.95 mm", "0 越限", "ok"),
        ],
    },
    {
        "name": "stretch",
        "title": "stretch · 逐渐伸直",
        "detail": "+x 0.132 m / 4 s；可达 √（边界内）\nσ_min 0.81→0.05，近奇异但满秩",
        "cells": [
            ("正常", "RMS 0.463 mm", "峰值 0.429 rad/s", "ok"),
            ("正常", "RMS 0.463 mm", "峰值 0.424 rad/s", "ok"),
            ("√ 最优", "峰值 0.406 rad/s", "σ_min 0.089", "good"),
            ("正常", "RMS 0.464 mm", "峰值 0.424 rad/s", "ok"),
            ("正常", "RMS 0.465 mm", "峰值 0.425 rad/s", "ok"),
        ],
    },
    {
        "name": "near_limit",
        "title": "near_limit · 接近关节限位",
        "detail": "joint4 推向限位外 / 3 s；σ_min≈0.10\n不奇异，但任务需求越过关节限位",
        "cells": [
            ("× 指令越限", "余量 -0.325 rad", "1366 周期越限", "bad"),
            ("× 指令越限", "余量 -0.324 rad", "1369 周期越限", "bad"),
            ("× 指令越限", "余量 -0.302 rad", "峰值最低 0.413", "bad"),
            ("× 指令越限", "余量 -0.318 rad", "1364 周期越限", "bad"),
            ("√ 唯一安全", "余量 +0.080 rad", "0 越限；误差 1.33 mm", "good"),
        ],
    },
    {
        "name": "unreachable",
        "title": "unreachable · 短时不可达",
        "detail": "+x 0.145 m 保持 0.6 s；不可达 ×\nσ_min→1e-4 数值秩亏（奇异边界）",
        "cells": [
            ("× 失稳", "峰值 4.76e4 rad/s", "RMS 668 mm", "bad"),
            ("△ 有界但越限", "峰值 22.5 rad/s", "余量 -0.072 rad", "warn"),
            ("√ 有界", "峰值 12.4 rad/s", "RMS 4.48 mm；无越限", "good"),
            ("△ 同 DLS", "峰值 22.5 rad/s", "余量 -0.072 rad", "warn"),
            ("√ 最安全", "峰值 1.50 rad/s", "RMS 4.61 mm；0 越限", "good"),
        ],
    },
]

CELL_STYLE = {
    "ok": ("#f1f8f1", "#cfe4cf"),
    "good": ("#dff2df", "#7fbf7f"),
    "warn": ("#fff6df", "#e0b84c"),
    "bad": ("#fdeaea", "#e08a8a"),
}


def rounded_box(ax, x, y, w, h, fc, ec, lw=1.1, radius=0.7, z=2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
        )
    )


def arrow(ax, p1, p2, color="#555555", lw=1.5, rad=0.0, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            p1, p2, arrowstyle=style, mutation_scale=12, linewidth=lw,
            color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
        )
    )


def main() -> int:
    fig, ax = plt.subplots(figsize=(16, 11.6), dpi=170)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 116)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ---------------- 标题 ----------------
    ax.text(80, 112.6, "Franka Panda 阶段二 · 四种场景 × 五种速度级逆解 对比框图",
            ha="center", va="center", fontsize=19, fontweight="bold", color="#1c2833")
    ax.text(80, 108.1,
            "统一条件：无工装 Panda + 固定销 | 控制周期 2 ms / 物理步 0.5 ms | "
            "外环 Kp_pos=40, Kp_rot=20 | 归一化尺度 0.1 m/s / 0.5 rad/s",
            ha="center", va="center", fontsize=9.3, color="#566573")

    # ---------------- ① 控制链路 ----------------
    ax.text(4, 103.7, "① 统一控制链路（四种场景、五种逆解共用同一外环、归一化与仿真）",
            ha="left", va="center", fontsize=12.5, fontweight="bold", color="#1c2833")

    pipe_y, pipe_h = 93.0, 9.0
    pipe = [
        (4.0, 20.0, "场景轨迹\n期望 p_d, v_d\nR_d, w_d"),
        (26.0, 24.0, "位姿误差反馈\ne_p, e_rot\nKp_p=40, Kp_r=20"),
        (52.0, 22.0, "期望任务速度 twist\nv_d + [Kp_p·e_p;\nKp_r·e_rot]"),
        (76.0, 25.0, "任务行归一化\nJ_s = W J,  v_s = W v\n0.1 m/s / 0.5 rad/s"),
        (103.0, 23.0, "五种速度级逆解器\nCOD / DLS / 自适应 DLS\n零空间 / QP"),
        (128.0, 28.0, "dq → q_ref 积分\nMuJoCo 位置伺服\nPanda+销 实测位姿/关节"),
    ]
    for i, (x, w, text) in enumerate(pipe):
        rounded_box(ax, x, pipe_y, w, pipe_h, "#f4f7fa", "#607d8b", lw=1.2)
        ax.text(x + w / 2, pipe_y + pipe_h / 2, text, ha="center", va="center",
                fontsize=8.4, color="#1c2833", linespacing=1.35)
        if i < len(pipe) - 1:
            nx = pipe[i + 1][0]
            arrow(ax, (x + w + 0.3, pipe_y + pipe_h / 2), (nx - 0.3, pipe_y + pipe_h / 2))

    # 反馈箭头：从实测回到误差反馈
    arrow(ax, (142.0, pipe_y), (38.0, pipe_y), color="#c0392b", lw=1.6, rad=0.12)
    ax.text(90.0, 89.4, "实测位姿 / 关节状态反馈", ha="center", va="center", fontsize=8.2,
            color="#c0392b",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9))

    # ---------------- ② 五种逆解方法 ----------------
    ax.text(4, 83.0, "② 五种速度级逆解方法：公式、参数与关键表现",
            ha="left", va="center", fontsize=12.5, fontweight="bold", color="#1c2833")

    box_y, box_h = 53.5, 27.0
    gap = 2.2
    box_w = (150.0 - 4 * gap) / 5.0
    for i, m in enumerate(METHODS):
        x = 5.0 + i * (box_w + gap)
        rounded_box(ax, x, box_y, box_w, box_h, m["light"], m["color"], lw=1.5, radius=0.8)
        # 彩色标题条
        rounded_box(ax, x, box_y + box_h - 4.6, box_w, 4.6, m["color"], m["color"], lw=1.2, radius=0.8, z=3)
        ax.text(x + box_w / 2, box_y + box_h - 2.3, m["label"], ha="center", va="center",
                fontsize=11.2, fontweight="bold", color="white", zorder=4)

        y = box_y + box_h - 7.4
        ax.text(x + box_w / 2, y, m["formula"], ha="center", va="center",
                fontsize=8.6 if m["key"] != "qp" else 7.6, color="#1c2833", zorder=4)
        y -= 3.3
        ax.plot([x + 1.5, x + box_w - 1.5], [y, y], color=m["color"], lw=0.8, alpha=0.5, zorder=4)
        y -= 2.2
        for line in m["lines"]:
            ax.text(x + 1.4, y, "• " + line, ha="left", va="center",
                    fontsize=7.9, color="#2c3e50", zorder=4)
            y -= 3.55

    # ---------------- ③ 场景 × 方法结果矩阵 ----------------
    ax.text(4, 49.4, "③ 四种场景 × 五种逆解结果对照（√ 稳定 / △ 有风险 / × 失效；数值来自 compare_solvers 实测）",
            ha="left", va="center", fontsize=12.5, fontweight="bold", color="#1c2833")

    # 表头
    hdr_y, hdr_h = 44.5, 3.7
    rounded_box(ax, 4.0, hdr_y, 39.5, hdr_h, "#e8edf2", "#90a4ae", lw=1.0, radius=0.5)
    ax.text(4 + 39.5 / 2, hdr_y + hdr_h / 2, "场景（条件 / σ_min / 可达性）\\ 方法",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="#1c2833")
    col_x0, col_w, col_gap = 44.5, 21.5, 1.2
    for j, m in enumerate(METHODS):
        cx = col_x0 + j * (col_w + col_gap)
        rounded_box(ax, cx, hdr_y, col_w, hdr_h, m["light"], m["color"], lw=1.0, radius=0.5)
        ax.text(cx + col_w / 2, hdr_y + hdr_h / 2, m["label"], ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=m["color"])

    row_h, row_gap = 8.0, 1.0
    row_top0 = 43.6
    for i, sc in enumerate(SCENARIOS):
        top = row_top0 - i * (row_h + row_gap)
        bottom = top - row_h
        # 行标题
        rounded_box(ax, 4.0, bottom, 39.5, row_h, "#f4f7fa", "#78909c", lw=1.1, radius=0.5)
        ax.text(5.0, top - 1.8, sc["title"], ha="left", va="center",
                fontsize=9.8, fontweight="bold", color="#1c2833")
        ax.text(5.0, bottom + 2.6, sc["detail"], ha="left", va="center",
                fontsize=7.8, color="#34495e", linespacing=1.3)
        # 结果格
        for j, (head, l2, l3, kind) in enumerate(sc["cells"]):
            cx = col_x0 + j * (col_w + col_gap)
            fc, ec = CELL_STYLE[kind]
            rounded_box(ax, cx, bottom, col_w, row_h, fc, ec, lw=1.0, radius=0.5)
            ax.text(cx + col_w / 2, top - 1.7, head, ha="center", va="center",
                    fontsize=8.7, fontweight="bold", color="#1c2833")
            ax.text(cx + col_w / 2, top - 4.3, l2, ha="center", va="center",
                    fontsize=7.6, color="#2c3e50")
            ax.text(cx + col_w / 2, top - 6.6, l3, ha="center", va="center",
                    fontsize=7.6, color="#2c3e50")

    # ---------------- 结论 ----------------
    ax.text(4, 4.0,
            "结论：normal 满秩时各法等价；stretch 看自适应阻尼削峰；near_limit 看 QP 位置余量约束；"
            "unreachable 在奇异边界上暴露 COD 速度放大，自适应 DLS / QP 保持有界与 0 越限。",
            ha="left", va="center", fontsize=8.9, fontweight="bold", color="#1c2833",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f4f7fa", edgecolor="#b0bec5", linewidth=0.9))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / "ik_comparison_diagram.png"
    svg = OUT_DIR / "ik_comparison_diagram.svg"
    fig.savefig(png, dpi=170, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[diagram] saved {png}")
    print(f"[diagram] saved {svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""读取 track_trajectories C++ 命令输出的逐周期 CSV，用 Matplotlib 画 PNG 图表。

文档 2.2 的职责划分：C++ 负责仿真与逆解，Matplotlib 负责轨迹/误差/速度图表。
由 panda_track_trajectories.exe 自动调用，也可手动执行：

    py panda_assembly/Function/track_trajectories/plot_logs.py [日志目录]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PKG_ROOT / "runs" / "phase1" / "trajectories"


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    summary = {}
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    meta = summary.get("trajectories", {})

    names = [n for n in meta if (run_dir / f"{n}_log.csv").exists()]
    if not names:
        names = sorted(p.name[: -len("_log.csv")] for p in run_dir.glob("*_log.csv"))
    if not names:
        print(f"[plot] 未找到日志 CSV: {run_dir}")
        return 1

    for name in names:
        log = np.genfromtxt(run_dir / f"{name}_log.csv", delimiter=",", names=True)
        t = log["t_s"]
        p_des = np.column_stack([log[f"p_des_{a}"] for a in "xyz"])
        p_act = np.column_stack([log[f"p_act_{a}"] for a in "xyz"])
        pos_err_mm = np.linalg.norm(np.column_stack([log[f"e_pos_{a}"] for a in "xyz"]), axis=1) * 1000.0
        ori_err_deg = np.linalg.norm(np.column_stack([log[f"e_rot_{a}"] for a in "xyz"]), axis=1) * 180.0 / np.pi
        qd = np.column_stack([log[f"qd_j{i}"] for i in range(1, 8)])
        label = meta.get(name, {}).get("label", name)

        fig = plt.figure(figsize=(15.5, 4.8))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.05])

        # 1) 期望/实际轨迹叠加（3D）
        ax1 = fig.add_subplot(gs[0], projection="3d")
        ax1.plot(p_des[:, 0], p_des[:, 1], p_des[:, 2], label="desired", lw=1.8, color="C0")
        ax1.plot(p_act[:, 0], p_act[:, 1], p_act[:, 2], "--", label="actual", lw=1.4, color="C3")
        ax1.set_xlabel("x [m]")
        ax1.set_ylabel("y [m]")
        ax1.set_zlabel("z [m]")
        ax1.set_title("Tool tip trajectory (base frame)")
        ax1.legend(loc="best", fontsize=8)
        half = max(float(np.ptp(p_des, axis=0).max()), 1e-3) * 0.55
        ctr = 0.5 * (p_des.max(axis=0) + p_des.min(axis=0))
        ax1.set_xlim(ctr[0] - half, ctr[0] + half)
        ax1.set_ylim(ctr[1] - half, ctr[1] + half)
        ax1.set_zlim(ctr[2] - half, ctr[2] + half)

        # 2) 位置误差（mm，左轴）与姿态误差（deg，右轴）
        ax2 = fig.add_subplot(gs[1])
        ax2.plot(t, pos_err_mm, color="C3", lw=1.4, label="position error")
        ax2.set_xlabel("t [s]")
        ax2.set_ylabel("position error [mm]", color="C3")
        ax2.tick_params(axis="y", labelcolor="C3")
        ax2.grid(True, alpha=0.3)
        ax2b = ax2.twinx()
        ax2b.plot(t, ori_err_deg, color="C0", lw=1.2, alpha=0.85, label="orientation error")
        ax2b.set_ylabel("orientation error [deg]", color="C0")
        ax2b.tick_params(axis="y", labelcolor="C0")
        ax2.set_title("Tracking error")
        lines = ax2.get_lines() + ax2b.get_lines()
        ax2.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=8)

        # 3) 七轴关节速度
        ax3 = fig.add_subplot(gs[2])
        for i in range(7):
            ax3.plot(t, qd[:, i], lw=1.2, label=f"joint{i + 1}")
        ax3.set_xlabel("t [s]")
        ax3.set_ylabel("joint velocity [rad/s]")
        ax3.set_title("Joint velocities")
        ax3.grid(True, alpha=0.3)
        ax3.legend(ncol=2, fontsize=7, loc="best")

        fig.suptitle(f"Phase 1 - {label}", fontsize=11)
        fig.tight_layout()
        fig.savefig(run_dir / f"{name}.png", dpi=140)
        plt.close(fig)
        print(f"[plot] {name}.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

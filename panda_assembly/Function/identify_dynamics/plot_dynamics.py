"""绘制动态参数辨识结果图。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PKG_ROOT / "runs" / "phase3" / "identify_dynamics"


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    val = np.genfromtxt(run_dir / "validation.csv", delimiter=",", names=True)

    rms = np.array(summary["heldout_per_joint_rms_nm"])
    mx = np.array(summary["heldout_per_joint_max_nm"])
    x = np.arange(7)
    colors = plt.cm.tab10(np.linspace(0, 1, 7))

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))

    # 1) 留出轨迹力矩预测（J2，前 2 s）
    ax = axes[0, 0]
    m = val["joint"] == 2
    t = val["t_s"][m]
    sel = t <= 2.0
    ax.plot(t[sel], val["tau_meas_nm"][m][sel], label="measured", color="C0", lw=1.4)
    ax.plot(t[sel], val["tau_pred_nm"][m][sel], "--", label="predicted", color="C3", lw=1.2)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("joint torque [N·m]")
    ax.set_title(f"Held-out trajectory torque (J2), RMS={rms[1]:.4f} N·m (|qd|>=0.03)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2) 预测 vs 实测散点（全部关节，抽稀）
    ax = axes[0, 1]
    for j in range(1, 8):
        mj = val["joint"] == j
        ax.scatter(val["tau_meas_nm"][mj][::4], val["tau_pred_nm"][mj][::4], s=4, alpha=0.4,
                   color=colors[j - 1], label=f"J{j}")
    lo = min(val["tau_meas_nm"].min(), val["tau_pred_nm"].min()) - 1
    hi = max(val["tau_meas_nm"].max(), val["tau_pred_nm"].max()) + 1
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("measured torque [N·m]")
    ax.set_ylabel("predicted torque [N·m]")
    ax.set_title("Held-out torque prediction (all joints)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6, ncol=2, markerscale=2)

    # 3) 每关节误差
    ax = axes[1, 0]
    ax.bar(x - 0.18, rms, 0.36, label="RMS", color="C0")
    ax.bar(x + 0.18, mx, 0.36, label="max |err|", color="C1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in range(1, 8)])
    ax.set_ylabel("torque prediction error [N·m]")
    ax.set_title("Held-out prediction error per joint")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 4) 相对误差 + 电枢惯量辨识
    ax = axes[1, 1]
    rel = np.array(summary["heldout_per_joint_relative_rms"]) * 100.0
    ax.bar(x, rel, color="C2")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in range(1, 8)])
    ax.set_ylabel("relative RMS error [%]")
    ax.set_title("Held-out relative RMS error (vs measured torque RMS)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.text(0.02, 0.95,
            f"rank={summary['rank']}/{summary['param_dim']}, cond={summary['condition']:.1f}\n"
            f"total RMS={summary['heldout_rms_nm']:.4f} N·m",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    fig.suptitle("Phase 3 - Rigid-body dynamics identification (multi-sine excitation)",
                 fontsize=12)
    fig.tight_layout()
    out = run_dir / "dynamics_validation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

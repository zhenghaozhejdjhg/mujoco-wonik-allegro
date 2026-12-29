"""绘制摩擦辨识结果图。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PKG_ROOT / "runs" / "phase3" / "identify_friction"


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    sweep = np.genfromtxt(run_dir / "sweep_samples.csv", delimiter=",", names=True)
    rev = np.genfromtxt(run_dir / "reversal_samples.csv", delimiter=",", names=True)

    fc_est = np.array(summary["fc_est_nm"])
    fc_true = np.array(summary["fc_true_nm"])
    fv_est = np.array(summary["fv_est_nms_rad"])
    fv_true = np.array(summary["fv_true_nms_rad"])
    fit_rms = np.array(summary["fit_rms_nm"])
    low_rms = np.array(summary["low_speed_rms_nm"])
    rev_rms = np.array(summary["reversal"]["rms_nm"])
    rev_max = np.array(summary["reversal"]["max_abs_nm"])
    joints = np.arange(1, 8)
    x = np.arange(7)
    colors = plt.cm.tab10(np.linspace(0, 1, 7))

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))

    # 1) 实测摩擦 vs 速度（正反向）与拟合线
    ax = axes[0, 0]
    for j in range(7):
        m = sweep["joint"] == j + 1
        qd = sweep["qd_rad_s"][m][::8]
        tf = sweep["tau_f_nm"][m][::8]
        ax.scatter(qd, tf, s=6, alpha=0.45, color=colors[j], label=f"J{j + 1}")
        v = np.linspace(0.001, 0.42, 50)
        ax.plot(v, fc_est[j] + fv_est[j] * v, color=colors[j], lw=1.2)
        ax.plot(-v, -fc_est[j] - fv_est[j] * v, color=colors[j], lw=1.2)
    ax.set_xlabel("joint velocity qd [rad/s]")
    ax.set_ylabel("friction torque tau_f [N·m]")
    ax.set_title("Measured friction (dots) & Coulomb+viscous fit (lines)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="upper left")

    # 2) 库仑摩擦估计 vs 真实
    ax = axes[0, 1]
    ax.bar(x - 0.18, fc_est, 0.36, label="identified", color="C0")
    ax.bar(x + 0.18, fc_true, 0.36, label="sim true", color="C1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in joints])
    ax.set_ylabel("fc [N·m]")
    ax.set_title("Coulomb friction: identified vs true")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 3) 黏性摩擦估计 vs 真实
    ax = axes[0, 2]
    ax.bar(x - 0.18, fv_est, 0.36, label="identified", color="C0")
    ax.bar(x + 0.18, fv_true, 0.36, label="sim true", color="C1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in joints])
    ax.set_ylabel("fv [N·m·s/rad]")
    ax.set_title("Viscous friction: identified vs true")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 4) 拟合残差与低速残差
    ax = axes[1, 0]
    ax.bar(x - 0.18, fit_rms, 0.36, label="all speeds RMS", color="C0")
    ax.bar(x + 0.18, low_rms, 0.36, label="low speed (0.05 rad/s) RMS", color="C2")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in joints])
    ax.set_ylabel("residual [N·m]")
    ax.set_title("Friction fit residual per joint")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 5) 换向瞬态示例（J1）：实测摩擦 vs 模型
    ax = axes[1, 1]
    m = rev["joint"] == 1
    ax.plot(rev["t_rel_s"][m], rev["tau_f_nm"][m], label="measured tau_f", color="C0")
    ax.plot(rev["t_rel_s"][m], rev["tau_pred_nm"][m], "--", label="model", color="C3")
    ax.axvline(0.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("time from reversal ramp start [s]")
    ax.set_ylabel("friction torque [N·m]")
    ax.set_title("Reversal transient (J1): +0.1 -> -0.1 rad/s")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(rev["t_rel_s"][m], rev["qd_rad_s"][m], color="C2", lw=1.0, alpha=0.7)
    ax2.set_ylabel("qd [rad/s]", color="C2")
    ax2.tick_params(axis="y", labelcolor="C2")

    # 6) 换向残差 RMS / 峰值
    ax = axes[1, 2]
    ax.bar(x - 0.18, rev_rms, 0.36, label="RMS (±0.1 s window)", color="C0")
    ax.bar(x + 0.18, rev_max, 0.36, label="max |err|", color="C1")
    ax.plot(x, 2.0 * fc_est, "k--", marker="x", lw=1.0, label="2*fc (sign flip bound)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in joints])
    ax.set_ylabel("reversal residual [N·m]")
    ax.set_title("Reversal residual per joint")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7)

    fig.suptitle("Phase 3 - Joint friction identification", fontsize=12)
    fig.tight_layout()
    out = run_dir / "friction_fit.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

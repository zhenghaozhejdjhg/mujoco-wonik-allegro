"""绘制重力/负载辨识结果图。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PKG_ROOT / "runs" / "phase3" / "identify_gravity"


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    val = np.genfromtxt(run_dir / "heldout_validation.csv", delimiter=",", names=True)
    samples = np.genfromtxt(run_dir / "samples.csv", delimiter=",", names=True)
    payload_path = run_dir / "payload_samples.csv"
    payload = np.genfromtxt(payload_path, delimiter=",", names=True) if payload_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    colors = plt.cm.tab10(np.linspace(0, 1, 7))
    x = np.arange(7)

    # 1) 预测 vs 真实（留出姿态）
    ax = axes[0, 0]
    for j in range(1, 8):
        m = val["joint"] == j
        ax.scatter(val["tau_true_nm"][m], val["tau_pred_nm"][m], s=14, alpha=0.75,
                   color=colors[j - 1], label=f"J{j}")
    lo = min(val["tau_true_nm"].min(), val["tau_pred_nm"].min()) - 1
    hi = max(val["tau_true_nm"].max(), val["tau_pred_nm"].max()) + 1
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("true gravity torque [N·m]")
    ax.set_ylabel("predicted gravity torque [N·m]")
    ax.set_title(f"Held-out validation (RMS={summary['heldout_rms_nm']:.4f} N·m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    # 2) 每关节误差
    ax = axes[0, 1]
    rms = np.array(summary["heldout_per_joint_rms_nm"])
    mx = np.array(summary["heldout_per_joint_max_nm"])
    ax.bar(x - 0.18, rms, 0.36, label="RMS", color="C0")
    ax.bar(x + 0.18, mx, 0.36, label="max |err|", color="C1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in range(1, 8)])
    ax.set_ylabel("torque error [N·m]")
    ax.set_title("Held-out torque prediction error per joint")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 3) 双向接近半宽（静摩擦影响）
    ax = axes[1, 0]
    hw_mean = [samples["half_width_nm"][samples["joint"] == j].mean() for j in range(1, 8)]
    ax.bar(x, hw_mean, color="C2")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in range(1, 8)])
    ax.set_ylabel("half width [N·m]")
    ax.set_title("Bidirectional holding torque half-width (static friction)")
    ax.grid(True, axis="y", alpha=0.3)

    # 4) 负载（pin）差分辨识
    ax = axes[1, 1]
    if payload is not None and "payload_identification" in summary:
        pi = summary["payload_identification"]
        for j in range(1, 8):
            m = payload["joint"] == j
            ax.scatter(payload["delta_tau_nm"][m], payload["delta_pred_nm"][m], s=18, alpha=0.75,
                       color=colors[j - 1], label=f"J{j}")
        lo = min(payload["delta_tau_nm"].min(), payload["delta_pred_nm"].min()) - 0.2
        hi = max(payload["delta_tau_nm"].max(), payload["delta_pred_nm"].max()) + 0.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("measured delta torque (pin - no pin) [N·m]")
        ax.set_ylabel("predicted delta torque [N·m]")
        ax.set_title("Payload identification by pin/no-pin holding torque difference")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        ax.text(0.02, 0.97,
                f"mass est {pi['mass_est_kg']:.5f} kg (true {pi['mass_true_kg']:.5f})\n"
                f"COM err {pi['com_err_mm']:.2f} mm, fit RMS {pi['fit_rms_nm']:.4f} N·m",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    else:
        ax.text(0.5, 0.5, "payload_samples.csv not found", ha="center", va="center")
        ax.set_axis_off()

    fig.suptitle("Phase 3 - Gravity & load identification", fontsize=12)
    fig.tight_layout()
    out = run_dir / "gravity_validation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

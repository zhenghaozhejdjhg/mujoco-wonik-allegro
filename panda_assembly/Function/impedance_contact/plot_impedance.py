"""绘制力矩接口阻抗控制（恒力接触）结果图。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PKG_ROOT / "runs" / "phase4" / "impedance_contact"


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    runs = {r["name"]: r for r in summary["runs"]}
    fd = summary["target_force_n"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    for i, name in enumerate(["flat", "slope", "undulation"]):
        ax = axes[i // 2, i % 2]
        d = np.genfromtxt(run_dir / f"impedance_{name}.csv", delimiter=",", names=True)
        r = runs[name]
        ax.plot(d["t_s"], d["force_n_n"], color="C0", lw=1.4, label="normal force")
        ax.axhline(fd, color="k", ls="--", lw=1, label="target 5 N")
        ax.axvline(2.9, color="gray", ls=":", lw=1)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("normal force [N]")
        ax.set_title(f"{name}: peak={r['peak_force_n']:.2f} N, MAE={r['steady_mae_n']:.3f} N, "
                     f"loss={r['contact_loss_s']:.3f} s")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_ylim(-0.5, max(8.0, r["peak_force_n"] + 1.5))

    # 汇总柱状图
    ax = axes[1, 1]
    names = ["flat", "slope", "undulation"]
    x = np.arange(3)
    mae = [runs[n]["steady_mae_n"] for n in names]
    peak = [runs[n]["peak_force_n"] for n in names]
    ax.bar(x - 0.18, peak, 0.36, label="peak force [N]", color="C1")
    ax.bar(x + 0.18, mae, 0.36, label="steady MAE [N]", color="C0")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("force [N]")
    ax.set_title("Impedance metrics summary")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    bc = summary["bias_check"]
    ax.text(0.02, 0.97,
            f"bias check: gravity RMS={bc['gravity_model_rms_nm']:.4f} N·m\n"
            f"free-space drift={bc['free_space_hold_drift_mm']:.4f} mm",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", alpha=0.85))

    fig.suptitle("Phase 4 - Torque-interface impedance control (identified dynamics bias h_hat)",
                 fontsize=12)
    fig.tight_layout()
    out = run_dir / "impedance_force.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

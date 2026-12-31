"""绘制位置接口导纳控制（恒力接触）结果图。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PKG_ROOT / "runs" / "phase4" / "admittance_contact"


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    runs = {r["name"]: r for r in summary["runs"]}
    fd = summary["target_force_n"]

    def load(name: str):
        return np.genfromtxt(run_dir / f"admittance_{name}.csv", delimiter=",", names=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    panels = [("flat", axes[0, 0]), ("slope", axes[0, 1]), ("undulation", axes[1, 0])]
    for name, ax in panels:
        d = load(name)
        r = runs[name]
        ax.plot(d["t_s"], d["force_n_n"], color="C0", lw=1.4, label="normal force")
        ax.axhline(fd, color="k", ls="--", lw=1, label="target 5 N")
        ax.axvline(2.7, color="gray", ls=":", lw=1)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("normal force [N]")
        ax.set_title(f"{name}: peak={r['peak_force_n']:.2f} N, MAE={r['steady_mae_n']:.3f} N, "
                     f"loss={r['contact_loss_s']:.3f} s")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_ylim(-0.5, max(7.5, r["peak_force_n"] + 1.5))

    ax = axes[1, 1]
    for name, label, color in [("flat", "flat baseline (Kd=0, smax=8 mm)", "C0"),
                               ("flat_spring", "flat spring (Kd=200 N/m)", "C1"),
                               ("flat_clamp", "flat clamp (smax=1 mm)", "C3")]:
        d = load(name)
        r = runs[name]
        ax.plot(d["t_s"], d["force_n_n"], color=color, lw=1.4,
                label=f"{label}: MAE={r['steady_mae_n']:.3f} N")
    ax.axhline(fd, color="k", ls="--", lw=1)
    ax.axvline(2.7, color="gray", ls=":", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("normal force [N]")
    ax.set_title("Admittance checks: spring term & displacement clamp")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")

    fig.suptitle("Phase 4 - Position-interface admittance control (identified gravity/friction FF)",
                 fontsize=12)
    fig.tight_layout()
    out = run_dir / "admittance_force.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

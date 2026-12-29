"""绘制拖动与释放响应图。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PKG_ROOT / "runs" / "phase3" / "drag_test"


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    configs = summary["configs"]
    t_rel = summary["force"]["release_time_s"]
    colors = {"gravity_only": "C0", "friction_half": "C1", "friction_full": "C3",
              "friction_damping": "C2"}
    labels = {
        "gravity_only": "gravity only (α=0, D=0)",
        "friction_half": "friction half (α=0.5, D=0)",
        "friction_full": "friction full (α=1, D=0)",
        "friction_damping": "friction + damping (α=1, D=15)",
    }

    data = {}
    for c in configs:
        data[c["name"]] = np.genfromtxt(run_dir / c["csv"], delimiter=",", names=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))

    # 1) 外力脉冲
    ax = axes[0, 0]
    d0 = data["gravity_only"]
    ax.plot(d0["t_s"], d0["force_n"], color="k", lw=1.6)
    ax.axvline(t_rel, color="gray", ls=":", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("external force [N]")
    ax.set_title(f"Tip force pulse (-z, F0={summary['force']['magnitude_n']:.1f} N)")
    ax.grid(True, alpha=0.3)

    # 2) 销尖速度
    ax = axes[0, 1]
    for c in configs:
        d = data[c["name"]]
        ax.plot(d["t_s"], d["tip_speed_m_s"], color=colors.get(c["name"], "C7"), lw=1.5,
                label=labels.get(c["name"], c["name"]))
    ax.axvline(t_rel, color="gray", ls=":", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tip speed [m/s]")
    ax.set_title("Tip speed response")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

    # 3) 销尖高度
    ax = axes[0, 2]
    for c in configs:
        d = data[c["name"]]
        ax.plot(d["t_s"], d["tip_z_m"], color=colors.get(c["name"], "C7"), lw=1.5,
                label=labels.get(c["name"], c["name"]))
    ax.axvline(t_rel, color="gray", ls=":", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tip z [m]")
    ax.set_title("Tip height response (drag lowers the pin)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

    x = np.arange(len(configs))
    names = [labels.get(c["name"], c["name"]).split(" (")[0] for c in configs]
    bar_colors = [colors.get(c["name"], "C7") for c in configs]

    # 4) 起动外力
    ax = axes[1, 0]
    vals = [c["breakaway_force_n"] for c in configs]
    ax.bar(x, vals, color=bar_colors)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("breakaway force [N]")
    ax.set_title("Breakaway force (tip speed > 2 mm/s)")
    ax.grid(True, axis="y", alpha=0.3)

    # 5) 稳态速度
    ax = axes[1, 1]
    vals = [c["steady_tip_speed_m_s"] for c in configs]
    ax.bar(x, vals, color=bar_colors)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("mean tip speed [m/s]")
    ax.set_title("Steady tip speed (last 0.15 s of hold)")
    ax.grid(True, axis="y", alpha=0.3)

    # 6) 撤力后漂移
    ax = axes[1, 2]
    vals = [c["post_release_drift_m"] for c in configs]
    ax.bar(x, vals, color=bar_colors)
    for i, (c, v) in enumerate(zip(configs, vals)):
        st = c["post_release_settle_time_s"]
        txt = f"{v:.3f} m\n" + (f"settle {st:.2f} s" if st >= 0 else "not settled")
        ax.text(i, v, txt, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("drift after release [m]")
    ax.set_title(f"Post-release drift (window {summary['force']['post_window_s']:.1f} s)")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Phase 3 - Drag & release: gravity-only vs friction compensation + damping",
                 fontsize=12)
    fig.tight_layout()
    out = run_dir / "drag_response.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

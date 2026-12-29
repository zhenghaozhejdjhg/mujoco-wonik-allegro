"""读取 compare_solvers C++ 命令的输出，用 Matplotlib 画对比图。

由 panda_compare_solvers.exe 自动调用，也可手动执行：

    py panda_assembly/Function/compare_solvers/plot_compare.py [输出目录]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PKG_ROOT / "runs" / "phase2" / "compare_solvers"

METHOD_COLORS = {
    "cod": "C0",
    "dls": "C1",
    "adaptive_dls": "C2",
    "nullspace": "C3",
    "qp": "C4",
}
METHOD_STYLES = {
    "cod": "-",
    "dls": "--",
    "adaptive_dls": "-.",
    "nullspace": ":",
    "qp": "-",
}
SCENARIO_TITLES = {
    "normal": "normal pose: horizontal circle r=0.08 m, 4.0 s",
    "stretch": "stretching: +0.132 m along x toward reach boundary, 4.0 s",
    "near_limit": "near joint limit: joint4 pushed past upper limit, 3.0 s",
    "unreachable": "briefly unreachable target: +0.145 m along x, 2.6 s",
}


def load_trial(run_dir: Path, scenario: str, method: str) -> dict | None:
    path = run_dir / "logs" / f"{scenario}__{method}.csv"
    if not path.exists():
        return None
    log = np.genfromtxt(path, delimiter=",", names=True)
    if log.shape == () or log.dtype.names is None:
        return None
    dq = np.column_stack([log[f"dq_j{i}"] for i in range(1, 8)])
    return {
        "t": log["t_s"],
        "pos_mm": log["pos_err_mm"],
        "ori_deg": log["ori_err_deg"],
        "sigma_min": log["sigma_min"],
        "damping": log["damping_used"],
        "dq_max": np.abs(dq).max(axis=1),
        "cmd_margin": log["cmd_min_margin_rad"],
    }


def main() -> int:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    scenarios = summary["scenarios"]
    methods = summary["methods"]
    labels = {m["name"]: m["label"] for m in methods}
    trials = {(t["scenario"], t["method"]): t for t in summary["trials"]}

    # ---- 1) 总览柱状对比图 ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    panels = [
        ("rms_pos_err_mm", "RMS position error [mm]", "log"),
        ("peak_abs_dq_rad_s", "Peak |dq| [rad/s]", "log"),
        ("min_cmd_limit_margin_rad", "Min command limit margin [rad]", "symlog"),
        ("mean_solver_us", "Mean solver time [us]", "log"),
    ]
    x = np.arange(len(scenarios))
    width = 0.8 / len(methods)
    for ax, (key, title, scale) in zip(axes.flat, panels):
        for j, m in enumerate(methods):
            vals = [trials[(sc["name"], m["name"])][key] for sc in scenarios]
            ax.bar(
                x + (j - (len(methods) - 1) / 2.0) * width,
                vals,
                width,
                label=m["label"],
                color=METHOD_COLORS.get(m["name"]),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([sc["name"] for sc in scenarios])
        ax.set_title(title)
        if scale == "log":
            ax.set_yscale("log")
        elif scale == "symlog":
            ax.set_yscale("symlog", linthresh=0.1)
        if key == "min_cmd_limit_margin_rad":
            ax.axhline(0.0, color="k", lw=0.8, ls="--")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Phase 2 - inverse solver comparison (4 scenarios x 5 methods)", fontsize=12)
    fig.tight_layout()
    fig.savefig(run_dir / "comparison_bars.png", dpi=140)
    plt.close(fig)
    print("[plot] comparison_bars.png")

    # ---- 2) 每个场景的时间序列对比 ----
    for sc in scenarios:
        name = sc["name"]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        ax_err, ax_sigma, ax_dq, ax_margin = axes.flat
        for m in methods:
            data = load_trial(run_dir, name, m["name"])
            if data is None:
                continue
            color = METHOD_COLORS.get(m["name"])
            ls = METHOD_STYLES.get(m["name"], "-")
            kw = {"color": color, "ls": ls, "lw": 1.4, "label": m["label"]}
            ax_err.plot(data["t"], np.maximum(data["pos_mm"], 1e-6), **kw)
            ax_sigma.plot(data["t"], np.maximum(data["sigma_min"], 1e-6), **kw)
            ax_dq.plot(data["t"], np.maximum(data["dq_max"], 1e-6), **kw)
            ax_margin.plot(data["t"], data["cmd_margin"], **kw)

        ax_err.set_yscale("log")
        ax_err.set_title("Position error [mm]")
        ax_sigma.set_yscale("log")
        ax_sigma.set_title("Normalized J min singular value")
        ax_dq.set_yscale("log")
        ax_dq.set_title("Max |dq| command [rad/s]")
        ax_margin.axhline(0.0, color="k", lw=0.8, ls="--")
        ax_margin.set_title("Min command joint-limit margin [rad]")
        for ax in axes.flat:
            ax.set_xlabel("t [s]")
            ax.grid(True, alpha=0.3)
        ax_err.legend(fontsize=8)
        fig.suptitle(f"Phase 2 - scenario [{name}]: {SCENARIO_TITLES.get(name, name)}", fontsize=11)
        fig.tight_layout()
        fig.savefig(run_dir / f"scenario_{name}.png", dpi=140)
        plt.close(fig)
        print(f"[plot] scenario_{name}.png")

    # ---- 3) 自适应 DLS：阻尼随最小奇异值变化 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for sc in scenarios:
        data = load_trial(run_dir, sc["name"], "adaptive_dls")
        if data is None:
            continue
        order = np.argsort(data["sigma_min"])
        ax.plot(
            np.maximum(data["sigma_min"][order], 1e-6),
            data["damping"][order],
            lw=1.6,
            label=sc["name"],
        )
    ax.set_xscale("log")
    ax.set_xlabel("min singular value of normalized J (log)")
    ax.set_ylabel("adaptive damping lambda")
    ax.set_title("Adaptive DLS: lambda(sigma_min)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "adaptive_damping.png", dpi=140)
    plt.close(fig)
    print("[plot] adaptive_damping.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

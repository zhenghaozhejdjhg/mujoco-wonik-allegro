"""BC 预热后 PPO 微调的健康检查：对比 BC 模型与微调后模型的评估表现。

输出 rl/_out_check.txt
"""
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # rl/（共享 ppo.py）
sys.path.insert(0, HERE)                    # rl/grasp/（本地模块）

from grasp_env import GraspEnv  # noqa: E402
from ppo import PPOAgent  # noqa: E402

OUT = os.path.join(HERE, "_out_check.txt")
CKPT_DIR = os.path.join(HERE, "checkpoints")

lines = []


def log(s):
    lines.append(s)
    print(s)


def eval_ckpt(path, n=10, label=""):
    """加载 checkpoint，跑 n 回合确定性评估。"""
    env = GraspEnv(horizon=300, render=False)
    agent = PPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim)
    if not os.path.exists(path):
        log("  [缺失] %s" % path)
        return
    agent.load(path)

    succ = 0
    lifts, lens, rews = [], [], []
    for _ in range(n):
        o = env.reset()
        done = trunc = False
        R = 0.0
        k = 0
        while not (done or trunc):
            a = agent.act(o, deterministic=True)
            o, r, done, trunc, info = env.step(a)
            R += r
            k += 1
        succ += int(info["success"])
        lifts.append(info["lift"])
        lens.append(k)
        rews.append(R)
    log("  %-14s succ=%2d/%d  lift mean=%+.4f max=%+.4f  "
        "len=%3.0f  R=%+7.2f" % (
            label, succ, n, np.mean(lifts), np.max(lifts),
            np.mean(lens), np.mean(rews)))


def main():
    log("=== 模型评估对比（确定性策略, 10 回合）===")
    eval_ckpt(os.path.join(CKPT_DIR, "ppo_grasp_bc.npz"), label="BC 预热")
    eval_ckpt(os.path.join(CKPT_DIR, "ppo_grasp.npz"), label="PPO 微调")

    log("")
    log("=== log_std 对比 ===")
    for name in ("ppo_grasp_bc.npz", "ppo_grasp.npz"):
        p = os.path.join(CKPT_DIR, name)
        if os.path.exists(p):
            z = np.load(p)
            ls = z["log_std"]
            log("  %-18s log_std mean=%+.3f  std=%.3f" % (
                name, float(ls.mean()), float(np.exp(ls.mean()))))

    io.open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

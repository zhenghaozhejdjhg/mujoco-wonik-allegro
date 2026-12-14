"""
演示已训练好的 UR5e 到达策略（PD 模式，带可视化）。

用法：
    python rl/demo.py                       # 加载默认模型，固定目标演示
    python rl/demo.py --random              # 每回合随机目标演示
    python rl/demo.py --episodes 5          # 演示 5 回合
    python rl/demo.py --ckpt path.npz       # 指定模型
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from reach_env import ReachEnv
from ppo import PPOAgent

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_XML = os.path.join(ROOT, "model", "universal-robots-ur5e", "universal-robots-ur5e.xml")
DEFAULT_CKPT = os.path.join(HERE, "checkpoints", "ppo_reach.npz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--random", action="store_true", help="每回合随机目标")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--render", action="store_true", help="开启 MuJoCo 可视化")
    args = parser.parse_args()

    env = ReachEnv(
        xml_path=MODEL_XML,
        target=None if args.random else np.array([0.5, 0.2, 0.35]),
        control_mode="pd",
        render=args.render,
    )
    agent = PPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim)
    agent.load(args.ckpt)

    print(f"模型: {args.ckpt}")
    print(f"目标: {'随机' if args.random else '固定 [0.5, 0.2, 0.35]'}")
    print(f"可视化: {'开' if args.render else '关'}\n")

    for ep in range(args.episodes):
        obs = env.reset()
        done = truncated = False
        total_reward = 0.0
        t = 0
        while not (done or truncated):
            action = agent.act(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            t += 1
            if args.render:
                env.render()
            if t % 20 == 0:
                print(f"  ep{ep} step {t:3d}  dist={info['dist']:.3f}  "
                      f"eef={np.round(info['eef'],3)}  target={np.round(info['target'],3)}")

        status = "✅ 到达" if info["success"] else "❌ 未到达"
        print(f"[回合 {ep}] 步数={t}  总奖励={total_reward:.1f}  "
              f"最终距离={info['dist']:.3f}  {status}\n")

    env.close()
    print("演示结束")


if __name__ == "__main__":
    main()

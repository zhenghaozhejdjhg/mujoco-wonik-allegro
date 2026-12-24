"""
演示 Shadow Hand 掌内立方体再定向。

用法：
    py rl/inhand/demo_inhand.py                           # 加载默认 checkpoint + 可视化
    py rl/inhand/demo_inhand.py --no-render --episodes 3  # 无窗口跑 3 回合
    py rl/inhand/demo_inhand.py --zero-action             # 零动作基线（方块静止）
    py rl/inhand/demo_inhand.py --continuous              # 对照组：连续高斯动作

说明：回合在「掉落 / 8 秒未达成当前目标 / 连续 50 个目标 / 600 步」时结束。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

# 任务文件在 rl/inhand/，共享的 ppo.py 在上一级 rl/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inhand_env import InHandEnv, quat_angle, canon_quat, CTRL_DT
from ppo import PPOAgent, PPOAgentDiscrete, PPOAgentLSTMDiscrete

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="",
                        help="默认按动作类型取 checkpoints/ppo_inhand_discrete.npz 或 ppo_inhand.npz")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--goal-mode", choices=["yaw", "3d"], default="3d")
    parser.add_argument("--goal-angle", type=float, default=1.0)
    parser.add_argument("--min-gap", type=float, default=0.25,
                        help="目标角至少比容差大多少 rad（演示默认 0.25，转动更明显；"
                             "训练默认 0.05）")
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--goal-time", type=float, default=8.0,
                        help="每个目标的最长时间（秒，默认 8 = 论文设定；"
                             "调大可在单回合内看到更长的连续尝试）")
    parser.add_argument("--slow", type=float, default=1.0,
                        help="慢放倍数（2 = 半速，便于看清瞬时转动）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--zero-action", action="store_true", help="不加载策略，零动作基线")
    parser.add_argument("--continuous", action="store_true",
                        help="用连续高斯动作（默认论文原版：每维 11 个 bin 的离散动作）")
    parser.add_argument("--lstm", action="store_true",
                        help="加载 LSTM 策略（自动用 1 帧观测 + 上一步动作）")
    parser.add_argument("--history", type=int, default=None,
                        help="观测历史帧数（默认：MLP=4，LSTM=1；旧版 65 维 checkpoint 用 0）")
    args = parser.parse_args()

    np.random.seed(args.seed)
    action_mode = "continuous" if args.continuous else "discrete"
    history_len = args.history if args.history is not None else (1 if args.lstm else 4)
    env = InHandEnv(
        goal_mode=args.goal_mode,
        goal_angle=args.goal_angle,
        horizon=args.horizon,
        goal_steps_limit=max(1, int(round(args.goal_time / CTRL_DT))),
        action_mode=action_mode,
        history_len=history_len,
        goal_min_gap=args.min_gap,
        render=not args.no_render,
        seed=args.seed,
    )

    if args.continuous:
        ckpt_name = "ppo_inhand.npz"
    elif args.lstm:
        ckpt_name = "ppo_inhand_lstm.npz"
    else:
        ckpt_name = "ppo_inhand_discrete.npz"
    ckpt = args.ckpt or os.path.join(CKPT_DIR, ckpt_name)

    agent = None
    if not args.zero_action:
        if args.continuous:
            agent = PPOAgent(env.obs_dim, env.action_dim)
        elif args.lstm:
            agent = PPOAgentLSTMDiscrete(env.obs_dim, env.action_dim, n_bins=env.n_bins)
        else:
            agent = PPOAgentDiscrete(env.obs_dim, env.action_dim, n_bins=env.n_bins)
        if os.path.exists(ckpt):
            try:
                agent.load(ckpt)
                print(f"已加载策略: {ckpt}")
            except ValueError as exc:
                print(f"加载失败：{exc}")
                print("提示：手腕锁死后动作为 18 维，旧的 20 维模型不再兼容，需重新训练；"
                      "当前改用随机策略演示。")
        else:
            print(f"未找到 {ckpt}，使用随机初始化策略（仅用于跑通流程）")

    for ep in range(args.episodes):
        obs = env.reset()
        q0 = canon_quat(env._cube_quat().copy())
        hc = agent.init_state() if (agent is not None and args.lstm) else None
        done = truncated = False
        rew = 0.0
        steps = 0
        while not (done or truncated):
            t_start = time.perf_counter()
            if args.zero_action:
                if args.continuous:
                    action = np.zeros(env.action_dim, dtype=np.float32)
                else:
                    action = np.full(env.action_dim, env.n_bins // 2, dtype=np.int64)
            elif args.lstm:
                action, hc = agent.act(obs, hc, deterministic=True)
            else:
                action = agent.act(obs, deterministic=True)
            obs, r, done, truncated, info = env.step(action)
            rew += r
            steps += 1
            rot = quat_angle(canon_quat(env._cube_quat()), q0)
            if steps % 25 == 0:
                print(f"  ep={ep} step={steps:3d}  d={info['d']:.3f}  "
                      f"rot={np.degrees(rot):+6.1f}°  goals={info['goals']}  "
                      f"h={info['cube_height']:+.3f}")
            # 渲染时按真实时间播放（每个 RL 步 = 80 ms 仿真时间）
            if not args.no_render:
                step_dt = (env.n_substeps * env.model.opt.timestep
                           * max(1.0, args.slow))
                remain = step_dt - (time.perf_counter() - t_start)
                if remain > 0:
                    time.sleep(remain)
        print(f"[回合 {ep}] steps={steps}  reward={rew:.2f}  "
              f"goals={info['goals']}  rot={np.degrees(rot):+.1f}°  "
              f"dropped={info['dropped']}  truncated={truncated}")

    # 演示结束后保持窗口几秒，方便观察最终握持状态
    if not args.no_render and env._viewer is not None:
        print("演示结束，窗口保持 5 秒（可直接关闭窗口退出）")
        t_end = time.time() + 5.0
        while time.time() < t_end and env._viewer is not None:
            env.sync_viewer(force=True)
            time.sleep(1.0 / 60.0)

    env.close()


if __name__ == "__main__":
    main()

"""
训练 Shadow Hand 掌内立方体再定向（PPO，OpenAI 2018 环境）。

用法：
    py rl/inhand/train_inhand.py              # 默认：先 yaw 课程，20 万步后切 3D
    py rl/inhand/train_inhand.py --total 400000
    py rl/inhand/train_inhand.py --goal-mode 3d --goal-angle 1.0
    py rl/inhand/train_inhand.py --switch-at 0   # 关闭课程，全程 yaw

训练完成后保存：
    rl/inhand/checkpoints/ppo_inhand_discrete.npz   （离散动作权重）
    rl/inhand/checkpoints/inhand_metrics_discrete.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

# 任务文件在 rl/inhand/，共享的 ppo.py 在上一级 rl/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inhand_env import InHandEnv
from ppo import PPOAgent, PPOAgentDiscrete

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")


def compute_gae(rewards, values, dones, gamma, lam):
    """广义优势估计 GAE(λ)。"""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last_adv = 0.0
    for t in reversed(range(T)):
        next_value = 0.0 if dones[t] else (values[t + 1] if t + 1 < T else 0.0)
        delta = rewards[t] + gamma * next_value - values[t]
        adv[t] = last_adv = delta + gamma * lam * last_adv
    ret = adv + values
    return adv, ret


def rollout(env, agent, horizon):
    """采集一整条回合轨迹。"""
    obs_list, act_list, logp_list, rew_list, val_list, dones = [], [], [], [], [], []
    obs = env.reset()
    done = truncated = False
    goals = 0
    dropped = False
    while not (done or truncated):
        act, logp, value = agent.sample(obs)
        next_obs, reward, done, truncated, info = env.step(act)

        obs_list.append(obs)
        act_list.append(act)
        logp_list.append(logp)
        rew_list.append(reward)
        val_list.append(value)
        dones.append(done or truncated)

        goals = info["goals"]
        dropped = info["dropped"]
        obs = next_obs

    last_value = 0.0 if done else float(agent.critic.forward(obs[None, :])[0, 0])

    rewards = np.array(rew_list, dtype=np.float64)
    values = np.array(val_list + [last_value], dtype=np.float64)
    dones_arr = np.array(dones, dtype=np.float64)
    adv, ret = compute_gae(rewards, values[:-1], dones_arr, agent.gamma, agent.lam)

    return {
        "obs": np.array(obs_list, dtype=np.float32),
        "act": np.array(act_list, dtype=np.float32),
        "logp": np.array(logp_list, dtype=np.float32),
        "adv": adv.astype(np.float32),
        "ret": ret.astype(np.float32),
        "reward_sum": float(rewards.sum()),
        "length": len(rewards),
        "goals": goals,
        "dropped": dropped,
    }


def evaluate(env, agent, n_episodes=3):
    """确定性评估：平均每回合达成的目标数 / 平均回报 / 掉落率。"""
    total_goals = total_rew = 0.0
    drops = 0
    for _ in range(n_episodes):
        obs = env.reset()
        done = truncated = False
        rew = 0.0
        while not (done or truncated):
            action = agent.act(obs, deterministic=True)
            obs, r, done, truncated, info = env.step(action)
            rew += r
        total_goals += info["goals"]
        total_rew += rew
        drops += int(info["dropped"])
    return total_goals / n_episodes, total_rew / n_episodes, drops / n_episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=400_000, help="总交互步数")
    parser.add_argument("--horizon", type=int, default=600, help="每回合最多 RL 步")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=2048, help="每轮 rollout 步数")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=10, help="每 N 轮评估一次")
    parser.add_argument("--goal-mode", choices=["yaw", "3d"], default="yaw")
    parser.add_argument("--goal-angle", type=float, default=1.57,
                        help="第一阶段目标角最终值（rad）")
    parser.add_argument("--angle-start", type=float, default=0.8,
                        help="目标角课程起点（rad，每个阶段从这个值线性升到阶段上限）")
    parser.add_argument("--angle-ramp-steps", type=int, default=150_000,
                        help="目标角从起点升到上限所需的步数")
    parser.add_argument("--tol-start", type=float, default=0.6,
                        help="成功容差课程起点（rad）")
    parser.add_argument("--tol-end", type=float, default=0.4,
                        help="成功容差最终值（论文 0.4 rad）")
    parser.add_argument("--tol-steps", type=int, default=200_000,
                        help="容差从起点收紧到最终值所需的步数")
    parser.add_argument("--switch-at", type=int, default=200_000,
                        help="课程切换步数（0 = 不切换）")
    parser.add_argument("--switch-mode", choices=["yaw", "3d"], default="3d")
    parser.add_argument("--switch-angle", type=float, default=1.0)
    parser.add_argument("--switch-angle-start", type=float, default=0.5,
                        help="3D 阶段目标角课程起点（rad，默认 0.5）")
    parser.add_argument("--init", type=str, default="", help="从指定 checkpoint 初始化")
    parser.add_argument("--continuous", action="store_true",
                        help="用连续高斯动作（默认论文原版：每维 11 个 bin 的离散动作）")
    parser.add_argument("--history", type=int, default=4,
                        help="观测历史帧数（默认 4；0 = 单帧 65 维，用于对照旧 checkpoint）")
    parser.add_argument("--action-penalty", type=float, default=0.005,
                        help="动作变化惩罚系数（默认 0.005；0 = 论文原版无惩罚）")
    parser.add_argument("--mid-bias", type=float, default=0.5,
                        help="离散 logits 对中间 bin 的初始偏置（默认 0.5；0 = 均匀初始化）")
    parser.add_argument("--entropy-start", type=float, default=1e-3,
                        help="熵系数起点（默认 1e-3）")
    parser.add_argument("--entropy-end", type=float, default=1e-4,
                        help="熵系数终点，按总步数线性衰减（默认 1e-4）")
    args = parser.parse_args()

    np.random.seed(args.seed)

    action_mode = "continuous" if args.continuous else "discrete"
    env = InHandEnv(
        goal_mode=args.goal_mode,
        goal_angle=args.angle_start,
        horizon=args.horizon,
        action_mode=action_mode,
        history_len=args.history,
        action_penalty=args.action_penalty,
        render=False,
        seed=args.seed,
    )
    if args.continuous:
        agent = PPOAgent(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            lr=args.lr,
            gamma=0.995,
            epochs=args.epochs,
        )
    else:
        agent = PPOAgentDiscrete(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            n_bins=env.n_bins,
            lr=args.lr,
            gamma=0.995,
            epochs=args.epochs,
            mid_bin_bias=args.mid_bias,
        )
    if args.init:
        agent.load(args.init)
        print(f"已从 {args.init} 加载初始权重")

    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_name = "ppo_inhand.npz" if args.continuous else "ppo_inhand_discrete.npz"
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    metrics_name = "inhand_metrics.json" if args.continuous else "inhand_metrics_discrete.json"

    metrics = {"steps": [], "reward": [], "length": [], "goals": [], "drop": [],
               "goal_angle": [], "goal_tol": [],
               "eval_goals": [], "eval_reward": [], "eval_drop": [],
               "actor_loss": [], "critic_loss": [], "entropy": []}
    total_steps = 0
    it = 0
    switched = args.switch_at <= 0
    best_eval_goals = -1.0
    t0 = time.time()

    print(f"掌内旋转训练  总步数: {args.total}  batch: {args.batch}  seed: {args.seed}")
    print(f"  动作: {action_mode}  "
          + (f"({env.n_bins} bins/维, 论文原版)" if not args.continuous else "(高斯)"))
    print(f"  观测: {env.obs_dim} 维（history_len={env.history_len}, 单帧 {env.base_obs_dim}）")
    print(f"  动作平滑: 变化惩罚={env.action_penalty:g}  中间 bin 偏置="
          f"{args.mid_bias:g}" + ("" if not args.continuous else "（连续模式不使用）"))
    print(f"  目标角: yaw {args.angle_start:.2f} -> {args.goal_angle:.2f} / "
          f"3D {args.switch_angle_start:.2f} -> {args.switch_angle:.2f} "
          f"({args.angle_ramp_steps} 步/阶段)")
    print(f"  容差:   {args.tol_start:.2f} -> {args.tol_end:.2f} "
          f"({args.tol_steps} 步/阶段)")
    print(f"  熵系数: {args.entropy_start:g} -> {args.entropy_end:g} "
          f"({args.total} 步线性衰减)")
    print(f"  课程切换: {args.switch_at} 步 -> {args.switch_mode} "
          f"angle {args.switch_angle_start:.2f} -> {args.switch_angle:.2f}")

    while total_steps < args.total:
        if not switched and total_steps >= args.switch_at:
            env.set_goal_mode(args.switch_mode)
            switched = True
            # 切换目标后评估标准变了，重置最优值，否则 3D 阶段即使有进步
            # 也永远比不过 yaw 阶段的 eval_goals，checkpoint 不会被更新。
            best_eval_goals = -1.0
            # 保留 yaw 阶段的最优模型，避免被 3D 阶段的 checkpoint 覆盖
            yaw_name = ("ppo_inhand_yaw.npz" if args.continuous
                        else "ppo_inhand_discrete_yaw.npz")
            yaw_path = os.path.join(CKPT_DIR, yaw_name)
            if os.path.exists(ckpt_path):
                shutil.copyfile(ckpt_path, yaw_path)
            else:
                agent.save(yaw_path)
            print(f"[课程] steps={total_steps} 切换目标: {args.switch_mode}  "
                  f"yaw 最优模型已存为 {yaw_name}")

        # ---- 课程退火：目标角线性升、容差线性收紧（每阶段重新开始） ----
        phase_start = args.switch_at if switched else 0
        phase_max = args.switch_angle if switched else args.goal_angle
        phase_min = args.switch_angle_start if switched else args.angle_start
        ramp = min(1.0, max(0.0, (total_steps - phase_start) / max(1, args.angle_ramp_steps)))
        env.set_goal_angle(phase_min + (phase_max - phase_min) * ramp)
        tol_p = min(1.0, max(0.0, (total_steps - phase_start) / max(1, args.tol_steps)))
        env.set_goal_tol(args.tol_start + (args.tol_end - args.tol_start) * tol_p)

        trajs = []
        batch_steps = 0
        while batch_steps < args.batch:
            tr = rollout(env, agent, args.horizon)
            trajs.append(tr)
            batch_steps += tr["length"]

        info = agent.train(trajs)
        total_steps += batch_steps
        it += 1

        # 熵系数线性退火：从探索逐步转向确定性动作
        ent_p = min(1.0, total_steps / max(1, args.total))
        agent.entropy_coef = args.entropy_start + (args.entropy_end - args.entropy_start) * ent_p

        avg_reward = float(np.mean([t["reward_sum"] for t in trajs]))
        avg_len = float(np.mean([t["length"] for t in trajs]))
        avg_goals = float(np.mean([t["goals"] for t in trajs]))
        drop_rate = float(np.mean([t["dropped"] for t in trajs]))

        eval_goals = eval_reward = eval_drop = float("nan")
        if it % args.eval_every == 0:
            eval_goals, eval_reward, eval_drop = evaluate(env, agent)
            if eval_goals > best_eval_goals:
                best_eval_goals = eval_goals
                agent.save(ckpt_path)

        metrics["steps"].append(total_steps)
        metrics["reward"].append(avg_reward)
        metrics["length"].append(avg_len)
        metrics["goals"].append(avg_goals)
        metrics["drop"].append(drop_rate)
        metrics["goal_angle"].append(float(env.goal_angle))
        metrics["goal_tol"].append(float(env.goal_tol))
        metrics["eval_goals"].append(eval_goals)
        metrics["eval_reward"].append(eval_reward)
        metrics["eval_drop"].append(eval_drop)
        metrics["actor_loss"].append(info["actor_loss"])
        metrics["critic_loss"].append(info["critic_loss"])
        metrics["entropy"].append(info["entropy"])

        el = time.time() - t0
        print(f"[{it:3d}] steps={total_steps:7d}  rew={avg_reward:7.2f}  len={avg_len:5.1f}  "
              f"goals={avg_goals:4.1f}  drop={drop_rate:4.2f}  "
              f"ang={env.goal_angle:4.2f} tol={env.goal_tol:4.2f}  "
              f"a_loss={info['actor_loss']:6.3f}  c_loss={info['critic_loss']:7.3f}  "
              f"ent={info['entropy']:5.2f}  {el:5.1f}s")
        if not np.isnan(eval_goals):
            print(f"       [评估] goals={eval_goals:.1f}  rew={eval_reward:.1f}  "
                  f"drop={eval_drop:.2f}  (best={best_eval_goals:.1f})")

    if best_eval_goals < 0:
        agent.save(ckpt_path)

    with open(os.path.join(CKPT_DIR, metrics_name), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"训练完成，最优模型已保存到 {ckpt_path}  (eval_goals={best_eval_goals:.1f})")


if __name__ == "__main__":
    main()

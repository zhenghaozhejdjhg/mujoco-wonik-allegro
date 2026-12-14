"""
训练 UR5e 定点到达任务（PPO）。

用法：
    python rl/train.py                 # 用默认参数训练（目标点固定）
    python rl/train.py --random        # 目标点每回合随机
    python rl/train.py --total 200000 --seed 1

训练完成后保存：
    rl/checkpoints/ppo_reach.npz   （模型权重）
    rl/checkpoints/metrics.json    （训练曲线）
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from reach_env import ReachEnv
from ppo import PPOAgent

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_XML = os.path.join(ROOT, "model", "universal-robots-ur5e", "universal-robots-ur5e.xml")
CKPT_DIR = os.path.join(HERE, "checkpoints")


def compute_gae(rewards, values, dones, gamma, lam):
    """广义优势估计 GAE(λ)。rewards/values/dones 为整条轨迹的 numpy 数组。"""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last_adv = 0.0
    last_value = values[-1]
    for t in reversed(range(T)):
        # 终止/截断后的 bootstrap：这里用 value 作为下一状态价值
        next_value = 0.0 if dones[t] else (values[t + 1] if t + 1 < T else 0.0)
        delta = rewards[t] + gamma * next_value - values[t]
        adv[t] = last_adv = delta + gamma * lam * last_adv
    ret = adv + values
    return adv, ret


def rollout(env, agent, gamma, lam, horizon):
    """采集一条轨迹，返回 {obs, act, logp, adv, ret, reward_sum, length, success}。"""
    obs_list, act_list, logp_list, rew_list, val_list, dones = [], [], [], [], [], []
    obs = env.reset()
    done = truncated = False
    success = False
    while not (done or truncated):
        act, logp, value = agent.sample(obs)
        next_obs, reward, done, truncated, info = env.step(act)

        obs_list.append(obs)
        act_list.append(act)
        logp_list.append(logp)
        rew_list.append(reward)
        val_list.append(value)
        dones.append(done or truncated)
        success = success or info["success"]

        obs = next_obs

    # 末端最后一状态的价值（用于 GAE bootstrap）
    last_value = 0.0 if done else float(agent.critic.forward(obs[None, :])[0, 0])

    rewards = np.array(rew_list, dtype=np.float64)
    values = np.array(val_list + [last_value], dtype=np.float64)
    dones_arr = np.array(dones, dtype=np.float64)
    adv, ret = compute_gae(rewards, values[:-1], dones_arr, gamma, lam)

    return {
        "obs": np.array(obs_list, dtype=np.float32),
        "act": np.array(act_list, dtype=np.float32),
        "logp": np.array(logp_list, dtype=np.float32),
        "adv": adv.astype(np.float32),
        "ret": ret.astype(np.float32),
        "reward_sum": float(rewards.sum()),
        "length": len(rewards),
        "success": bool(success),
    }


def evaluate(env, agent, n_episodes=10):
    """确定性评估：返回平均距离、成功率。"""
    dists = []
    successes = 0
    for _ in range(n_episodes):
        obs = env.reset()
        done = truncated = False
        while not (done or truncated):
            action = agent.act(obs, deterministic=True)
            obs, _, done, truncated, info = env.step(action)
        dists.append(info["dist"])
        successes += int(info["success"])
    return float(np.mean(dists)), successes / n_episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=60_000, help="总交互步数")
    parser.add_argument("--random", action="store_true", help="目标点每回合随机")
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=1024, help="每轮 rollout 步数")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=5, help="每 N 轮评估一次")
    args = parser.parse_args()

    np.random.seed(args.seed)

    env = ReachEnv(
        xml_path=MODEL_XML,
        target=None if args.random else np.array([0.5, 0.2, 0.35]),
        horizon=args.horizon,
        control_mode="pd",
        render=False,
    )
    agent = PPOAgent(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        lr=args.lr,
        epochs=args.epochs,
    )

    os.makedirs(CKPT_DIR, exist_ok=True)

    metrics = {"steps": [], "reward": [], "length": [], "success": [],
               "eval_dist": [], "eval_succ": [],
               "actor_loss": [], "critic_loss": [], "entropy": []}
    total_steps = 0
    it = 0
    best_eval_succ = -1.0
    t0 = time.time()

    print(f"目标模式: {'随机' if args.random else '固定 [0.5,0.2,0.35]'}   "
          f"总步数: {args.total}  batch: {args.batch}  seed: {args.seed}")
    while total_steps < args.total:
        # 采集一个 batch 的轨迹
        trajs = []
        batch_steps = 0
        while batch_steps < args.batch:
            tr = rollout(env, agent, agent.gamma, agent.lam, args.horizon)
            trajs.append(tr)
            batch_steps += tr["length"]

        info = agent.train(trajs)
        total_steps += batch_steps
        it += 1

        # 统计
        avg_reward = np.mean([t["reward_sum"] for t in trajs])
        avg_len = np.mean([t["length"] for t in trajs])
        succ_rate = np.mean([t["success"] for t in trajs])

        # 定期确定性评估
        eval_dist = eval_succ = float("nan")
        if it % args.eval_every == 0:
            eval_dist, eval_succ = evaluate(env, agent)
            if eval_succ >= best_eval_succ:
                best_eval_succ = eval_succ
                agent.save(os.path.join(CKPT_DIR, "ppo_reach.npz"))

        metrics["steps"].append(total_steps)
        metrics["reward"].append(avg_reward)
        metrics["length"].append(avg_len)
        metrics["success"].append(succ_rate)
        metrics["eval_dist"].append(eval_dist)
        metrics["eval_succ"].append(eval_succ)
        metrics["actor_loss"].append(info["actor_loss"])
        metrics["critic_loss"].append(info["critic_loss"])
        metrics["entropy"].append(info["entropy"])

        el = time.time() - t0
        print(f"[{it:3d}] steps={total_steps:7d}  "
              f"rew={avg_reward:7.2f}  len={avg_len:5.1f}  succ={succ_rate:5.2f}  "
              f"a_loss={info['actor_loss']:6.3f}  c_loss={info['critic_loss']:7.3f}  "
              f"ent={info['entropy']:5.2f}  {el:5.1f}s")
        if not np.isnan(eval_succ):
            print(f"       [评估] dist={eval_dist:.3f}  succ={eval_succ:.2f}  "
                  f"(best={best_eval_succ:.2f})")

    # 兜底：若从未评估（total 太小），直接保存最后模型
    if best_eval_succ < 0:
        agent.save(os.path.join(CKPT_DIR, "ppo_reach.npz"))

    with open(os.path.join(CKPT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"训练完成，最优模型已保存到 {os.path.join(CKPT_DIR, 'ppo_reach.npz')}  "
          f"(eval_succ={best_eval_succ:.2f})")


if __name__ == "__main__":
    main()

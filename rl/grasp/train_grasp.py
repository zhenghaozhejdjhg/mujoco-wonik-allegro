"""
训练 UR5e + LEAP Hand 抓球任务（PPO）。

用法：
    python rl/grasp/train_grasp.py                     # 默认参数训练
    python rl/grasp/train_grasp.py --total 200000 --seed 1

训练完成后保存：
    rl/grasp/checkpoints/ppo_grasp.npz        （模型权重）
    rl/grasp/checkpoints/grasp_metrics.json   （训练曲线）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# 任务文件在 rl/grasp/，共享的 ppo.py 在上一级 rl/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grasp_env import GraspEnv
from ppo import PPOAgent

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")


def compute_gae(rewards, values, dones, gamma, lam):
    """广义优势估计 GAE(λ)。rewards/values/dones 为整条轨迹的 numpy 数组。"""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last_adv = 0.0
    for t in reversed(range(T)):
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
    """确定性评估：返回平均抬升高度、成功率。"""
    lifts = []
    successes = 0
    for _ in range(n_episodes):
        obs = env.reset()
        done = truncated = False
        while not (done or truncated):
            action = agent.act(obs, deterministic=True)
            obs, _, done, truncated, info = env.step(action)
        lifts.append(info["lift"])
        successes += int(info["success"])
    return float(np.mean(lifts)), successes / n_episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=100_000, help="总交互步数")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=1024, help="每轮 rollout 步数")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=5, help="每 N 轮评估一次")
    parser.add_argument("--init", type=str, default="",
                        help="从指定 checkpoint 初始化（如 BC 预热结果 rl/grasp/checkpoints/ppo_grasp_bc.npz）")
    args = parser.parse_args()

    np.random.seed(args.seed)

    env = GraspEnv(horizon=args.horizon, render=False)
    agent = PPOAgent(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        lr=args.lr,
        epochs=args.epochs,
    )
    if args.init:
        agent.load(args.init)
        print(f"已从 {args.init} 加载初始权重（log_std 均值="
              f"{float(np.mean(agent.log_std)):+.3f}）")

    os.makedirs(CKPT_DIR, exist_ok=True)

    metrics = {"steps": [], "reward": [], "length": [], "success": [],
               "eval_lift": [], "eval_succ": [],
               "actor_loss": [], "critic_loss": [], "entropy": []}
    total_steps = 0
    it = 0
    best_eval_succ = -1.0
    best_eval_lift = -1.0
    t0 = time.time()

    print(f"抓取训练  总步数: {args.total}  batch: {args.batch}  seed: {args.seed}")
    while total_steps < args.total:
        trajs = []
        batch_steps = 0
        while batch_steps < args.batch:
            tr = rollout(env, agent, agent.gamma, agent.lam, args.horizon)
            trajs.append(tr)
            batch_steps += tr["length"]

        info = agent.train(trajs)
        total_steps += batch_steps
        it += 1

        avg_reward = np.mean([t["reward_sum"] for t in trajs])
        avg_len = np.mean([t["length"] for t in trajs])
        succ_rate = np.mean([t["success"] for t in trajs])

        eval_lift = eval_succ = float("nan")
        if it % args.eval_every == 0:
            eval_lift, eval_succ = evaluate(env, agent)
            # 保存判据：先看成功率，成功率相同再看抬升高度。
            #
            # ★ 为什么必须比 lift：成功率只有 0~1 的离散值，一旦某轮达到 1.00，
            #   之后任何一轮只要还是 1.00 就会满足 `>=` 并覆盖保存。实测
            #   （rl/_out_ft3_run.txt）出现过 eval_lift 从 0.191 一路退化到
            #   0.063、成功率却始终 1.00 的情况，结果磁盘上留下的是「抬得
            #   最低」的那个模型。加入 lift 作为次级判据后，只有「成功率更高，
            #   或成功率相同但抬得更高」的模型才会覆盖，退化不再被保存。
            better = (eval_succ > best_eval_succ) or (
                eval_succ == best_eval_succ and eval_lift > best_eval_lift)
            if better:
                best_eval_succ = eval_succ
                best_eval_lift = eval_lift
                agent.save(os.path.join(CKPT_DIR, "ppo_grasp.npz"))

        metrics["steps"].append(total_steps)
        metrics["reward"].append(avg_reward)
        metrics["length"].append(avg_len)
        metrics["success"].append(succ_rate)
        metrics["eval_lift"].append(eval_lift)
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
            print(f"       [评估] lift={eval_lift:.3f}  succ={eval_succ:.2f}  "
                  f"(best_succ={best_eval_succ:.2f} best_lift={best_eval_lift:.3f})")

    if best_eval_succ < 0:
        agent.save(os.path.join(CKPT_DIR, "ppo_grasp.npz"))

    with open(os.path.join(CKPT_DIR, "grasp_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"训练完成，最优模型已保存到 {os.path.join(CKPT_DIR, 'ppo_grasp.npz')}  "
          f"(eval_succ={best_eval_succ:.2f}  eval_lift={best_eval_lift:.3f})")


if __name__ == "__main__":
    main()

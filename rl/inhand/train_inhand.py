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
import multiprocessing as mp
import os
import shutil
import sys
import time

import numpy as np

# 任务文件在 rl/inhand/，共享的 ppo.py 在上一级 rl/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inhand_env import InHandEnv, DEFAULT_XML
from ppo import PPOAgent, PPOAgentDiscrete, PPOAgentLSTMDiscrete
from rollout_worker import init_worker as worker_init, run_episode as worker_episode

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")


def compute_gae(rewards, values, dones, gamma, lam):
    """广义优势估计 GAE(λ)。values 比 rewards 多一个（末步 bootstrap 价值）。"""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last_adv = 0.0
    for t in reversed(range(T)):
        next_value = 0.0 if dones[t] else values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        adv[t] = last_adv = delta + gamma * lam * last_adv
    ret = adv + values[:T]
    return adv, ret


def rollout(env, agent, horizon):
    """采集一整条回合轨迹（单进程路径，支持 MLP / LSTM）。"""
    recurrent = isinstance(agent, PPOAgentLSTMDiscrete)
    hc = agent.init_state() if recurrent else None
    obs_list, act_list, logp_list, rew_list, val_list, dones = [], [], [], [], [], []
    hs = {"ha": [], "ca": [], "hv": [], "cv": []}
    obs = env.reset()
    done = truncated = False
    goals = 0
    dropped = False
    while not (done or truncated):
        if recurrent:
            act, logp, value, hc = agent.sample(obs, hc)
            hs["ha"].append(hc[0])
            hs["ca"].append(hc[1])
            hs["hv"].append(hc[2])
            hs["cv"].append(hc[3])
        else:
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

    if done:
        last_value = 0.0
    elif recurrent:
        hv, _ = agent.critic.step(obs, hc[2], hc[3])
        last_value = float(agent.critic.head(hv)[0])
    else:
        last_value = float(agent.critic.forward(obs[None, :])[0, 0])

    rewards = np.array(rew_list, dtype=np.float64)
    values = np.array(val_list + [last_value], dtype=np.float64)
    dones_arr = np.array(dones, dtype=np.float64)
    adv, ret = compute_gae(rewards, values, dones_arr, agent.gamma, agent.lam)

    out = {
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
    if recurrent:
        for k, v in hs.items():
            out[k] = np.array(v, dtype=np.float32)
    return out


def collect_parallel(pool, agent, env, args, n_workers):
    """用 worker 进程池并行采集，直到累计步数达到 batch。"""
    cfg = {
        "goal_mode": env.goal_mode,
        "goal_angle": float(env.goal_angle),
        "goal_tol": float(env.goal_tol),
        "horizon": args.horizon,
        "policy": "lstm" if args.lstm else "mlp",
    }
    trajs, steps = [], 0
    while steps < args.batch:
        weights = agent.get_weights()
        tasks = [(weights, cfg, int(np.random.randint(0, 2**31 - 1)))
                 for _ in range(n_workers)]
        results = pool.map(worker_episode, tasks)
        trajs.extend(results)
        steps += sum(t["length"] for t in results)
    return trajs, steps


def evaluate(env, agent, n_episodes, mode, angle, tol):
    """确定性评估：固定目标模式/角度/容差，统计平均目标数、回报、掉落率。"""
    env.set_goal_mode(mode, angle)
    env.set_goal_tol(tol)
    total_goals = total_rew = 0.0
    drops = 0
    for _ in range(n_episodes):
        recurrent = isinstance(agent, PPOAgentLSTMDiscrete)
        hc = agent.init_state() if recurrent else None
        obs = env.reset()
        done = truncated = False
        rew = 0.0
        while not (done or truncated):
            if recurrent:
                action, hc = agent.act(obs, hc, deterministic=True)
            else:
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
    parser.add_argument("--minibatch", type=int, default=256,
                        help="PPO minibatch（默认 256；NumPy 下 64 太慢，实测 3.7x 差距）")
    parser.add_argument("--eval-every", type=int, default=10, help="每 N 轮评估一次")
    parser.add_argument("--eval-episodes", type=int, default=10,
                        help="评估回合数（固定用阶段最终角，默认 10）")
    parser.add_argument("--workers", type=int, default=0,
                        help="并行 rollout 进程数（0 = 自动 min(6, CPU-2)；1 = 单进程）")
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
    parser.add_argument("--lstm", action="store_true",
                        help="用 LSTM 策略（论文结构；观测默认 1 帧 + 上一步动作）")
    parser.add_argument("--chunk-len", type=int, default=64,
                        help="LSTM 分块 BPTT 的截断长度（默认 64）")
    parser.add_argument("--continuous", action="store_true",
                        help="用连续高斯动作（默认论文原版：每维 11 个 bin 的离散动作）")
    parser.add_argument("--history", type=int, default=None,
                        help="观测历史帧数（默认：MLP=4，LSTM=1；0 = 单帧 65 维）")
    parser.add_argument("--action-penalty", type=float, default=0.005,
                        help="动作变化惩罚系数（默认 0.005；0 = 论文原版无惩罚）")
    parser.add_argument("--mid-bias", type=float, default=0.5,
                        help="离散 logits 对中间 bin 的初始偏置（默认 0.5；0 = 均匀初始化）")
    parser.add_argument("--min-gap", type=float, default=0.05,
                        help="目标角至少比容差大多少 rad（默认 0.05 = 旧行为；"
                             "调大到 0.25 可迫使策略学更大幅度的真实转动）")
    parser.add_argument("--entropy-start", type=float, default=1e-3,
                        help="熵系数起点（默认 1e-3）")
    parser.add_argument("--entropy-end", type=float, default=1e-4,
                        help="熵系数终点，按总步数线性衰减（默认 1e-4）")
    args = parser.parse_args()

    np.random.seed(args.seed)

    action_mode = "continuous" if args.continuous else "discrete"
    history_len = args.history if args.history is not None else (1 if args.lstm else 4)
    env = InHandEnv(
        goal_mode=args.goal_mode,
        goal_angle=args.angle_start,
        horizon=args.horizon,
        action_mode=action_mode,
        history_len=history_len,
        action_penalty=args.action_penalty,
        goal_min_gap=args.min_gap,
        render=False,
        seed=args.seed,
    )
    # 评估环境独立于训练环境：固定用「阶段最终角 + tol_end」测，
    # 让 checkpoint 选择标准与部署目标一致（旧版用课程当前角，噪声大）
    eval_env = InHandEnv(
        goal_mode=args.goal_mode,
        goal_angle=args.goal_angle,
        horizon=args.horizon,
        action_mode=action_mode,
        history_len=history_len,
        action_penalty=0.0,
        goal_min_gap=args.min_gap,
        render=False,
        seed=args.seed + 999,
    )
    if args.continuous:
        agent = PPOAgent(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            lr=args.lr,
            gamma=0.995,
            epochs=args.epochs,
            minibatch=args.minibatch,
        )
    elif args.lstm:
        agent = PPOAgentLSTMDiscrete(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            n_bins=env.n_bins,
            lr=args.lr,
            gamma=0.995,
            epochs=args.epochs,
            minibatch=args.minibatch,
            chunk_len=args.chunk_len,
            mid_bin_bias=args.mid_bias,
        )
    else:
        agent = PPOAgentDiscrete(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            n_bins=env.n_bins,
            lr=args.lr,
            gamma=0.995,
            epochs=args.epochs,
            minibatch=args.minibatch,
            mid_bin_bias=args.mid_bias,
        )
    if args.init:
        agent.load(args.init)
        print(f"已从 {args.init} 加载初始权重")

    # 并行 rollout：离散模式默认多进程；连续模式（对照组）保持单进程
    if args.continuous:
        n_workers = 1
    elif args.workers > 0:
        n_workers = args.workers
    else:
        n_workers = max(1, min(6, (os.cpu_count() or 4) - 2))
    pool = None
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(
            n_workers,
            initializer=worker_init,
            initargs=(DEFAULT_XML, action_mode, history_len,
                      args.action_penalty, env.n_bins, args.seed + 100,
                      "lstm" if args.lstm else "mlp", args.min_gap),
        )

    os.makedirs(CKPT_DIR, exist_ok=True)
    if args.continuous:
        ckpt_name, metrics_name = "ppo_inhand.npz", "inhand_metrics.json"
    elif args.lstm:
        ckpt_name, metrics_name = "ppo_inhand_lstm.npz", "inhand_metrics_lstm.json"
    else:
        ckpt_name, metrics_name = ("ppo_inhand_discrete.npz",
                                   "inhand_metrics_discrete.json")
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)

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
    policy_name = "continuous" if args.continuous else ("LSTM" if args.lstm else "MLP")
    print(f"  策略: {policy_name}"
          + (f"（chunk_len={args.chunk_len}）" if args.lstm else ""))
    print(f"  动作: {action_mode}  "
          + (f"({env.n_bins} bins/维, 论文原版)" if not args.continuous else "(高斯)"))
    print(f"  观测: {env.obs_dim} 维（history_len={env.history_len}, 单帧 {env.base_obs_dim}）")
    print(f"  动作平滑: 变化惩罚={env.action_penalty:g}  中间 bin 偏置="
          f"{args.mid_bias:g}" + ("" if not args.continuous else "（连续模式不使用）"))
    print(f"  目标采样: 目标角至少比容差大 {args.min_gap:g} rad")
    print(f"  目标角: yaw {args.angle_start:.2f} -> {args.goal_angle:.2f} / "
          f"3D {args.switch_angle_start:.2f} -> {args.switch_angle:.2f} "
          f"({args.angle_ramp_steps} 步/阶段)")
    print(f"  容差:   {args.tol_start:.2f} -> {args.tol_end:.2f} "
          f"({args.tol_steps} 步/阶段)")
    print(f"  熵系数: {args.entropy_start:g} -> {args.entropy_end:g} "
          f"({args.total} 步线性衰减)")
    print(f"  并行采集: {n_workers} 进程" if pool is not None else "  并行采集: 单进程")
    print(f"  评估: {args.eval_episodes} 回合 @ 阶段最终角 "
          f"(yaw {args.goal_angle:.2f} / 3D {args.switch_angle:.2f}, tol={args.tol_end:.2f})")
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
            if args.continuous:
                yaw_name = "ppo_inhand_yaw.npz"
            elif args.lstm:
                yaw_name = "ppo_inhand_lstm_yaw.npz"
            else:
                yaw_name = "ppo_inhand_discrete_yaw.npz"
            yaw_path = os.path.join(CKPT_DIR, yaw_name)
            if os.path.exists(ckpt_path):
                shutil.copyfile(ckpt_path, yaw_path)
            else:
                agent.save(yaw_path)
            print(f"[课程] steps={total_steps} 切换目标: {args.switch_mode}  "
                  f"yaw 最优模型已存为 {yaw_name}")

        # ---- 课程退火：目标角线性升、容差线性收紧（每阶段重新开始） ----
        # 只有开启课程切换（switch_at>0）且已切换时才用 switch_* 参数；
        # switch_at=0 表示不切换（纯 yaw 训练全程用 angle_start/goal_angle）。
        in_switch_phase = args.switch_at > 0 and switched
        phase_start = args.switch_at if in_switch_phase else 0
        phase_max = args.switch_angle if in_switch_phase else args.goal_angle
        phase_min = args.switch_angle_start if in_switch_phase else args.angle_start
        ramp = min(1.0, max(0.0, (total_steps - phase_start) / max(1, args.angle_ramp_steps)))
        env.set_goal_angle(phase_min + (phase_max - phase_min) * ramp)
        tol_p = min(1.0, max(0.0, (total_steps - phase_start) / max(1, args.tol_steps)))
        env.set_goal_tol(args.tol_start + (args.tol_end - args.tol_start) * tol_p)

        if pool is not None:
            trajs, batch_steps = collect_parallel(pool, agent, env, args, n_workers)
        else:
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
            # 仅当确实开启并发生了课程切换时才用 switch_* 评估；
            # switch_at=0（纯 yaw 训练）时始终按 goal_mode/goal_angle 评估
            if args.switch_at > 0 and switched:
                ev_mode, ev_angle = args.switch_mode, args.switch_angle
            else:
                ev_mode, ev_angle = args.goal_mode, args.goal_angle
            eval_goals, eval_reward, eval_drop = evaluate(
                eval_env, agent, args.eval_episodes, ev_mode, ev_angle, args.tol_end)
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

    if pool is not None:
        pool.close()
        pool.join()

    if best_eval_goals < 0:
        agent.save(ckpt_path)

    with open(os.path.join(CKPT_DIR, metrics_name), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"训练完成，最优模型已保存到 {ckpt_path}  (eval_goals={best_eval_goals:.1f})")


if __name__ == "__main__":
    main()

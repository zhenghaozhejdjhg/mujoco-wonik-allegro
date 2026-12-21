"""
行为克隆（BC）预热 —— 让 PPO 有个好起点。

为什么需要这一步？
    本环境的动作是 22 维（6 臂 + 16 指）。要从零开始用 PPO 的随机高斯探索
    撞上「手指闭合 + 掌心对准球 + j1 负向抬升」这个极窄的正确行为，概率极低。
    实测（rl/_out_diag3.txt / 训练日志）：
        - 初始策略 entropy = 20.21（22 维 std=0.607 的理论最大值），
          跑 60000 步后仍是 19.8~19.9，策略均值几乎没动；
        - succ 恒为 0，eval lift 恒为 0。
    这不是 PPO 实现错误，而是「稀疏成功 + 高维连续动作」的经典探索难题。

本脚本做的事（标准做法）：
    1. 用 demo_grasp.scripted_action()（已验证能 100% 抓起的脚本专家）
       跑 N 条专家轨迹，收集 (obs, expert_action) 对；
    2. 用监督学习（MSE + Adam）把 actor 的均值网络拟合到专家动作；
    3. 把 log_std 压小（默认 -1.0 → std=0.37），让初始策略贴近专家；
    4. 保存 checkpoint，交给 train_grasp.py --init 继续 PPO 微调。

这样 PPO 的起点就在「能抓起来」附近，只需要在局部优化，能稳定收敛。

用法：
    python rl/grasp/bc_pretrain.py
    python rl/grasp/bc_pretrain.py --episodes 80 --epochs 300
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # rl/（共享 ppo.py）
sys.path.insert(0, HERE)                    # rl/grasp/（本地模块）

from grasp_env import GraspEnv  # noqa: E402
from ppo import PPOAgent  # noqa: E402
from demo_grasp import scripted_action  # noqa: E402

CKPT_DIR = os.path.join(HERE, "checkpoints")
OUT = os.path.join(HERE, "_out_bc.txt")


# --------------------------------------------------------------------------- #
# 专家数据采集
# --------------------------------------------------------------------------- #
def collect_expert(env, episodes, noise=0.0, rng=None):
    """跑脚本专家，收集 (obs, expert_action) 对，并附带每条轨迹的折扣回报。

    noise > 0 时在专家动作上加高斯噪声（简化的 DAgger），
    让策略见过「偏离专家后如何拉回」的状态，缓解纯 BC 的分布漂移。

    同时返回 MC 折扣回报（gamma=0.99）用于 critic 预热 ——
    否则 critic 是随机初始化，PPO 微调时 GAE 优势全错，
    会把 BC 学到的好策略直接毁掉（实测 eval_succ 10/10 → 0/10）。
    """
    rng = rng or np.random
    obs_buf, act_buf, ret_buf = [], [], []
    stats = []
    gamma = 0.99

    for ep in range(episodes):
        obs = env.reset()
        ep_obs, ep_act, ep_rew = [], [], []
        n = 0
        for k in range(400):
            # ★ 快速闭合（8 步，与 place.PlaceController 的 96 物理步一致）：
            #   球在 4cm 球座上，慢速闭合会把球挤下球座（详见 grasp_env.hand_speed）。
            a_expert = scripted_action(env, k, 8, 100, -0.42, 150)
            ep_obs.append(obs.copy())
            ep_act.append(a_expert.astype(np.float32))
            # 执行时加噪（DAgger 式），收集到的 obs 会偏离专家轨迹
            a_exec = a_expert
            if noise > 0.0:
                a_exec = np.clip(a_expert + rng.randn(env.action_dim) * noise, -1.0, 1.0)
            obs, r, done, trunc, info = env.step(a_exec)
            ep_rew.append(float(r))
            n = k + 1
            if trunc:
                break

        # 反向累加折扣回报
        G = 0.0
        rets = [0.0] * len(ep_rew)
        for i in range(len(ep_rew) - 1, -1, -1):
            G = ep_rew[i] + gamma * G
            rets[i] = G

        obs_buf.extend(ep_obs)
        act_buf.extend(ep_act)
        ret_buf.extend(rets)
        stats.append((n, info["lift"], info["n_contact"]))

    lengths = [s[0] for s in stats]
    lifts = [s[1] for s in stats]
    return (np.array(obs_buf, dtype=np.float32),
            np.array(act_buf, dtype=np.float32),
            np.array(ret_buf, dtype=np.float32),
            lengths, lifts)


# --------------------------------------------------------------------------- #
# 监督学习（MSE + Adam）
# --------------------------------------------------------------------------- #
def bc_fit(agent, obs, act, epochs, lr, batch, log):
    """把 actor 均值网络拟合到专家动作。

    损失：L = 0.5 * mean((actor(obs) - act)^2)
    梯度：dL/dpred = (pred - act) / B
    """
    n = len(obs)
    # 独立的 Adam 状态（不复用 PPO 的，避免时间步混乱）
    slots = [(np.zeros_like(p), np.zeros_like(p)) for p in agent.actor.params()]
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0

    for ep in range(epochs):
        idx = np.random.permutation(n)
        tot = 0.0
        for start in range(0, n, batch):
            mb = idx[start:start + batch]
            m = len(mb)
            pred = agent.actor.forward(obs[mb])
            diff = pred - act[mb]
            tot += float(np.mean(diff ** 2)) * m

            grad = (diff / m).astype(np.float32)
            agent.actor.backward(grad)
            grads = agent.actor.grads

            # 梯度裁剪（全局范数）
            gnorm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
            clip = 1.0 / (gnorm + 1e-8) if gnorm > 1.0 else 1.0

            t += 1
            for i, (g, p) in enumerate(zip(grads, agent.actor.params())):
                g = g * clip
                mm, vv = slots[i]
                mm *= b1
                mm += (1 - b1) * g
                vv *= b2
                vv += (1 - b2) * (g * g)
                mh = mm / (1 - b1 ** t)
                vh = vv / (1 - b2 ** t)
                p -= lr * mh / (np.sqrt(vh) + eps)

        mse = tot / n
        if ep % 20 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:3d}/{epochs}  mse={mse:.6f}")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def critic_fit(agent, obs, ret, epochs, lr, batch, log):
    """把 critic 拟合到专家轨迹的 MC 折扣回报。

    ★ 为什么必须做这一步：
       BC 阶段只训练了 actor，critic 仍是随机初始化。PPO 微调时
       优势 A = ret - V(obs)，若 V 是随机的，A 处处巨大且方向错误，
       PPO 会把 BC 学到的好策略往随机方向猛推。
       实测（rl/_out_ft_run.txt）：BC 后 eval_succ=10/10，
       不预热 critic 直接微调 → eval_succ 立刻掉到 0/10 且再也没恢复。

    损失：L = 0.5 * mean((critic(obs) - ret)^2)
    """
    n = len(obs)
    slots = [(np.zeros_like(p), np.zeros_like(p)) for p in agent.critic.params()]
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    # 回报标准化，避免 MSE 尺度太大导致 Adam 步长失控
    r_mean = float(ret.mean())
    r_std = float(ret.std()) + 1e-8
    ret_n = (ret - r_mean) / r_std

    for ep in range(epochs):
        idx = np.random.permutation(n)
        tot = 0.0
        for start in range(0, n, batch):
            mb = idx[start:start + batch]
            m = len(mb)
            pred = agent.critic.forward(obs[mb])
            diff = pred - ret_n[mb].reshape(-1, 1)
            tot += float(np.mean(diff ** 2)) * m

            grad = (diff / m).astype(np.float32)
            agent.critic.backward(grad)
            grads = agent.critic.grads

            gnorm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
            clip = 1.0 / (gnorm + 1e-8) if gnorm > 1.0 else 1.0

            t += 1
            for i, (g, p) in enumerate(zip(grads, agent.critic.params())):
                g = g * clip
                mm, vv = slots[i]
                mm *= b1
                mm += (1 - b1) * g
                vv *= b2
                vv += (1 - b2) * (g * g)
                mh = mm / (1 - b1 ** t)
                vh = vv / (1 - b2 ** t)
                p -= lr * mh / (np.sqrt(vh) + eps)

        mse = tot / n
        if ep % 20 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:3d}/{epochs}  mse={mse:.6f}")

    # critic 现在输出的是标准化回报，需要还原尺度：
    # 把最后一层权重/偏置按 (r_std, r_mean) 缩放，使其直接预测原始回报。
    agent.critic.W2 *= r_std
    agent.critic.b2[:] = agent.critic.b2 * r_std + r_mean
    log(f"  critic 尺度还原: mean={r_mean:+.2f}  std={r_std:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60, help="专家轨迹条数")
    ap.add_argument("--epochs", type=int, default=250, help="BC 训练轮数")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--critic-epochs", type=int, default=150, help="critic 预热轮数")
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--noise", type=float, default=0.15,
                    help="采集时对专家动作加的噪声 std（DAgger 式）")
    ap.add_argument("--log-std", type=float, default=-2.0,
                    help="BC 后设置的 log_std（-2.0 → std≈0.135，贴近专家）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str,
                    default=os.path.join(CKPT_DIR, "ppo_grasp_bc.npz"))
    args = ap.parse_args()

    lines = []
    def log(s):
        lines.append(s)
        print(s)

    np.random.seed(args.seed)
    t0 = time.time()

    env = GraspEnv(horizon=400, render=False)
    agent = PPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim)

    log(f"=== 阶段 1: 采集专家轨迹 ({args.episodes} 条, noise={args.noise}) ===")
    obs, act, ret, lengths, lifts = collect_expert(
        env, args.episodes, noise=args.noise, rng=np.random
    )
    log(f"  样本数={len(obs)}  obs_dim={obs.shape[1]}  act_dim={act.shape[1]}")
    log(f"  轨迹长度: mean={np.mean(lengths):.0f}  "
        f"lift: mean={np.mean(lifts):+.4f} max={np.max(lifts):+.4f}")
    log(f"  成功(lift>0.04)轨迹占比: {np.mean(np.array(lifts) > 0.04) * 100:.0f}%")
    log(f"  折扣回报: mean={ret.mean():+.2f}  max={ret.max():+.2f}")
    log("")

    log(f"=== 阶段 2: 行为克隆 actor ({args.epochs} epoch, lr={args.lr}) ===")
    bc_fit(agent, obs, act, args.epochs, args.lr, args.batch, log)
    log("")

    log(f"=== 阶段 2b: 预热 critic ({args.critic_epochs} epoch, lr={args.critic_lr}) ===")
    log("  ★ critic 必须预热，否则 PPO 微调时 GAE 优势全错，会毁掉 BC 策略")
    critic_fit(agent, obs, ret, args.critic_epochs, args.critic_lr, args.batch, log)
    log("")

    # 压小探索方差：让初始策略贴近专家，PPO 只在局部微调
    agent.log_std = np.full(env.action_dim, args.log_std, dtype=np.float32)
    log(f"=== 阶段 3: 设置 log_std={args.log_std} (std={np.exp(args.log_std):.3f}) ===")

    # 在环境里实测 BC 策略（确定性）
    log("")
    log("=== 阶段 4: 评估 BC 策略（确定性）===")
    succ = 0
    lifts_eval = []
    for ep in range(10):
        o = env.reset()
        done = trunc = False
        while not (done or trunc):
            a = agent.act(o, deterministic=True)
            o, r, done, trunc, info = env.step(a)
        lifts_eval.append(info["lift"])
        succ += int(info["success"])
    log(f"  BC 策略: succ={succ}/10  lift mean={np.mean(lifts_eval):+.4f} "
        f"max={np.max(lifts_eval):+.4f}")

    os.makedirs(CKPT_DIR, exist_ok=True)
    agent.save(args.out)
    log(f"")
    log(f"已保存 BC 预热模型: {args.out}")
    log(f"耗时 {time.time() - t0:.1f}s")
    log(f"下一步: python rl/grasp/train_grasp.py --init {args.out}")

    env.close()
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        print(err)
        with io.open(OUT, "w", encoding="utf-8") as f:
            f.write("EXCEPTION\n" + err + "\n")
        raise

"""
纯 numpy 实现的 PPO（Clip）—— 无 torch / tensorflow，手动反向传播，便于理解原理。

网络结构：
    观测 obs_dim → [fc 128, tanh] → [fc 128, tanh] → 输出头
      ├─ mean (action_dim)  + log_std（可学习参数，对角高斯策略）
      └─ value (1)          critic

策略：对角高斯 π(a|s) = N(mean(s), diag(std²))，std = exp(log_std)。

训练要点：
    - GAE(λ) 计算优势函数
    - PPO-Clip 目标：min(r·A, clip(r, 1±ε)·A)
    - 多 epoch 复用同一批轨迹数据（on-policy 近似）
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _xavier(shape):
    fan_in = shape[0] if len(shape) == 2 else shape[1]
    bound = np.sqrt(6.0 / fan_in)
    return np.random.uniform(-bound, bound, size=shape).astype(np.float32)


class MLP:
    """两层全连接网络，手动实现 forward / backward。"""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        self.W1 = _xavier((in_dim, hidden))
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = _xavier((hidden, out_dim))
        self.b2 = np.zeros(out_dim, dtype=np.float32)

    def forward(self, x: np.ndarray):
        # 返回缓存，供 backward 使用
        self.x = x
        self.h = np.tanh(x @ self.W1 + self.b1)
        return self.h @ self.W2 + self.b2

    def backward(self, grad_out: np.ndarray):
        # 反向传播，累计梯度到 self.grads（属性，元组）
        dW2 = self.h.T @ grad_out
        db2 = grad_out.sum(axis=0)
        dh = grad_out @ self.W2.T
        dz = dh * (1.0 - self.h ** 2)          # tanh 导数
        dW1 = self.x.T @ dz
        db1 = dz.sum(axis=0)
        self.grads = (dW1, db1, dW2, db2)
        return dz @ self.W1.T

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]


class PPOAgent:
    """Actor-Critic PPO 智能体（连续动作，对角高斯策略）。"""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 1e-3,
        max_grad_norm: float = 0.5,
        epochs: int = 10,
        minibatch: int = 64,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.minibatch = minibatch

        # actor 主干 + 输出 mean
        self.actor = MLP(obs_dim, hidden, action_dim)
        # critic
        self.critic = MLP(obs_dim, hidden, 1)
        # 可学习 log_std（每个动作维度一个，初始 -0.5 → std≈0.61）
        self.log_std = np.full(action_dim, -0.5, dtype=np.float32)

        self.lr = lr
        # Adam 状态（actor / critic / log_std 各一套 m, v）
        # ★ 必须用 Adam。实测（rl/_out_train_run.txt）：纯 SGD lr=3e-4 在
        #   MLP-128 上跑 20000 步，entropy 只从 20.21 掉到 19.93，actor_loss
        #   一直在 -0.02~-0.06 之间抖动，成功率恒为 0 —— 梯度被 tanh 饱和区
        #   吃掉，SGD 几乎不前进。标准 PPO 实现一律用 Adam。
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps_adam = 1e-5
        self._adam_t = 0
        self._adam_actor = [(np.zeros_like(p), np.zeros_like(p)) for p in self.actor.params()]
        self._adam_critic = [(np.zeros_like(p), np.zeros_like(p)) for p in self.critic.params()]
        self._adam_logstd = (np.zeros_like(self.log_std), np.zeros_like(self.log_std))

    # ------------------------------------------------------------------ #
    # 采样
    # ------------------------------------------------------------------ #
    def sample(self, obs: np.ndarray):
        """给定观测，输出动作、log 概率、价值估计。"""
        mean = self.actor.forward(obs[None, :])[0]
        std = np.exp(self.log_std)
        action = mean + std * np.random.randn(self.action_dim).astype(np.float32)
        action = np.clip(action, -1.0, 1.0)
        # 对角高斯 log 概率
        logp = -0.5 * (((action - mean) / std) ** 2 + 2 * np.log(std) +
                       np.log(2 * np.pi)).sum()
        value = float(self.critic.forward(obs[None, :])[0, 0])
        return action.astype(np.float32), float(logp), value

    def act(self, obs: np.ndarray, deterministic: bool = False):
        """推理：返回动作（deterministic=True 时取均值）。"""
        mean = self.actor.forward(obs[None, :])[0]
        if deterministic:
            return np.clip(mean, -1.0, 1.0).astype(np.float32)
        std = np.exp(self.log_std)
        a = mean + std * np.random.randn(self.action_dim).astype(np.float32)
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ #
    # 训练
    # ------------------------------------------------------------------ #
    def train(self, trajectories: list[dict]) -> dict:
        """接收一批 rollout 轨迹，执行 PPO 更新，返回训练指标。"""
        obs = np.concatenate([t["obs"] for t in trajectories])
        act = np.concatenate([t["act"] for t in trajectories])
        logp_old = np.concatenate([t["logp"] for t in trajectories])
        adv = np.concatenate([t["adv"] for t in trajectories])
        ret = np.concatenate([t["ret"] for t in trajectories])

        # 优势标准化
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = len(obs)
        total_actor_loss = total_critic_loss = total_entropy = 0.0
        n_updates = 0

        for _ in range(self.epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, self.minibatch):
                mb = idx[start:start + self.minibatch]
                mb_obs, mb_act = obs[mb], act[mb]
                mb_logp_old, mb_adv, mb_ret = logp_old[mb], adv[mb], ret[mb]
                m = len(mb)

                # ---- actor 前向 ----
                mean = self.actor.forward(mb_obs)
                std = np.exp(self.log_std)
                diff = (mb_act - mean) / std
                logp_new = -0.5 * (diff ** 2 + 2 * np.log(std) + np.log(2 * np.pi)).sum(axis=1)

                ratio = np.exp(np.clip(logp_new - mb_logp_old, -20, 20))
                # ---- PPO-Clip 目标 ----
                surr1 = ratio * mb_adv
                surr2 = np.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_adv
                actor_loss = -np.minimum(surr1, surr2).mean()

                entropy = (0.5 * (np.log(2 * np.pi * np.e) + 2 * np.log(std))).sum()

                # ---- critic 前向 ----
                value = self.critic.forward(mb_obs)[:, 0]
                critic_loss = np.mean((value - mb_ret) ** 2)

                # ---- actor 反向 ----
                # 当 surr1 <= surr2 时取 surr1（梯度 = ratio*adv）；
                # 当 surr1 > surr2 时 ratio 必然已被裁剪（surr2 对 ratio 为常数），梯度为 0。
                grad_logp = np.where(surr1 <= surr2, ratio * mb_adv, 0.0)
                # d(actor_loss)/d(logp_new) = -grad_logp / m（对 minibatch 求 mean）
                dlogp = -grad_logp / m
                # d(logp_new)/d(mean) = diff / std^2 = (a - mean)/std^2
                dmean_grad = (diff / (std ** 2)) * dlogp[:, None]

                self.actor.backward(dmean_grad)
                gw1, gb1, gw2, gb2 = self.actor.grads

                # ---- log_std 反向 ----
                # d(logp_new)/d(log_std_j) = diff_j^2 - 1（对角高斯）
                dlogp_dlogstd = (diff ** 2) - 1.0          # (B, A)
                d_actor_dlogstd = (dlogp[:, None] * dlogp_dlogstd).sum(axis=0)  # (A,)
                # 熵项在总损失中是 -entropy_coef * entropy，d(entropy)/d(log_std)=1
                d_log_std = d_actor_dlogstd - self.entropy_coef

                # ---- critic 反向 ----
                dcritic_out = 2.0 * (value - mb_ret)[:, None] / m
                self.critic.backward(dcritic_out)
                cw1, cb1, cw2, cb2 = self.critic.grads

                # ---- 参数更新 ----
                self._adam_t += 1          # 每个 minibatch 记一步（bias correction 用）
                self._apply_grads([gw1, gb1, gw2, gb2], self.actor.params(),
                                  slots=self._adam_actor)
                self._apply_grads([cw1, cb1, cw2, cb2], self.critic.params(),
                                  scale=self.value_coef, slots=self._adam_critic)
                # log_std 更新（沿负梯度方向，用 Adam）
                self._adam_step(self.log_std, d_log_std.astype(np.float32),
                                self._adam_logstd)

                total_actor_loss += float(actor_loss)
                total_critic_loss += float(critic_loss)
                total_entropy += float(entropy)
                n_updates += 1

        return {
            "actor_loss": total_actor_loss / max(1, n_updates),
            "critic_loss": total_critic_loss / max(1, n_updates),
            "entropy": total_entropy / max(1, n_updates),
        }

    def _adam_step(self, param, grad, slots, scale: float = 1.0):
        """对单个参数数组执行一步 Adam 更新（in-place）。"""
        m, v = slots
        g = grad * scale
        m *= self.beta1
        m += (1.0 - self.beta1) * g
        v *= self.beta2
        v += (1.0 - self.beta2) * (g * g)
        m_hat = m / (1.0 - self.beta1 ** self._adam_t)
        v_hat = v / (1.0 - self.beta2 ** self._adam_t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps_adam)

    def _apply_grads(self, grads, params, scale: float = 1.0, slots=None):
        """梯度裁剪 + Adam（slots 为 None 时退化为纯 SGD，仅用于兼容）。

        注意：Adam 的时间步 self._adam_t 由调用方（每个 minibatch 一次）递增，
        这里不再自增，否则同一 minibatch 内 actor/critic 会各记一步。
        """
        for i, (g, p) in enumerate(zip(grads, params)):
            g = g * scale
            norm = np.linalg.norm(g)
            if norm > self.max_grad_norm:
                g = g * (self.max_grad_norm / (norm + 1e-8))
            if slots is not None:
                self._adam_step(p, g, slots[i], scale=1.0)
            else:
                p -= self.lr * g

    # ------------------------------------------------------------------ #
    # 存取
    # ------------------------------------------------------------------ #
    def save(self, path: str):
        np.savez(
            path,
            aW1=self.actor.W1, ab1=self.actor.b1, aW2=self.actor.W2, ab2=self.actor.b2,
            cW1=self.critic.W1, cb1=self.critic.b1, cW2=self.critic.W2, cb2=self.critic.b2,
            log_std=self.log_std,
        )

    def load(self, path: str):
        d = np.load(path)
        if (d["aW1"].shape[0] != self.actor.W1.shape[0]
                or d["aW2"].shape[1] != self.actor.W2.shape[1]):
            raise ValueError(
                f"checkpoint 与当前策略结构不匹配："
                f"obs={d['aW1'].shape[0]}, out={d['aW2'].shape[1]}；"
                f"当前 obs={self.actor.W1.shape[0]}, out={self.actor.W2.shape[1]}"
            )
        self.actor.W1 = d["aW1"]; self.actor.b1 = d["ab1"]
        self.actor.W2 = d["aW2"]; self.actor.b2 = d["ab2"]
        self.critic.W1 = d["cW1"]; self.critic.b1 = d["cb1"]
        self.critic.W2 = d["cW2"]; self.critic.b2 = d["cb2"]
        self.log_std = d["log_std"]


class PPOAgentDiscrete:
    """PPO（离散动作版）—— 复现 2018 论文的动作离散化。

    每个动作维度（共 action_dim 个）有 n_bins 个离散 bin，策略输出
    action_dim × n_bins 个 logits，各维度独立按 categorical 分布采样。
    动作损失与连续版一致：PPO-Clip + 熵正则 + GAE，只是把对角高斯换成了
    逐维 categorical。
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        n_bins: int = 11,
        hidden: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 1e-3,
        max_grad_norm: float = 0.5,
        epochs: int = 10,
        minibatch: int = 64,
        mid_bin_bias: float = 0.0,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_bins = n_bins
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.minibatch = minibatch

        # actor 输出 action_dim × n_bins 个 logits
        self.actor = MLP(obs_dim, hidden, action_dim * n_bins)
        self.critic = MLP(obs_dim, hidden, 1)
        # 初始 logits 偏向中间 bin（= 零动作），减少随机探索把方块打掉
        if mid_bin_bias:
            self.actor.b2.reshape(action_dim, n_bins)[:, n_bins // 2] = mid_bin_bias

        self.lr = lr
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps_adam = 1e-5
        self._adam_t = 0
        self._adam_actor = [(np.zeros_like(p), np.zeros_like(p)) for p in self.actor.params()]
        self._adam_critic = [(np.zeros_like(p), np.zeros_like(p)) for p in self.critic.params()]

    # ------------------------------------------------------------------ #
    # 采样
    # ------------------------------------------------------------------ #
    @staticmethod
    def _log_softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    def _sample_bins(self, logits: np.ndarray) -> np.ndarray:
        """逐维 categorical 采样（logits: action_dim × n_bins）。"""
        p = np.exp(self._log_softmax(logits))
        u = np.random.random(self.action_dim)
        actions = (u[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
        return np.clip(actions, 0, self.n_bins - 1)

    def sample(self, obs: np.ndarray):
        """给定观测，返回 (动作 bin 索引, log 概率, 价值)。"""
        logits = self.actor.forward(obs[None, :])[0].reshape(self.action_dim, self.n_bins)
        actions = self._sample_bins(logits)
        logp = float(self._log_softmax(logits)[np.arange(self.action_dim), actions].sum())
        value = float(self.critic.forward(obs[None, :])[0, 0])
        return actions.astype(np.int64), logp, value

    def act(self, obs: np.ndarray, deterministic: bool = False):
        """推理：deterministic=True 时每个维度取 argmax。"""
        logits = self.actor.forward(obs[None, :])[0].reshape(self.action_dim, self.n_bins)
        if deterministic:
            return np.argmax(logits, axis=1).astype(np.int64)
        return self._sample_bins(logits).astype(np.int64)

    # ------------------------------------------------------------------ #
    # 训练
    # ------------------------------------------------------------------ #
    def train(self, trajectories: list[dict]) -> dict:
        obs = np.concatenate([t["obs"] for t in trajectories])
        act = np.concatenate([t["act"] for t in trajectories]).astype(np.int64)
        logp_old = np.concatenate([t["logp"] for t in trajectories])
        adv = np.concatenate([t["adv"] for t in trajectories])
        ret = np.concatenate([t["ret"] for t in trajectories])

        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = len(obs)
        A = self.action_dim
        B = self.n_bins
        dim_idx = np.arange(A)[None, :]
        total_actor_loss = total_critic_loss = total_entropy = 0.0
        n_updates = 0

        for _ in range(self.epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, self.minibatch):
                mb = idx[start:start + self.minibatch]
                mb_obs, mb_act = obs[mb], act[mb]
                mb_logp_old, mb_adv, mb_ret = logp_old[mb], adv[mb], ret[mb]
                m = len(mb)

                # ---- actor 前向：m × A × B ----
                logits = self.actor.forward(mb_obs).reshape(m, A, B)
                logp_all = self._log_softmax(logits)                     # (m, A, B)
                row = np.arange(m)[:, None]
                logp_new = logp_all[row, dim_idx, mb_act].sum(axis=1)    # (m,)

                ratio = np.exp(np.clip(logp_new - mb_logp_old, -20, 20))
                surr1 = ratio * mb_adv
                surr2 = np.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_adv
                actor_loss = -np.minimum(surr1, surr2).mean()

                p = np.exp(logp_all)
                entropy_per = -(p * logp_all).sum(axis=2)                # (m, A)
                entropy = entropy_per.sum(axis=1).mean()

                # ---- critic ----
                value = self.critic.forward(mb_obs)[:, 0]
                critic_loss = np.mean((value - mb_ret) ** 2)

                # ---- actor 反向 ----
                # PPO-Clip：只有未被裁剪的样本有梯度
                grad_logp = np.where(surr1 <= surr2, ratio * mb_adv, 0.0)
                dlogp = -grad_logp / m
                onehot = np.zeros_like(p)
                onehot[row, dim_idx, mb_act] = 1.0
                # ∂logp/∂logits = onehot - p
                dlogits = dlogp[:, None, None] * (onehot - p)
                # 熵正则：loss 中含 -entropy_coef * mean_i H_i
                # ∂H/∂z = -p (log p + H)
                dlogits += (self.entropy_coef / m) * p * (logp_all + entropy_per[:, :, None])

                self.actor.backward(dlogits.reshape(m, -1))
                gw1, gb1, gw2, gb2 = self.actor.grads

                # ---- critic 反向 ----
                dcritic_out = 2.0 * (value - mb_ret)[:, None] / m
                self.critic.backward(dcritic_out)
                cw1, cb1, cw2, cb2 = self.critic.grads

                # ---- 参数更新 ----
                self._adam_t += 1
                self._apply_grads([gw1, gb1, gw2, gb2], self.actor.params(), self._adam_actor)
                self._apply_grads([cw1, cb1, cw2, cb2], self.critic.params(),
                                  scale=self.value_coef, slots=self._adam_critic)

                total_actor_loss += float(actor_loss)
                total_critic_loss += float(critic_loss)
                total_entropy += float(entropy)
                n_updates += 1

        return {
            "actor_loss": total_actor_loss / max(1, n_updates),
            "critic_loss": total_critic_loss / max(1, n_updates),
            "entropy": total_entropy / max(1, n_updates),
        }

    def _adam_step(self, param, grad, slots, scale: float = 1.0):
        m, v = slots
        g = grad * scale
        m *= self.beta1
        m += (1.0 - self.beta1) * g
        v *= self.beta2
        v += (1.0 - self.beta2) * (g * g)
        m_hat = m / (1.0 - self.beta1 ** self._adam_t)
        v_hat = v / (1.0 - self.beta2 ** self._adam_t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps_adam)

    def _apply_grads(self, grads, params, slots, scale: float = 1.0):
        for i, (g, p) in enumerate(zip(grads, params)):
            g = g * scale
            norm = np.linalg.norm(g)
            if norm > self.max_grad_norm:
                g = g * (self.max_grad_norm / (norm + 1e-8))
            self._adam_step(p, g, slots[i])

    # ------------------------------------------------------------------ #
    # 存取
    # ------------------------------------------------------------------ #
    def save(self, path: str):
        np.savez(
            path,
            aW1=self.actor.W1, ab1=self.actor.b1, aW2=self.actor.W2, ab2=self.actor.b2,
            cW1=self.critic.W1, cb1=self.critic.b1, cW2=self.critic.W2, cb2=self.critic.b2,
        )

    def load(self, path: str):
        d = np.load(path)
        if (d["aW1"].shape[0] != self.actor.W1.shape[0]
                or d["aW2"].shape[1] != self.actor.W2.shape[1]):
            raise ValueError(
                f"checkpoint 与当前策略结构不匹配："
                f"obs={d['aW1'].shape[0]}, out={d['aW2'].shape[1]}；"
                f"当前 obs={self.actor.W1.shape[0]}, out={self.actor.W2.shape[1]}"
                "（旧版 65 维 checkpoint 请用 --history 0）"
            )
        self.actor.W1 = d["aW1"]; self.actor.b1 = d["ab1"]
        self.actor.W2 = d["aW2"]; self.actor.b2 = d["ab2"]
        self.critic.W1 = d["cW1"]; self.critic.b1 = d["cb1"]
        self.critic.W2 = d["cW2"]; self.critic.b2 = d["cb2"]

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
    # 并行 rollout：权重导出 / 导入（只同步参数，不含 Adam 状态）
    # ------------------------------------------------------------------ #
    def get_weights(self) -> dict:
        return {
            "actor": [p.copy() for p in self.actor.params()],
            "critic": [p.copy() for p in self.critic.params()],
        }

    def set_weights(self, weights: dict) -> None:
        for dst, src in zip(self.actor.params(), weights["actor"]):
            dst[...] = src
        for dst, src in zip(self.critic.params(), weights["critic"]):
            dst[...] = src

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
                "（65 维旧模型请用 --history 0；"
                "20 维含手腕的旧模型已不兼容——现在手腕锁死、动作为 18 维手指，需重新训练）"
            )
        self.actor.W1 = d["aW1"]; self.actor.b1 = d["ab1"]
        self.actor.W2 = d["aW2"]; self.actor.b2 = d["ab2"]
        self.critic.W1 = d["cW1"]; self.critic.b1 = d["cb1"]
        self.critic.W2 = d["cW2"]; self.critic.b2 = d["cb2"]


# --------------------------------------------------------------------------- #
# LSTM 策略（论文结构：单帧观测 + 上一步动作 → LSTM → 离散动作）
# --------------------------------------------------------------------------- #
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class LSTMNet:
    """一层 LSTM + 线性输出头，手写前向 / 按时间反向传播（BPTT）。

    门顺序 [i, f, o, g]：z = x·Wx + h·Wh + b，
    c_t = f⊙c_{t-1} + i⊙g，h_t = o⊙tanh(c_t)。
    """

    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 forget_bias: float = 1.0):
        self.in_dim = in_dim
        self.hidden = hidden
        self.out_dim = out_dim
        H = hidden
        self.Wx = _xavier((in_dim, 4 * H))
        self.Wh = _xavier((H, 4 * H))
        self.b = np.zeros(4 * H, dtype=np.float32)
        # 遗忘门偏置初始化为正：训练早期倾向保留记忆（标准做法）
        self.b[H:2 * H] = forget_bias
        self.W2 = _xavier((H, out_dim))
        self.b2 = np.zeros(out_dim, dtype=np.float32)

    def params(self):
        return [self.Wx, self.Wh, self.b, self.W2, self.b2]

    # ---------- 单步前向（rollout 用） ----------
    def step(self, x: np.ndarray, h: np.ndarray, c: np.ndarray):
        H = self.hidden
        z = x @ self.Wx + h @ self.Wh + self.b
        i = _sigmoid(z[:H])
        f = _sigmoid(z[H:2 * H])
        o = _sigmoid(z[2 * H:3 * H])
        g = np.tanh(z[3 * H:])
        c_new = f * c + i * g
        h_new = o * np.tanh(c_new)
        return h_new, c_new

    def head(self, h: np.ndarray) -> np.ndarray:
        return h @ self.W2 + self.b2

    # ---------- 序列前向 / 反向（训练用） ----------
    def forward_seq(self, xs: np.ndarray, h0: np.ndarray, c0: np.ndarray):
        H = self.hidden
        T = len(xs)
        hs = np.empty((T, H), dtype=np.float64)
        caches = []
        h = h0.copy()
        c = c0.copy()
        for t in range(T):
            x = xs[t].astype(np.float64, copy=False)
            z = x @ self.Wx + h @ self.Wh + self.b
            i = _sigmoid(z[:H])
            f = _sigmoid(z[H:2 * H])
            o = _sigmoid(z[2 * H:3 * H])
            g = np.tanh(z[3 * H:])
            c_prev = c
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h_prev = h
            h = o * tc
            hs[t] = h
            caches.append((x, h_prev, c_prev, i, f, o, g, tc))
        return hs, caches

    def backward_seq(self, caches, dhs: np.ndarray):
        """dhs: (T,H) 对每步 h_t 的梯度；返回 [dWx, dWh, db]。"""
        H = self.hidden
        dWx = np.zeros(self.Wx.shape, dtype=np.float64)
        dWh = np.zeros(self.Wh.shape, dtype=np.float64)
        db = np.zeros(self.b.shape, dtype=np.float64)
        dh_next = np.zeros(H, dtype=np.float64)
        dc_next = np.zeros(H, dtype=np.float64)
        for t in reversed(range(len(caches))):
            x, h_prev, c_prev, i, f, o, g, tc = caches[t]
            dh = dhs[t] + dh_next
            do = dh * tc
            dc = dc_next + dh * o * (1.0 - tc * tc)
            di = dc * g
            df = dc * c_prev
            dg = dc * i
            dz = np.concatenate([
                di * i * (1.0 - i),
                df * f * (1.0 - f),
                do * o * (1.0 - o),
                dg * (1.0 - g * g),
            ])
            dWx += np.outer(x, dz)
            dWh += np.outer(h_prev, dz)
            db += dz
            dh_next = self.Wh @ dz
            dc_next = dc * f
        return [dWx, dWh, db]

    def backward_head(self, hs: np.ndarray, dout: np.ndarray):
        dW2 = hs.T @ dout
        db2 = dout.sum(axis=0)
        dhs = dout @ self.W2.T
        return dhs, dW2, db2


class PPOAgentLSTMDiscrete:
    """PPO（离散动作 + LSTM 记忆）。

    与 `PPOAgentDiscrete` 的区别：观测先经过 LSTM，再输出 logits / value。
    PPO 更新用「存储状态 + 分块 BPTT」：rollout 时记录每步的隐状态，
    训练时按 chunk_len 截断序列，用 rollout 时存储的 (h, c) 作为块初始状态。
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
        minibatch: int = 256,
        chunk_len: int = 64,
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
        self.chunk_len = chunk_len

        self.actor = LSTMNet(obs_dim, hidden, action_dim * n_bins)
        self.critic = LSTMNet(obs_dim, hidden, 1)
        if mid_bin_bias:
            self.actor.b2.reshape(action_dim, n_bins)[:, n_bins // 2] = mid_bin_bias

        self.lr = lr
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps_adam = 1e-5
        self._adam_t = 0
        self._adam_actor = [(np.zeros_like(p), np.zeros_like(p))
                            for p in self.actor.params()]
        self._adam_critic = [(np.zeros_like(p), np.zeros_like(p))
                             for p in self.critic.params()]

    # ------------------------------------------------------------------ #
    # 并行 rollout：权重导出 / 导入
    # ------------------------------------------------------------------ #
    def get_weights(self) -> dict:
        return {
            "actor": [p.copy() for p in self.actor.params()],
            "critic": [p.copy() for p in self.critic.params()],
        }

    def set_weights(self, weights: dict) -> None:
        for dst, src in zip(self.actor.params(), weights["actor"]):
            dst[...] = src
        for dst, src in zip(self.critic.params(), weights["critic"]):
            dst[...] = src

    # ------------------------------------------------------------------ #
    # 采样
    # ------------------------------------------------------------------ #
    @staticmethod
    def _log_softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    def _sample_bins(self, logits: np.ndarray) -> np.ndarray:
        p = np.exp(self._log_softmax(logits))
        u = np.random.random(self.action_dim)
        actions = (u[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
        return np.clip(actions, 0, self.n_bins - 1)

    def init_state(self):
        """返回 (h_actor, c_actor, h_critic, c_critic)，每个都是 1-D 零向量。"""
        H = self.actor.hidden
        z = np.zeros(H, dtype=np.float32)
        return (z, z.copy(), z.copy(), z.copy())

    def sample(self, obs: np.ndarray, hc: tuple):
        """返回 (动作 bin, log 概率, 价值, 新隐状态)。"""
        ha, ca, hv, cv = hc
        ha, ca = self.actor.step(obs, ha, ca)
        hv, cv = self.critic.step(obs, hv, cv)
        logits = self.actor.head(ha).reshape(self.action_dim, self.n_bins)
        actions = self._sample_bins(logits)
        logp = float(self._log_softmax(logits)[
            np.arange(self.action_dim), actions].sum())
        value = float(self.critic.head(hv)[0])
        return actions.astype(np.int64), logp, value, (ha, ca, hv, cv)

    def act(self, obs: np.ndarray, hc: tuple, deterministic: bool = False):
        """推理：返回 (动作, 新隐状态)；deterministic=True 时逐维 argmax。"""
        ha, ca, hv, cv = hc
        ha, ca = self.actor.step(obs, ha, ca)
        hv, cv = self.critic.step(obs, hv, cv)
        logits = self.actor.head(ha).reshape(self.action_dim, self.n_bins)
        if deterministic:
            action = np.argmax(logits, axis=1).astype(np.int64)
        else:
            action = self._sample_bins(logits).astype(np.int64)
        return action, (ha, ca, hv, cv)

    # ------------------------------------------------------------------ #
    # 训练（存储状态 + 分块 BPTT）
    # ------------------------------------------------------------------ #
    def _adam(self, param, grad, slots, scale: float = 1.0):
        m, v = slots
        g = (grad * scale).astype(np.float32)
        norm = float(np.linalg.norm(g))
        if norm > self.max_grad_norm:
            g = g * (self.max_grad_norm / (norm + 1e-8))
        m *= self.beta1
        m += (1.0 - self.beta1) * g
        v *= self.beta2
        v += (1.0 - self.beta2) * (g * g)
        m_hat = m / (1.0 - self.beta1 ** self._adam_t)
        v_hat = v / (1.0 - self.beta2 ** self._adam_t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps_adam)

    def _update_chunks(self, mb, eps, M):
        """对一个 minibatch 的若干 chunk 累积梯度并做一次 Adam 更新。"""
        A, B = self.action_dim, self.n_bins
        H = self.actor.hidden
        zeros_h = np.zeros(H, dtype=np.float64)
        ga = [np.zeros_like(p, dtype=np.float64) for p in self.actor.params()]
        gc = [np.zeros_like(p, dtype=np.float64) for p in self.critic.params()]
        actor_sum = critic_sum = entropy_sum = 0.0

        for ei, s0, s1 in mb:
            e = eps[ei]
            n = s1 - s0
            obs = e["obs"][s0:s1]
            act = e["act"][s0:s1]
            ha0 = e["ha"][s0 - 1] if s0 > 0 else zeros_h
            ca0 = e["ca"][s0 - 1] if s0 > 0 else zeros_h
            hv0 = e["hv"][s0 - 1] if s0 > 0 else zeros_h
            cv0 = e["cv"][s0 - 1] if s0 > 0 else zeros_h

            hs, acaches = self.actor.forward_seq(obs, ha0, ca0)
            vs, ccaches = self.critic.forward_seq(obs, hv0, cv0)

            # ---- actor ----
            logits = (hs @ self.actor.W2 + self.actor.b2).reshape(n, A, B)
            logp_all = self._log_softmax(logits)
            row = np.arange(n)[:, None]
            dim_idx = np.arange(A)[None, :]
            logp_new = logp_all[row, dim_idx, act].sum(axis=1)
            ratio = np.exp(np.clip(logp_new - e["logp"][s0:s1], -20.0, 20.0))
            adv = e["adv"][s0:s1]
            surr1 = ratio * adv
            surr2 = np.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv
            actor_sum += float(-np.minimum(surr1, surr2).sum())

            p = np.exp(logp_all)
            entropy_per = -(p * logp_all).sum(axis=2)
            entropy_sum += float(entropy_per.sum())

            grad_logp = np.where(surr1 <= surr2, ratio * adv, 0.0)
            dlogp = -grad_logp / M
            onehot = np.zeros_like(p)
            onehot[row, dim_idx, act] = 1.0
            dlogits = dlogp[:, None, None] * (onehot - p)
            dlogits += (self.entropy_coef / M) * p * (logp_all + entropy_per[:, :, None])
            dlogits2 = dlogits.reshape(n, -1)

            dh, dW2, db2 = self.actor.backward_head(hs, dlogits2)
            ga[3] += dW2
            ga[4] += db2
            glstm = self.actor.backward_seq(acaches, dh)
            for k in range(3):
                ga[k] += glstm[k]

            # ---- critic ----
            value = vs @ self.critic.W2[:, 0] + self.critic.b2[0]
            ret = e["ret"][s0:s1]
            critic_sum += float(((value - ret) ** 2).sum())
            dvalue = 2.0 * (value - ret) / M
            dhv, cW2, cb2 = self.critic.backward_head(vs, dvalue[:, None])
            gc[3] += cW2
            gc[4] += cb2
            glstm_c = self.critic.backward_seq(ccaches, dhv)
            for k in range(3):
                gc[k] += glstm_c[k]

        self._adam_t += 1
        for g, p, slots in zip(ga, self.actor.params(), self._adam_actor):
            self._adam(p, g, slots)
        for g, p, slots in zip(gc, self.critic.params(), self._adam_critic):
            self._adam(p, g, slots, scale=self.value_coef)

        return actor_sum / M, critic_sum / M, entropy_sum / M

    def train(self, trajectories: list[dict]) -> dict:
        all_adv = np.concatenate([t["adv"] for t in trajectories])
        adv_mu = float(all_adv.mean())
        adv_sd = float(all_adv.std()) + 1e-8

        eps = []
        for t in trajectories:
            eps.append({
                "obs": np.asarray(t["obs"], dtype=np.float64),
                "act": np.asarray(t["act"], dtype=np.int64),
                "logp": np.asarray(t["logp"], dtype=np.float64),
                "adv": (np.asarray(t["adv"], dtype=np.float64) - adv_mu) / adv_sd,
                "ret": np.asarray(t["ret"], dtype=np.float64),
                "ha": np.asarray(t["ha"], dtype=np.float64),
                "ca": np.asarray(t["ca"], dtype=np.float64),
                "hv": np.asarray(t["hv"], dtype=np.float64),
                "cv": np.asarray(t["cv"], dtype=np.float64),
            })

        chunks = []
        for ei, e in enumerate(eps):
            T = len(e["obs"])
            for s in range(0, T, self.chunk_len):
                chunks.append((ei, s, min(s + self.chunk_len, T)))

        total_actor = total_critic = total_entropy = 0.0
        n_updates = 0
        for _ in range(self.epochs):
            order = np.random.permutation(len(chunks))
            mb, mb_steps = [], 0
            for ci in order:
                ei, s0, s1 = chunks[ci]
                mb.append((ei, s0, s1))
                mb_steps += s1 - s0
                if mb_steps >= self.minibatch:
                    al, cl, en = self._update_chunks(mb, eps, mb_steps)
                    total_actor += al
                    total_critic += cl
                    total_entropy += en
                    n_updates += 1
                    mb, mb_steps = [], 0
            if mb:
                al, cl, en = self._update_chunks(mb, eps, mb_steps)
                total_actor += al
                total_critic += cl
                total_entropy += en
                n_updates += 1

        return {
            "actor_loss": total_actor / max(1, n_updates),
            "critic_loss": total_critic / max(1, n_updates),
            "entropy": total_entropy / max(1, n_updates),
        }

    # ------------------------------------------------------------------ #
    # 存取
    # ------------------------------------------------------------------ #
    def save(self, path: str):
        np.savez(
            path,
            aWx=self.actor.Wx, aWh=self.actor.Wh, ab=self.actor.b,
            aW2=self.actor.W2, ab2=self.actor.b2,
            cWx=self.critic.Wx, cWh=self.critic.Wh, cb=self.critic.b,
            cW2=self.critic.W2, cb2=self.critic.b2,
            meta=np.array([self.obs_dim, self.action_dim, self.n_bins,
                           self.actor.hidden]),
        )

    def load(self, path: str):
        d = np.load(path)
        if "aWx" not in d.files:
            raise ValueError("checkpoint 不是 LSTM 策略（缺少 aWx）；请去掉 --lstm")
        if (int(d["aWx"].shape[0]) != self.obs_dim
                or int(d["aW2"].shape[1]) != self.action_dim * self.n_bins):
            raise ValueError(
                f"checkpoint 与当前 LSTM 结构不匹配："
                f"obs={int(d['aWx'].shape[0])}, out={int(d['aW2'].shape[1])}；"
                f"当前 obs={self.obs_dim}, out={self.action_dim * self.n_bins}"
            )
        self.actor.Wx = d["aWx"]; self.actor.Wh = d["aWh"]; self.actor.b = d["ab"]
        self.actor.W2 = d["aW2"]; self.actor.b2 = d["ab2"]
        self.critic.Wx = d["cWx"]; self.critic.Wh = d["cWh"]; self.critic.b = d["cb"]
        self.critic.W2 = d["cW2"]; self.critic.b2 = d["cb2"]

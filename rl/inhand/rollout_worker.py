"""
并行 rollout 的 worker（multiprocessing.Pool 子进程）。

每个子进程各持有一份独立的 `InHandEnv` 和策略副本（MLP 或 LSTM）；
主进程每轮把当前策略权重 + 课程参数广播过来，worker 跑完整回合后
返回与 `train_inhand.rollout()` 完全相同结构的轨迹字典。

为什么用多进程而不是线程：实测（i5-13420H，6 环境）
线程受 GIL 限制只有 2.7x，多进程 4.0x；进程间只传权重（~0.5 MB）
和轨迹数组，开销可以忽略。
"""
from __future__ import annotations

import numpy as np

from inhand_env import InHandEnv
from ppo import PPOAgentDiscrete, PPOAgentLSTMDiscrete

_ENV: InHandEnv | None = None
_AGENT = None
_POLICY = "mlp"


def init_worker(xml_path: str, action_mode: str, history_len: int,
                action_penalty: float, n_bins: int, seed: int,
                policy: str = "mlp", goal_min_gap: float = 0.05) -> None:
    """Pool 初始化器：每个子进程创建一次环境和策略。"""
    global _ENV, _AGENT, _POLICY
    _POLICY = policy
    _ENV = InHandEnv(
        xml_path=xml_path,
        action_mode=action_mode,
        n_bins=n_bins,
        history_len=history_len,
        action_penalty=action_penalty,
        goal_min_gap=goal_min_gap,
        render=False,
        seed=seed,
    )
    if policy == "lstm":
        _AGENT = PPOAgentLSTMDiscrete(_ENV.obs_dim, _ENV.action_dim,
                                       n_bins=_ENV.n_bins)
    else:
        _AGENT = PPOAgentDiscrete(_ENV.obs_dim, _ENV.action_dim,
                                  n_bins=_ENV.n_bins)


def _gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
         gamma: float, lam: float):
    """与 train_inhand.compute_gae 一致的逐回合 GAE（回合内 done 只出现在末尾）。"""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float64)
    last = 0.0
    for t in reversed(range(n)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values[:n]


def run_episode(task: tuple) -> dict:
    """采集一条完整回合。task = (weights, cfg, seed)。"""
    weights, cfg, seed = task
    _ENV.rng = np.random.default_rng(seed)
    _ENV.horizon = int(cfg["horizon"])
    _ENV.set_goal_mode(cfg["goal_mode"])
    _ENV.set_goal_angle(float(cfg["goal_angle"]))
    _ENV.set_goal_tol(float(cfg["goal_tol"]))
    _AGENT.set_weights(weights)

    recurrent = _POLICY == "lstm"
    hc = _AGENT.init_state() if recurrent else None
    obs_list, act_list, logp_list, rew_list, val_list, dones = [], [], [], [], [], []
    hs_list = {"ha": [], "ca": [], "hv": [], "cv": []}

    obs = _ENV.reset()
    done = truncated = False
    goals = 0
    dropped = False
    while not (done or truncated):
        if recurrent:
            act, logp, value, hc = _AGENT.sample(obs, hc)
            hs_list["ha"].append(hc[0])
            hs_list["ca"].append(hc[1])
            hs_list["hv"].append(hc[2])
            hs_list["cv"].append(hc[3])
        else:
            act, logp, value = _AGENT.sample(obs)
        next_obs, reward, done, truncated, info = _ENV.step(act)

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
        hv, _ = _AGENT.critic.step(obs, hc[2], hc[3])
        last_value = float(_AGENT.critic.head(hv)[0])
    else:
        last_value = float(_AGENT.critic.forward(obs[None, :])[0, 0])

    rewards = np.array(rew_list, dtype=np.float64)
    values = np.array(val_list + [last_value], dtype=np.float64)
    adv, ret = _gae(rewards, values, np.array(dones, dtype=np.float64),
                    _AGENT.gamma, _AGENT.lam)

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
        for k, v in hs_list.items():
            out[k] = np.array(v, dtype=np.float32)
    return out

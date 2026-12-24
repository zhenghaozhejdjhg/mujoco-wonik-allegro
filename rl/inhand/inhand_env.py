"""
Shadow Hand 掌内立方体再定向（In-hand Cube Reorientation）
—— 复现 OpenAI 2018《Learning Dexterous In-Hand Manipulation》的仿真环境（状态输入版）。

与论文对齐的部分
----------------
- Shadow Hand E3M5：24 关节 / 20 电机（四指远端 J1+J2 用腱耦合，见模型 XML）
- 5 cm 立方体，固定基座、掌心朝上
- 控制周期 80 ms（40 × 2 ms 物理步）
- 动作：18 维手指电机（手腕锁死，与论文的固定基座一致），
  每维 11 个等宽 bin 的离散动作（论文原版），
  bin 值映射到 [-1,1] 后作为相对当前关节角/腱长度的目标增量
- 动作经 EMA 平滑（系数 0.3 / 80ms）
- 目标 = 期望姿态四元数；误差 d = 当前与目标姿态之间的旋转角
- 奖励 r_t = d_t - d_{t+1}；达成（d < 0.4 rad，可课程退火）+5；掉落 -20
- 掉落 / 8 秒未达成当前目标 → 回合结束

相对论文的简化（为了单机纯 NumPy PPO 可训练）
------------------------------------------
- 状态输入，无视觉、无 LSTM；无域随机化、观测噪声、动作延迟
- 物理步长 2 ms（论文 8 ms；该模型的位置伺服在 8 ms 下接触会发散）
- `action_mode="continuous"` 可切回连续高斯动作做对照（非论文原版）

观测
-----
单帧 65 维：手 qpos(24) + 手 qvel(24) + 立方体位置(3) + 四元数(4) +
立方体线速度(3) + 角速度(3) + 目标四元数(4)。

为了弥补 MLP 无记忆的缺陷（finger gaiting 需要短期历史），
默认把最近 `history_len` 帧观测 + 上一步实际动作拼起来：
history_len=4 时观测为 4×65 + 20 = 280 维（历史 4 帧 + 上一步动作）。
`history_len=0` 退回单帧 65 维（用于加载旧 checkpoint 做对照）。

动作（20 维 × 11 bins）
---------------------
论文原版：每个电机的动作离散成 11 个等宽 bin（覆盖 [-1,1]）。
实际目标 = 当前值 + a·delta_max，再裁剪到关节/腱行程，最后做 EMA 平滑。
`action_mode="continuous"` 可切回连续动作做对照。
"""
from __future__ import annotations

import os

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))          # rl/inhand
ROOT = os.path.dirname(os.path.dirname(HERE))              # 项目根目录
DEFAULT_XML = os.path.join(ROOT, "model", "shadow-hand", "shadow-hand-inhand.xml")

# --------------------------------------------------------------------------- #
# 论文常数
# --------------------------------------------------------------------------- #
CTRL_DT = 0.08                 # 80 ms / 控制步
GOAL_TOL = 0.4                 # rad，目标达成容差
GOAL_BONUS = 5.0
DROP_PENALTY = -20.0
GOAL_TIME_LIMIT = 8.0          # 每个目标最多 8 s
EMA_ALPHA = 0.3                # 动作平滑系数（论文 0.3 / 80ms）

# 模型内固定的腱耦合对（tendon 名 -> 两个关节名）
TENDON_PAIRS = {
    "rh_FFJ0": ("rh_FFJ2", "rh_FFJ1"),
    "rh_MFJ0": ("rh_MFJ2", "rh_MFJ1"),
    "rh_RFJ0": ("rh_RFJ2", "rh_RFJ1"),
    "rh_LFJ0": ("rh_LFJ2", "rh_LFJ1"),
}

# 复位时的手型：四指弯曲包住立方体、拇指对掌（在 Menagerie 软位置伺服下实测稳定）
READY_POSE = {
    "rh_WRJ1": 0.0, "rh_WRJ2": 0.0,
    "rh_FFJ4": 0.0, "rh_FFJ3": 1.50, "rh_FFJ2": 0.50, "rh_FFJ1": 0.60,
    "rh_MFJ4": 0.0, "rh_MFJ3": 1.50, "rh_MFJ2": 0.50, "rh_MFJ1": 0.60,
    "rh_RFJ4": 0.0, "rh_RFJ3": 1.50, "rh_RFJ2": 0.50, "rh_RFJ1": 0.60,
    "rh_LFJ5": 0.00, "rh_LFJ4": 0.05, "rh_LFJ3": 1.50, "rh_LFJ2": 0.50, "rh_LFJ1": 0.60,
    "rh_THJ5": -0.20, "rh_THJ4": 1.10, "rh_THJ3": 0.10, "rh_THJ2": 0.50, "rh_THJ1": 0.80,
}

# 立方体在掌心局部坐标里的初始位置（palm 局部：-y 是掌心法向，+z 指向手指）
CUBE_INIT_LOCAL = np.array([0.004, -0.042, 0.050], dtype=np.float64)


# --------------------------------------------------------------------------- #
# 四元数工具（MuJoCo 使用 w x y z）
# --------------------------------------------------------------------------- #
def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_angle(a: np.ndarray, b: np.ndarray) -> float:
    """两个姿态之间的旋转角（0..pi）。四元数符号不影响结果。"""
    d = abs(float(np.dot(a, b)))
    return 2.0 * np.arccos(min(1.0, d))


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    s = np.sin(0.5 * angle)
    return np.array([np.cos(0.5 * angle), axis[0] * s, axis[1] * s, axis[2] * s])


def random_quat(rng: np.random.Generator) -> np.ndarray:
    """均匀随机 SO(3) 四元数（wxyz）。"""
    u1, u2, u3 = rng.random(3)
    return np.array([
        np.sqrt(1.0 - u1) * np.sin(2 * np.pi * u2),
        np.sqrt(1.0 - u1) * np.cos(2 * np.pi * u2),
        np.sqrt(u1) * np.sin(2 * np.pi * u3),
        np.sqrt(u1) * np.cos(2 * np.pi * u3),
    ])[[3, 0, 1, 2]]  # xyzw -> wxyz


def canon_quat(q: np.ndarray) -> np.ndarray:
    """把四元数规范到 w >= 0，避免 q / -q 让网络看到跳变。"""
    return q if q[0] >= 0 else -q


class InHandEnv:
    """掌内立方体再定向环境（Gymnasium 风格，纯 MuJoCo + NumPy）。"""

    def __init__(
        self,
        xml_path: str = DEFAULT_XML,
        goal_mode: str = "3d",          # "3d" 随机 3D 目标 / "yaw" 只绕世界 z 轴
        goal_angle: float = np.pi,      # 新目标相对当前姿态的最大旋转角
        horizon: int = 600,             # 每回合最多 RL 步
        goal_steps_limit: int = int(GOAL_TIME_LIMIT / CTRL_DT),
        action_mode: str = "discrete",  # "discrete"（论文 11 bins）/ "continuous"
        n_bins: int = 11,
        history_len: int = 4,           # 观测历史帧数；0 = 单帧（旧 checkpoint）
        action_penalty: float = 0.0,    # 动作变化惩罚系数（抑制 bin 抖动；论文为 0）
        goal_min_gap: float = 0.05,     # 目标角至少比容差大多少（演示可调大以看清转动）
        lock_wrist: bool = True,        # 锁死手腕（论文的手固定基座，动作只含手指）
        render: bool = False,
        seed: int | None = None,
    ):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)

        assert action_mode in ("discrete", "continuous")
        assert history_len >= 0
        self.action_mode = action_mode
        self.n_bins = int(n_bins)
        self.history_len = int(history_len)
        self.action_penalty = float(action_penalty)
        self.goal_min_gap = float(goal_min_gap)
        self.goal_mode = goal_mode
        self.goal_angle = float(goal_angle)
        self.horizon = int(horizon)
        self.goal_steps_limit = int(goal_steps_limit)
        self._render = render
        self._viewer = None
        self._viewer_failed = False

        # 每个 RL 动作推进的物理步数（2 ms * 40 = 80 ms）
        self.n_substeps = max(1, int(round(CTRL_DT / self.model.opt.timestep)))

        # ---------------- 句柄 ----------------
        self.palm_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rh_palm")
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self.cube_qpos_adr = int(self.model.jnt_qposadr[self.cube_jnt_id])
        self.cube_dof_adr = int(self.model.jnt_dofadr[self.cube_jnt_id])

        # ---------------- 手关节（qpos 前 24 维） ----------------
        self.hand_joints = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(self.model.njnt)
            if i != self.cube_jnt_id
        ]
        self.n_hand = len(self.hand_joints)  # 24
        self.hand_qpos_adr = np.array([
            int(self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            ]) for n in self.hand_joints
        ])
        self.hand_dof_adr = np.array([
            int(self.model.jnt_dofadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            ]) for n in self.hand_joints
        ])
        self.hand_lo = np.array([
            float(self.model.jnt_range[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n), 0
            ]) for n in self.hand_joints
        ])
        self.hand_hi = np.array([
            float(self.model.jnt_range[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n), 1
            ]) for n in self.hand_joints
        ])
        self.ready_pose = np.array([READY_POSE[n] for n in self.hand_joints], dtype=np.float64)

        # ---------------- 执行器（默认 18 维手指动作，手腕锁死） ----------------
        self.nu = self.model.nu
        self.act_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(self.nu)
        ]
        # 每个执行器对应 1 个关节或 2 个腱耦合关节
        self.act_joint_names: list[list[str]] = []
        for i in range(self.nu):
            ttype = int(self.model.actuator_trntype[i])
            if ttype == int(mujoco.mjtTrn.mjTRN_JOINT):
                jid = int(self.model.actuator_trnid[i, 0])
                self.act_joint_names.append([
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                ])
            elif ttype == int(mujoco.mjtTrn.mjTRN_TENDON):
                tid = int(self.model.actuator_trnid[i, 0])
                tname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_TENDON, tid)
                self.act_joint_names.append(list(TENDON_PAIRS[tname]))
            else:
                raise RuntimeError(f"不支持的执行器传输类型: {self.act_names[i]}")

        self.act_lo = np.zeros(self.nu)
        self.act_hi = np.zeros(self.nu)
        self.delta_max = np.zeros(self.nu)
        for i, names in enumerate(self.act_joint_names):
            lo = hi = 0.0
            for n in names:
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                lo += float(self.model.jnt_range[jid, 0])
                hi += float(self.model.jnt_range[jid, 1])
            span = hi - lo
            self.act_lo[i], self.act_hi[i] = lo, hi
            # 每步最多走行程的 20%，夹在 [0.1, 0.7] rad
            self.delta_max[i] = float(np.clip(0.2 * span, 0.1, 0.7))

        # 论文的手固定基座、手腕不参与控制。若把手腕放进动作空间，
        # 策略会直接转整只手（连方块一起）来“达成目标”，而不是用手指搓方块。
        self.wrist_act_ids = [
            i for i, names in enumerate(self.act_joint_names)
            if any("WRJ" in n for n in names)
        ]
        if lock_wrist:
            keep = [i for i in range(self.nu) if i not in self.wrist_act_ids]
            self.policy_act_ids = np.array(keep, dtype=np.int64)
        else:
            self.policy_act_ids = np.arange(self.nu, dtype=np.int64)
        self.action_dim = int(len(self.policy_act_ids))

        # ---------------- 状态 ----------------
        self.base_obs_dim = self.n_hand * 2 + 3 + 4 + 3 + 3 + 4  # 65
        if self.history_len > 0:
            self.obs_dim = self.base_obs_dim * self.history_len + self.action_dim
        else:
            self.obs_dim = self.base_obs_dim
        self._hist: list[np.ndarray] = []
        self._prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self._ctrl_target = np.zeros(self.nu)
        self._goal_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self._goal_steps = 0
        self._steps = 0
        self.goals_achieved = 0
        self._dropped = False
        # 达成容差：默认论文的 0.4 rad，训练时可课程退火（0.6 -> 0.4）
        self.goal_tol = float(GOAL_TOL)

        if self._render:
            self._setup_viewer()

    # ------------------------------------------------------------------ #
    # 小工具
    # ------------------------------------------------------------------ #
    def _qpos(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return float(self.data.qpos[self.model.jnt_qposadr[jid]])

    def _act_ref(self) -> np.ndarray:
        """每个执行器当前的参考值（单关节=关节角，腱=两关节角之和）。"""
        ref = np.zeros(self.nu)
        for i, names in enumerate(self.act_joint_names):
            ref[i] = sum(self._qpos(n) for n in names)
        return ref

    def _cube_quat(self) -> np.ndarray:
        return self.data.qpos[self.cube_qpos_adr + 3:self.cube_qpos_adr + 7].copy()

    def _cube_pos(self) -> np.ndarray:
        return self.data.qpos[self.cube_qpos_adr:self.cube_qpos_adr + 3].copy()

    def _palm_pos(self) -> np.ndarray:
        return self.data.xpos[self.palm_id].copy()

    def _angle_to_goal(self) -> float:
        return quat_angle(self._cube_quat(), self._goal_quat)

    def _is_dropped(self) -> bool:
        rel = self._cube_pos() - self._palm_pos()
        return (np.linalg.norm(rel) > 0.13) or (rel[2] < -0.12)

    # ------------------------------------------------------------------ #
    # 目标采样
    # ------------------------------------------------------------------ #
    def set_goal_mode(self, mode: str, goal_angle: float | None = None):
        assert mode in ("3d", "yaw")
        self.goal_mode = mode
        if goal_angle is not None:
            self.goal_angle = float(goal_angle)

    def set_goal_angle(self, goal_angle: float):
        self.goal_angle = float(goal_angle)

    def set_goal_tol(self, tol: float):
        """设置达成容差（训练课程用；论文最终值 0.4 rad）。"""
        self.goal_tol = float(np.clip(tol, 0.05, np.pi))

    def sample_goal(self):
        """相对当前立方体姿态采一个新目标（目标四元数，容差见 self.goal_tol）。"""
        lo = self.goal_tol + max(0.0, self.goal_min_gap)
        hi = max(lo + 0.05, self.goal_angle)
        angle = self.rng.uniform(lo, hi)
        if self.goal_mode == "yaw":
            axis = np.array([0.0, 0.0, 1.0])
        else:
            axis = self.rng.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-12
        q_delta = quat_from_axis_angle(axis, angle)
        self._goal_quat = quat_mul(q_delta, self._cube_quat())
        self._goal_quat /= np.linalg.norm(self._goal_quat)

    # ------------------------------------------------------------------ #
    # 复位
    # ------------------------------------------------------------------ #
    def _place_cube(self, random_orientation: bool = True):
        palm_R = self.data.xmat[self.palm_id].reshape(3, 3)
        local = CUBE_INIT_LOCAL + np.array([
            self.rng.uniform(-0.004, 0.004),
            0.0,
            self.rng.uniform(-0.004, 0.004),
        ])
        pos = self._palm_pos() + palm_R @ local
        self.data.qpos[self.cube_qpos_adr:self.cube_qpos_adr + 3] = pos
        self.data.qpos[self.cube_qpos_adr + 3:self.cube_qpos_adr + 7] = (
            random_quat(self.rng) if random_orientation else np.array([1.0, 0.0, 0.0, 0.0])
        )
        # 立方体的 6 维速度清零
        self.data.qvel[self.cube_dof_adr:self.cube_dof_adr + 6] = 0.0

    def reset(self) -> np.ndarray:
        for attempt in range(5):
            mujoco.mj_resetData(self.model, self.data)

            # 手型：ready pose + 小幅噪声
            q = self.ready_pose + self.rng.normal(0.0, 0.035, self.n_hand)
            q = np.clip(q, self.hand_lo, self.hand_hi)
            self.data.qpos[self.hand_qpos_adr] = q
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)

            # 立方体：掌心上方 2 cm，随机朝向
            self._place_cube(random_orientation=True)
            mujoco.mj_forward(self.model, self.data)

            # 让位置伺服保持 ready pose，等立方体落稳（0.4 s）
            self._ctrl_target = self._act_ref()
            self.data.ctrl[:] = self._ctrl_target
            for _ in range(200):
                mujoco.mj_step(self.model, self.data)

            if not self._is_dropped():
                break
            # 掉落则重试；最后一次用稳定朝向
            if attempt == 4:
                mujoco.mj_resetData(self.model, self.data)
                self.data.qpos[self.hand_qpos_adr] = self.ready_pose
                mujoco.mj_forward(self.model, self.data)
                self._place_cube(random_orientation=False)
                mujoco.mj_forward(self.model, self.data)
                self._ctrl_target = self._act_ref()
                self.data.ctrl[:] = self._ctrl_target
                for _ in range(200):
                    mujoco.mj_step(self.model, self.data)

        self._goal_steps = 0
        self._steps = 0
        self.goals_achieved = 0
        self._dropped = False
        self.sample_goal()

        # 观测历史：用复位后的第一帧填满，保证 PPO 输入维度一致
        base = self._base_obs()
        self._hist = [base.copy() for _ in range(self.history_len)]
        self._prev_action = np.zeros(self.action_dim, dtype=np.float32)

        if self._viewer is not None:
            self.sync_viewer(force=True)
        return self._get_obs()

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def _base_obs(self) -> np.ndarray:
        """单帧 65 维观测（不含历史）。"""
        qpos_hand = np.array([self.data.qpos[a] for a in self.hand_qpos_adr])
        qvel_hand = np.array([self.data.qvel[a] for a in self.hand_dof_adr])
        cq = self.cube_qpos_adr
        cd = self.cube_dof_adr
        obs = np.concatenate([
            qpos_hand,
            qvel_hand,
            self.data.qpos[cq:cq + 3],
            canon_quat(self.data.qpos[cq + 3:cq + 7]),
            self.data.qvel[cd:cd + 3],
            self.data.qvel[cd + 3:cd + 6],
            canon_quat(self._goal_quat),
        ])
        return obs.astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        """history_len>0 时返回「历史帧 + 上一步动作」，否则返回单帧。"""
        if self.history_len == 0:
            return self._base_obs()
        return np.concatenate([*self._hist, self._prev_action]).astype(np.float32)

    def _push_history(self, action_norm: np.ndarray):
        """记录实际执行的动作；history_len>0 时同时推入最新一帧观测。"""
        self._prev_action = np.asarray(action_norm, dtype=np.float32)
        if self.history_len == 0:
            return
        self._hist.append(self._base_obs())
        if len(self._hist) > self.history_len:
            self._hist.pop(0)

    # ------------------------------------------------------------------ #
    # 单步
    # ------------------------------------------------------------------ #
    def step(self, action: np.ndarray):
        if self.action_mode == "discrete":
            # 论文：每维 11 个等宽 bin，bin i -> -1 + 2i/(n_bins-1)
            idx = np.clip(np.asarray(action, dtype=np.int64), 0, self.n_bins - 1)
            a = idx.astype(np.float64) / (self.n_bins - 1) * 2.0 - 1.0
        else:
            a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d_before = self._angle_to_goal()

        # 相对目标：ref + a * delta_max，裁剪到行程，再做 EMA 平滑
        raw = self._act_ref()
        raw[self.policy_act_ids] += a * self.delta_max[self.policy_act_ids]
        raw = np.clip(raw, self.act_lo, self.act_hi)
        if len(self.wrist_act_ids):
            raw[self.wrist_act_ids] = 0.0     # 手腕固定在零位（不进动作空间）
        self._ctrl_target = (1.0 - EMA_ALPHA) * self._ctrl_target + EMA_ALPHA * raw
        self.data.ctrl[:] = self._ctrl_target

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        d_after = self._angle_to_goal()
        reward = d_before - d_after

        # 动作变化惩罚：抑制离散 bin 来回抖（论文没有这一项，默认系数 0）
        action_delta = float(np.mean(np.abs(a - self._prev_action)))
        reward -= self.action_penalty * action_delta

        success = False
        if d_after < self.goal_tol:
            reward += GOAL_BONUS
            self.goals_achieved += 1
            success = True
            self.sample_goal()
            self._goal_steps = 0

        self._dropped = self._is_dropped()
        done = self._dropped
        if self._dropped:
            reward += DROP_PENALTY

        self._goal_steps += 1
        self._steps += 1
        self._push_history(a)
        truncated = (not done) and (
            self._goal_steps >= self.goal_steps_limit
            or self._steps >= self.horizon
            or self.goals_achieved >= 50   # 论文：连续 50 个目标后结束
        )

        info = {
            "success": success,
            "dropped": self._dropped,
            "goals": self.goals_achieved,
            "d": d_after,
            "cube_pos": self._cube_pos(),
            "cube_height": float(self._cube_pos()[2] - self._palm_pos()[2]),
        }
        if self._viewer is not None:
            self.sync_viewer()
        return self._get_obs(), float(reward), bool(done), bool(truncated), info

    # ------------------------------------------------------------------ #
    # 可视化（可选）
    # ------------------------------------------------------------------ #
    def _setup_viewer(self):
        if self._viewer is not None or self._viewer_failed:
            return
        try:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        except Exception as exc:
            self._viewer = None
            self._viewer_failed = True
            print(f"[viewer] 打开查看器失败，降级为无窗口运行：{exc}")
            return
        try:
            v = self._viewer
            # 跟随立方体的特写镜头：默认视角太远且被手指遮挡，看不出方块转动
            try:
                v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                v.cam.trackbodyid = self.cube_body_id
            except Exception:
                pass
            v.cam.distance = 0.26
            v.cam.azimuth = 40.0
            v.cam.elevation = -40.0
            v.cam.lookat[:] = self._cube_pos()
        except Exception:
            pass

    def sync_viewer(self, force: bool = False):
        if self._viewer is None:
            if not self._viewer_failed and self._render:
                self._setup_viewer()
            return
        try:
            if force or self._viewer.is_running():
                self._viewer.sync()
        except Exception:
            self._viewer = None

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None

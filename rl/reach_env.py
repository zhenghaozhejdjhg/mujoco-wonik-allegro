"""
UR5e 定点到达（Reach）强化学习环境 —— Gymnasium 风格，纯 MuJoCo + numpy。

- 状态 S：末端到目标的向量 (3) + 末端当前位置 (3) + 关节角度 sin/cos (12)
  （共 18 维；目标用「相对向量」表示，天然支持后续改成随机目标点）
- 动作 A：6 个关节的力矩（N·m），策略输出经 tanh 归一化到 [-1,1] 后乘 ctrl_scale
- 奖励 R：稠密负距离 + 到达 bonus + 动作惩罚
- 状态转移 P：MuJoCo 物理引擎推进 dt

只依赖：mujoco、numpy。不依赖 gymnasium（如需注册 gym 环境可自行加）。
"""
from __future__ import annotations

import numpy as np
import mujoco

# 项目内 UR5e 模型（绝对路径由调用方传入，避免相对路径问题）
DEFAULT_XML = "model/universal-robots-ur5e/universal-robots-ur5e.xml"


class ReachEnv:
    """UR5e 机械臂末端到达指定目标点的环境。

    参数
    ----
    xml_path : str
        MuJoCo MJCF 模型路径。
    target : np.ndarray 或 None
        目标点 (3,)。None 时每回合随机采样一个目标。
    ctrl_scale : float
        力矩控制缩放（策略输出 ∈ [-1,1] → 实际力矩 ∈ [-ctrl_scale, ctrl_scale]）。
    horizon : int
        每个 episode 的最大步数。
    reach_dist : float
        判定「到达」的距离阈值（米）。
    render : bool
        是否开启可视化（训练时通常关掉）。
    """

    def __init__(
        self,
        xml_path: str = DEFAULT_XML,
        target: np.ndarray | None = None,
        ctrl_scale: float = 60.0,
        horizon: int = 200,
        reach_dist: float = 0.04,
        render: bool = False,
        control_mode: str = "pd",   # "pd"（PD+重力补偿，推荐） 或 "torque"（纯力矩）
    ):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.ctrl_scale = ctrl_scale
        self.horizon = horizon
        self.reach_dist = reach_dist
        self._render = render
        self.control_mode = control_mode

        # PD 控制器增益（关节空间）
        self.kp = 80.0    # N·m/rad
        self.kd = 8.0     # N·m/(rad/s)
        # 目标关节角度相对 home 的最大偏移（弧度）
        self.delta_max = 1.5

        # 末端 site 与关节 id
        self.eef_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ur5e_eef_site")
        self.jnt_ids = list(range(self.model.nu))  # 6 个旋转关节，与 6 个 motor 一一对应
        self.nu = self.model.nu

        # 动作/状态维度
        self.action_dim = self.nu                      # 6
        self.obs_dim = 3 + 3 + 2 * self.nu             # 18

        # 目标点：固定 or 每回合随机
        self._fixed_target = (
            np.asarray(target, dtype=np.float64).reshape(3) if target is not None else None
        )
        # 默认可达目标（用于固定模式；也作为随机模式的中心）
        self.default_target = np.array([0.5, 0.2, 0.35], dtype=np.float64)

        # 稳定 home 姿态（经典 elbow-down）：eef ≈ [0.392, 0.134, 0.438]
        # 避免从 qpos=0 的水平伸直奇异姿态起步（重力矩 -52 N·m，极不稳定）
        self.home_qpos = np.array([0.0, -np.pi / 2, np.pi / 2, 0.0, 0.0, 0.0],
                                  dtype=np.float64)

        self.target = self.default_target.copy()
        self.t = 0

        # 随机目标采样范围（在 base 前方球形壳内，避开基座）
        self._target_rng = np.random.default_rng()

    # ------------------------------------------------------------------ #
    # 目标采样
    # ------------------------------------------------------------------ #
    def sample_target(self) -> np.ndarray:
        """在机械臂前方可达区域内采样一个目标点（笛卡尔）。"""
        rng = self._target_rng
        # 球坐标采样：半径 0.3~0.6，方位角 -0.8~0.8，高度 0.1~0.5
        r = rng.uniform(0.30, 0.60)
        theta = rng.uniform(-0.8, 0.8)
        z = rng.uniform(0.10, 0.50)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        return np.array([x, y, z], dtype=np.float64)

    # ------------------------------------------------------------------ #
    # 状态
    # ------------------------------------------------------------------ #
    def _get_obs(self) -> np.ndarray:
        eef = self.data.site_xpos[self.eef_id].copy()
        qpos = self.data.qpos.copy()          # 6 个关节角度（弧度）
        rel = self.target - eef
        return np.concatenate([rel, eef, np.sin(qpos), np.cos(qpos)]).astype(np.float32)

    # ------------------------------------------------------------------ #
    # 奖励
    # ------------------------------------------------------------------ #
    def _reward(self, dist: float) -> float:
        r = -dist * 1.0                       # 距离惩罚（主项）
        if dist < self.reach_dist:
            r += 1.0                          # 到达 bonus
        return r

    # ------------------------------------------------------------------ #
    # Gym 接口
    # ------------------------------------------------------------------ #
    def reset(self, target: np.ndarray | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        # 从稳定 home 姿态起步 + 轻微随机扰动，避免策略只记住一条轨迹
        q0 = self.home_qpos.copy()
        q0 += np.random.uniform(-0.05, 0.05, size=self.nu)
        self.data.qpos[:] = q0
        mujoco.mj_forward(self.model, self.data)

        self.target = (
            np.asarray(target, dtype=np.float64).reshape(3)
            if target is not None
            else (self._fixed_target.copy() if self._fixed_target is not None else self.sample_target())
        )
        self.t = 0
        if self._render:
            self._setup_viewer()
        return self._get_obs()

    def step(self, action: np.ndarray):
        # 动作 ∈ [-1,1]^6
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        if self.control_mode == "torque":
            # 纯力矩控制：策略输出力矩，需自行学重力补偿（很难收敛）
            self.data.ctrl[:] = a * self.ctrl_scale
        else:
            # PD + 重力补偿：策略输出「目标关节角度」的增量
            #   目标角度 = home_qpos + a * delta_max
            #   力矩 = kp*(q_target - q) - kd*qvel + 重力补偿
            q_target = self.home_qpos + a * self.delta_max
            self.data.ctrl[:] = (
                self.kp * (q_target - self.data.qpos[: self.nu])
                - self.kd * self.data.qvel[: self.nu]
                + self.data.qfrc_bias[: self.nu]
            )

        # 推进仿真
        for _ in range(self._substeps()):
            mujoco.mj_step(self.model, self.data)

        self.t += 1

        eef = self.data.site_xpos[self.eef_id]
        dist = float(np.linalg.norm(eef - self.target))
        reward = self._reward(dist)

        done = bool(dist < self.reach_dist)
        truncated = self.t >= self.horizon

        info = {
            "eef": eef.copy(),
            "target": self.target.copy(),
            "dist": dist,
            "success": done,
        }
        return self._get_obs(), reward, done, truncated, info

    def _substeps(self) -> int:
        """每个 RL 动作推进的物理步数（模拟 ~0.02s 的控制周期）。"""
        return max(1, int(round(0.02 / self.model.opt.timestep)))

    # ------------------------------------------------------------------ #
    # 可视化（可选）
    # ------------------------------------------------------------------ #
    def _setup_viewer(self):
        try:
            import mujoco.viewer
            if not hasattr(self, "_viewer") or self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        except Exception:
            self._viewer = None

    def render(self):
        if not hasattr(self, "_viewer") or self._viewer is None:
            self._setup_viewer()
        if self._viewer is not None:
            self._viewer.sync()

    def close(self):
        if getattr(self, "_viewer", None) is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None


if __name__ == "__main__":
    # 冒烟测试：随机动作跑 100 步，打印状态/奖励
    env = ReachEnv(render=False)
    obs = env.reset()
    print("obs shape:", obs.shape, "obs[:6] =", obs[:6])
    for i in range(100):
        a = np.random.uniform(-1, 1, env.action_dim)
        obs, r, done, trunc, info = env.step(a)
        if i % 20 == 0:
            print(f"step {i:3d}  eef={info['eef'].round(3)}  "
                  f"target={info['target'].round(3)}  dist={info['dist']:.3f}  r={r:.3f}")
    print("smoke test OK")

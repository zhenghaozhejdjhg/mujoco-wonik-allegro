"""
UR5e + LEAP Hand 抓球强化学习环境（Gymnasium 风格，纯 MuJoCo + numpy）。

- 状态 S：球相对掌心位置(3) + 掌心位置(3) + 球心高度/到掌心距离(2)
          + 臂关节角 sin/cos(12) + 手指关节角(16)  → 共 36 维
- 动作 A：臂 6 维（目标关节角增量）+ 手 16 维（手指闭合程度） → 共 22 维
- 奖励 R：掌心靠近球（稠密负距离）+ 手指闭合包裹 + 抬升 bonus + 抓取成功 bonus
- 状态转移 P：MuJoCo 物理引擎推进 dt（PD + 重力补偿控制）

只依赖：mujoco、numpy。
模型由 ur5e_leap.build_ur5e_leap() 动态组合（UR5e + LEAP Hand + 桌面 + 球）。
"""
from __future__ import annotations

import os

import numpy as np
import mujoco

import ur5e_leap as u


class GraspEnv:
    """UR5e + LEAP Hand 抓取桌面小球的强化学习环境。

    动作（22 维）：
      前 6 维：臂关节目标角度增量（相对 ARM_HOME），∈ [-1,1]。
      后 16 维：手指闭合程度，∈ [-1,1] → 映射到 [0,1] 后乘 hand_close。

    成功判据：球被抬离桌面顶（z > 桌顶 + 半径 + 阈值）。
    """

    # 已验证的手势（来自 rl/grasp/ur5e_leap.py 与决定性对照实验）
    #
    # ARM_HOME：掌背贴法兰、掌板中心在末端关节轴线上；掌面水平、
    # 手指朝 +x。球垫在 4cm 球座上；掌心按「闭合后」球的手内位置放置，
    # 闭合漂移 ~1cm，手部最低点 +0.031 m（桌面 +0.020），不穿桌。
    # 抓取实测：抬升 lift≈+0.085 m。
    # 关键：抬升必须靠 shoulder_lift(j1) **负方向**（实测斜率 dz/dj1 ≈ 0.44 m/rad）。
    ARM_HOME = np.array(
        [-0.102078, -1.323460, 2.204811, -2.452148, -1.570796, 3.039514],
        dtype=np.float64,
    )
    HAND_OPEN = np.zeros(16, dtype=np.float64)
    # 全闭合位形。实测钳口宽随闭合程度变化：
    #   0.0→0.209  0.5→0.124  0.8→0.073  1.0→0.0635 (m)，球径 0.060 m
    # 因此只有 close_frac≈1.0 才能夹住球，半闭合是夹不住的。
    HAND_CLOSE = np.array(
        [1.8, 0, 1.5, 1.5, 1.8, 0, 1.5, 1.5, 1.8, 0, 1.5, 1.5, 1.5, 0.5, 1.2, 0.8],
        dtype=np.float64,
    )
    # 抬升方向提示：j1（shoulder_lift）负向才是抬起掌心。
    # RL 的 a[1] 需为负值；下面 _reward 的 lift 项用「球心高度」度量，
    # 与臂的运动方向解耦，所以策略只需学到「j1 往负走」即可。
    LIFT_JOINT = 1
    LIFT_SIGN = -1.0
    LIFT_GAIN = 0.48   # dz/dj1 (m/rad)，实测

    # 逐关节动作缩放（乘在 arm_delta_max 之上）。
    #
    # ★ 这是本环境能训起来的关键。初始位形下掌心在 z≈0.058，桌面顶 z=0.020，
    #   球心 z=0.0455 —— 掌心几乎贴着球侧面，向下空间只有 3.8 cm。
    #   若 6 个臂关节都能偏转 ±0.5 rad，随机探索第一次采样就会把掌心砸向
    #   桌面。实测（rl/_out_diag2.txt）：未训练的 PPO 策略 **30/30 回合**在
    #   4~10 步内触发 ball_sunk（球心被压到 settle_z-0.02 以下），
    #   回合长度 mean=6.4，agent 完全没机会探索手指闭合 → 训练永远不进步。
    #
    #   物理事实（_dbg_liftdir.py 实测）：只有 j1 负向对抓取有用
    #   （dj1=-0.40 → dz=+0.1930、dxy=0.0036）；j1 正向只会把掌心压下去
    #   （dj1=+0.12 → dz=-0.047）。其余 5 个关节的偏移对抬升无益且危险。
    #
    #   因此：j1 负向保留完整 1.0 倍量程（可抬升 0.5*0.48=0.24 m，足够），
    #         其余方向压到 0.12 倍（≈0.06 rad，掌心位移 ~2 cm，安全）。
    ARM_SCALE_NEG = np.array([0.12, 1.0, 0.12, 0.12, 0.12, 0.12], dtype=np.float64)
    ARM_SCALE_POS = np.array([0.12, 0.12, 0.12, 0.12, 0.12, 0.12], dtype=np.float64)

    def __init__(
        self,
        ctrl_kp: float = 80.0,
        ctrl_kd: float = 8.0,
        arm_delta_max: float = 0.5,  # 臂偏移上限（rad）。抬升 0.10 m 只需 0.21 rad，
                                     # 0.5 已足够且探索空间更小、更易学。
        hand_speed: float = 0.20,   # 每 RL 步最多走完手部总行程的比例。
                                    # ★ 必须快：球放在 4cm 球座上，慢速闭合（0.02，
                                    #   约 50 步）会把球逐渐「挤」出球座（实测横向
                                    #   滑 9cm 掉下桌）；快速闭合（0.2，≈5 步）与
                                    #   放置控制器一致，球稳定被夹住（lift +0.21）。
        horizon: int = 500,
        lift_z: float = 0.04,   # 球心抬离初始高度多少算「抓取成功」（实测可达 0.15）
        reward_scale: float = 0.2,  # 奖励整体缩放。稠密项每步 ~4，乘 0.2 后 ~0.8，
                                    # 500 步累计 ~400；critic 的 return 尺度适中，
                                    # 配合 PPO 的 advantage 标准化可稳定训练。
        render: bool = False,
        seed: int | None = None,
    ):
        # 组合模型（UR5e + LEAP Hand + 桌面 + 球），编译一次复用
        spec = u.build_ur5e_leap()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        self.kp = ctrl_kp
        self.kd = ctrl_kd
        self.arm_delta_max = arm_delta_max
        self.hand_speed = hand_speed
        self.horizon = horizon
        self.lift_z = lift_z
        self.reward_scale = reward_scale
        self._render = render

        # 关键 body / 关节 id
        self.palm_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "leap_palm")
        self.ball_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.ball_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")

        # 手指几何 id 集合（body 名以 leap_ 开头且非 palm，即 if/mf/rf/th 各指节）。
        # 用于精确统计「手指接触球」，排除「球坐桌面」的天然接触。
        self._finger_geom_ids = set()
        for gi in range(self.model.ngeom):
            bid = self.model.geom_bodyid[gi]
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if bname and bname.startswith("leap_") and "palm" not in bname:
                self._finger_geom_ids.add(gi)

        # 四个指尖 body id（观测/奖励用）
        self._tip_body_ids = []
        for nm in ("leap_if_ds", "leap_mf_ds", "leap_rf_ds", "leap_th_ds"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, nm)
            if bid >= 0:
                self._tip_body_ids.append(bid)

        # 关节数：臂 6 + 手 16 = 22
        self.nu_arm = 6
        self.nu_hand = 16
        self.nu = self.nu_arm + self.nu_hand

        # 球的 freejoint qpos 地址（球是最后一个 body，freejoint 占 7 维）
        self.ball_qpos = self.model.nq - 7

        # 桌面顶高度（球初始坐桌面，球心 settle_z = 桌顶 + 半径）
        self.table_top = float(u.TABLE_POS[2] + u.TABLE_SIZE[2])
        self.ball_radius = float(u.BALL_RADIUS)

        # 动作/状态维度
        self.action_dim = self.nu                                  # 22
        self.obs_dim = 3 + 3 + 2 + 2 * self.nu_arm + self.nu_hand  # 36

        self.t = 0
        self._viewer = None
        self._viewer_failed = False
        self._rng = np.random.default_rng(seed)
        # 手部目标平滑：限制手指闭合速率，避免瞬间阶跃把球弹飞
        self._hand_target = self.HAND_OPEN.copy()
        self._succ_given = False
        # 成功闩锁：一旦 lift 超过阈值就置 True 并保持到回合结束。
        # 回合不再因成功而终止（见 step() 里的奖励黑客注释）。
        self._success = False

        # 记录「PD 稳态下的掌心位置」，仅供观测/调试参考。
        # 注意：PD 有稳态误差（关节会偏离目标 5~15°），但这是正常的——
        # 严格验证实验证明，只要目标恒为 ARM_HOME，掌心会稳定在
        # [0.4248 0.2435 0.1442] 且能成功抓球。切勿把漂移后的关节角
        # 当作新目标，那会造成二次漂移（已实测：掌心 y 漂 5 cm）。
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[: self.nu_arm] = self.ARM_HOME
        self.data.qpos[self.nu_arm : self.nu] = self.HAND_OPEN
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        q_t = np.concatenate([self.ARM_HOME, self.HAND_OPEN])
        for _ in range(400):
            self.data.ctrl[: self.nu] = (
                self.kp * (q_t - self.data.qpos[: self.nu])
                - self.kd * self.data.qvel[: self.nu]
                + self.data.qfrc_bias[: self.nu]
            )
            mujoco.mj_step(self.model, self.data)
        self.palm_home = self.data.xpos[self.palm_id].copy()
        self.q_arm_settled = self.data.qpos[: self.nu_arm].copy()

        # ★ 若要求可视化，在**进入物理循环之前**就把窗口开出来。
        #   旧实现是在第一次 render() 里惰性启动，一旦那次启动失败，
        #   就会每帧重试 → 每帧弹一个新窗口（详见 _setup_viewer 注释）。
        #   提前启动还有个好处：开窗失败时能立刻打印告警，用户马上知道
        #   该换成 --no-viewer，而不是跑到一半莫名其妙没有画面。
        if self._render:
            self._setup_viewer()

    # ------------------------------------------------------------------ #
    # 状态
    # ------------------------------------------------------------------ #
    def _get_obs(self) -> np.ndarray:
        palm = self.data.xpos[self.palm_id].copy()
        ball = self.data.xpos[self.ball_id].copy()
        rel = ball - palm                      # 球相对掌心
        dist = float(np.linalg.norm(rel))
        q_arm = self.data.qpos[: self.nu_arm]
        q_hand = self.data.qpos[self.nu_arm : self.nu].copy()
        return np.concatenate(
            [
                rel,                              # 3
                palm,                             # 3
                [ball[2], dist],                  # 2
                np.sin(q_arm), np.cos(q_arm),     # 12
                q_hand,                           # 16
            ]
        ).astype(np.float32)

    # ------------------------------------------------------------------ #
    # 奖励
    # ------------------------------------------------------------------ #
    def _finger_contacts(self) -> int:
        """球 geom 与手指几何的接触点数量（排除桌面/箱子/手掌）。"""
        n = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self.ball_geom_id:
                n += int(c.geom2 in self._finger_geom_ids)
            elif c.geom2 == self.ball_geom_id:
                n += int(c.geom1 in self._finger_geom_ids)
        return n

    def _tip_distance(self) -> float:
        """四个指尖 body 到球心的最小距离（m）。

        用指尖而不是指尖 geom，因为 geom 未命名；指尖 body 名固定为
        leap_{if,mf,rf,th}_ds。这个量是「是否快要碰到球」的最佳稠密信号：
          HAND_OPEN 时 0.11~0.16 m，HAND_CLOSE 时 0.00~0.03 m。
        """
        d = 1e9
        for nm in self._tip_body_ids:
            d = min(d, float(np.linalg.norm(self.data.xpos[nm] - self.data.xpos[self.ball_id])))
        return d

    def _ball_contacts(self) -> int:
        """球 geom 与其他几何的接触点数量（手指侧几何无名，用 id 判断）。"""
        n = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self.ball_geom_id or c.geom2 == self.ball_geom_id:
                n += 1
        return n

    def _reward(self, rel: np.ndarray, close_frac: float, lift: float,
                n_contact: int, tip_dist: float, palm_ball_dist: float) -> float:
        """分阶段稠密奖励（每步量级 ~0.5~4，便于 PPO 的 value 网络拟合）。

        设计依据（实测数据，见 rl/_out_scripted.txt 与 rl/_out_strict.txt）：
          - 初始状态：掌心距球 0.15 m、指尖距球 0.09~0.16 m，手已张到最大
            （HAND_OPEN=0 就是最大张开），所以**不需要学「张开手指」**。
          - 唯一要做的是：闭合手指（close_frac→1）+ shoulder_lift 负向抬升。
          - close_frac 达到 1.0 时接触 13 点、球被夹住；随后 j1 负向抬升
            dz球 可达 +0.14 m、接触 37 点。
          - 脚本策略总回报演化：每步 ~15 × 350 步 = 5888 → 压缩到每步 ≤4.5
            后 1170 → 再乘 reward_scale=0.2 后 **234**（已实测）。
            critic 是 MLP-128 + MSE，return 尺度控制在几百以内才能稳定收敛。

        分项（每步）：
          1) 指尖接近：1.0 * exp(-tip_dist/0.05)，∈(0,1]，学习主驱动。
          2) 闭合引导：0.5 * close_frac（指尖已进入 10 cm 内才给）。
          3) 夹持：1.0 * min(n_contact,3)/3，实测可达 37 点，3 点即算夹稳。
          4) 抬升：2.0 * clip(lift/lift_z, 0, 1)，夹住后才给，∈[0,2]。
          5) 成功：一次性 20（在 step() 里检测首次达标后发放）。
        """
        tip_r = float(np.exp(-tip_dist / 0.05))
        r_tip = 1.0 * tip_r
        r_close = 0.5 * close_frac * (1.0 if tip_dist < 0.10 else 0.0)
        r_grip = 1.0 * min(n_contact, 3) / 3.0
        lift_ratio = float(np.clip(lift / max(self.lift_z, 1e-6), 0.0, 1.0))
        r_lift = 2.0 * lift_ratio * (1.0 if n_contact >= 2 else 0.0)
        return (r_tip + r_close + r_grip + r_lift) * self.reward_scale

    # ------------------------------------------------------------------ #
    # Gym 接口
    # ------------------------------------------------------------------ #
    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)

        # 臂：从 home 起步。不随机扰动关节角——实测 ±0.05 rad 扰动会让
        # 掌心偏移 7~8 cm，指尖直接够不到球（0.19 m > 球半径+指长）。
        q_arm = self.ARM_HOME.copy()
        # 手：从张开起步（小幅扰动不影响）
        q_hand = self.HAND_OPEN + self._rng.uniform(-0.02, 0.02, size=self.nu_hand)
        # 球：放在球座上（球心 = 球座顶 + 半径），位置轻微扰动
        ball_pos = np.array(u.BALL_POS) + self._rng.uniform(-0.004, 0.004, size=3)
        ball_pos[2] = self.table_top + u.BALL_STAND_H + self.ball_radius

        self.data.qpos[: self.nu_arm] = q_arm
        self.data.qpos[self.nu_arm : self.nu] = q_hand
        self.data.qpos[self.ball_qpos : self.ball_qpos + 3] = ball_pos
        self.data.qpos[self.ball_qpos + 3 : self.ball_qpos + 7] = [1, 0, 0, 0]
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

        # 让球落稳（臂和手保持初始姿态）
        # 注意：必须用 PD + 重力补偿把臂和手"钉"在目标位姿，否则重力会让
        # 机械臂下垂 7~8 cm，掌心高度从 0.144 掉到 0.069，手指再也够不到球。
        #
        # 时长说明：实测 HAND_OPEN=zeros 时，球初始放在 z=0.05 恰好与指尖
        # geom 有微小干涉，会被顶到 z≈0.075 再慢慢落回桌面（需要 ~300 步）。
        # 若只跑 200 步，settle_z 会记录成 0.0694（球还在半空），导致后续
        # lift 基准错误、done 判据全乱。这里跑 600 步并显式取最后一段均值，
        # 确保 settle_z 是"球真正坐在桌面上"的高度。
        q_target = np.concatenate([q_arm, q_hand])
        for _ in range(600):
            self.data.ctrl[: self.nu] = (
                self.kp * (q_target - self.data.qpos[: self.nu])
                - self.kd * self.data.qvel[: self.nu]
                + self.data.qfrc_bias[: self.nu]
            )
            mujoco.mj_step(self.model, self.data)

        # 取最后 50 步的平均高度作为基准，抑制单帧噪声
        z_hist = []
        for _ in range(50):
            self.data.ctrl[: self.nu] = (
                self.kp * (q_target - self.data.qpos[: self.nu])
                - self.kd * self.data.qvel[: self.nu]
                + self.data.qfrc_bias[: self.nu]
            )
            mujoco.mj_step(self.model, self.data)
            z_hist.append(float(self.data.xpos[self.ball_id][2]))
        self.settle_z = float(np.mean(z_hist))
        self._hand_target = self.HAND_OPEN.copy()
        self._succ_given = False
        self._success = False
        self.t = 0
        # 窗口已在 __init__ 里开好；这里只做幂等兜底（有失败闩锁保护）。
        if self._render:
            self._setup_viewer()
        return self._get_obs()

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # 臂：目标关节角 = ARM_HOME + a[:6] * delta_max * 逐关节缩放
        #
        # ★ 非对称缩放（见 ARM_SCALE_NEG/POS 的注释）：
        #   只有 j1 的负向保留完整量程（抬升），其余方向压到 0.12 倍。
        #   若不加缩放，随机探索第一步就把掌心砸向桌面，回合 4~10 步即终止。
        a_arm = a[: self.nu_arm] * self.arm_delta_max
        scale = np.where(a_arm < 0.0, self.ARM_SCALE_NEG, self.ARM_SCALE_POS)
        q_target_arm = self.ARM_HOME + a_arm * scale
        # 手：目标关节角 = hand_close * 闭合程度，闭合程度 ∈ [0,1]
        # 对目标做一阶平滑，限制闭合速率。
        # ★ 闭合必须快（hand_speed=0.2，约 5 步走完全行程）：球坐在 4cm 球座上，
        #   慢速闭合会把球逐渐挤下球座（实测 0.02 时球横滑 9cm 掉桌）；
        #   快速闭合与 place.PlaceController（96 物理步）一致，能稳定夹住。
        close_frac = (a[self.nu_arm :] + 1.0) / 2.0
        hand_desired = self.HAND_CLOSE * close_frac
        # 一阶平滑：hand_speed 表示「每步最多走完总行程的多少比例」。
        #
        # ★ 必须按 HAND_CLOSE 逐分量缩放，不能用绝对步长 0.01。
        #   实测（rl/_out_scripted.txt）：HAND_CLOSE 分量为 1.5~1.8 rad，
        #   若用绝对步长 0.01，从 0 涨到 1.8 需要 180 个 RL 步。
        step_max = np.maximum(self.hand_speed * np.abs(self.HAND_CLOSE), 1e-6)
        self._hand_target += np.clip(
            hand_desired - self._hand_target, -step_max, step_max
        )
        q_target_hand = self._hand_target

        # PD + 重力补偿（关节空间）
        #
        # ★ 必须在每个物理子步重算 ctrl，不能算一次冻住跑 20 步。
        #   冻结 ctrl 的实测后果（rl/_out_scripted.txt）：闭合阶段球心从
        #   0.0434 被压到 0.0255（穿透桌面 2.4 cm，说明挤压力极大），
        #   随后被约束求解弹飞，最终球距掌心 3.93 m、掌心被反作用力压低 2 cm。
        #   而 _strict_grasp.py（每物理步重算）同样的参数能稳定抓住球。
        q_tgt = np.concatenate([q_target_arm, q_target_hand])
        for _ in range(self._substeps()):
            self.data.ctrl[: self.nu] = (
                self.kp * (q_tgt - self.data.qpos[: self.nu])
                - self.kd * self.data.qvel[: self.nu]
                + self.data.qfrc_bias[: self.nu]
            )
            mujoco.mj_step(self.model, self.data)

        self.t += 1

        palm = self.data.xpos[self.palm_id]
        ball = self.data.xpos[self.ball_id]
        rel = ball - palm
        palm_ball_dist = float(np.linalg.norm(rel))
        ball_z = float(ball[2])

        close_frac = float(np.clip((np.mean(a[self.nu_arm :]) + 1.0) / 2.0, 0.0, 1.0))
        lift = ball_z - self.settle_z
        n_contact = self._finger_contacts()
        tip_dist = self._tip_distance()
        reward = self._reward(rel, close_frac, lift, n_contact, tip_dist, palm_ball_dist)
        # 成功保持奖励：只在【当前仍保持在成功高度】时发放（× reward_scale）。
        #
        # ★ 为什么必须有这一项：
        #   仅靠 r_lift 的上限 2.0 无法区分「抬满」与「抬一半」的长期收益。
        #   加上 r_hold 后（每步，已乘 reward_scale=0.2）：
        #     抬满并保持：r_lift 0.40 + r_hold 0.20 = 0.60 额外 / 步
        #     抬一半悬停：r_lift 0.26 + r_hold 0    = 0.26 额外 / 步
        #   差值 0.34/步 × 300 步 ≈ 100 分，PPO 会稳定收敛到「抬满并保持」。
        #
        # ★ 必须用「当前 lift」而不是「曾经成功」作为判据，
        #   否则策略会学成「抬起来一次、拿满成功奖励，然后松手把球丢下」
        #   —— 那又是一个新的奖励黑客。
        r_hold = 1.0 if lift > self.lift_z else 0.0

        # 抬升高度分级奖励：超过 lift_z 之后仍随高度线性增长，在 2×lift_z 处封顶。
        #
        # ★ 为什么还需要这一项（r_hold 不够）：
        #   _reward() 里的 r_lift 用 lift_ratio = clip(lift/lift_z, 0, 1)，
        #   一旦 lift ≥ lift_z 就被截断为 1.0；r_hold 又是二值量。
        #   于是「阈值以上」整片区域奖励梯度为 0，PPO 没有任何动机继续往上抬。
        #   实测（rl/_out_eval3.txt）确认：确定性策略的 max_lift 精确停在
        #   0.0634（阈值 0.04），10 个 seed 之间差异只有 ±0.0004 —— 这是
        #   「刚好越过阈值就收手」的典型特征，不是「抬不动」（BC 能抬到 0.2195）。
        #   加上分级项后，抬到 0.08 比抬到 0.063 每步多 0.5×reward_scale，
        #   策略就有持续向上的动力，演示观感也明显更好。
        #
        # ★ 封顶取 3×lift_z（=0.12 m）而不是 2×：实测 BC 能稳定抬到 0.2195、
        #   脚本专家能到 0.1412，若封顶 0.08 则 0.0866 与 0.1412 得分完全相同，
        #   策略没有动机往 0.14 走。取 0.12 既能区分这两档，又留足安全余量
        #   （j1 只需偏转 0.25 rad，远未触及 ±6.28 的关节限位）。
        #
        # ★ 必须用 n_contact >= 2 门控：否则把球拍飞到空中（球心高但没夹住）
        #   也能拿满高度奖励，那是新的奖励黑客。
        if n_contact >= 2:
            r_height = 0.5 * float(np.clip(lift / max(self.lift_z, 1e-6), 0.0, 3.0))
        else:
            r_height = 0.0
        reward += (r_hold + r_height) * self.reward_scale

        # 成功 = 球心被抬离初始高度超过阈值。
        #
        # ★ 成功后【不终止回合】，只做闩锁标记（latch）。这是本环境最关键的设计。
        #
        #   曾经的写法是 done = lift > lift_z，即「一举起就结束回合」。
        #   实测（rl/_out_detdiag.txt）这会导致严重的奖励黑客：
        #     - 抬满 → 第 82 步就 done，总回报 ≈ 0.80 × 82  = 70
        #     - 只抬到 0.0257 悬停 → 跑满 300 步，总回报 ≈ 0.654 × 300 = 196
        #   于是 PPO 理性地学会了「故意差一点点不抬满」，确定性策略的 lift
        #   永远卡死在 0.0257，而 eval_succ 恒为 0；同时随机噪声偶尔把 lift
        #   顶过阈值，训练 rollout 的 succ 反而显示 1.00 —— 这就是那个悖论。
        #
        #   修复：成功只闩锁、不终止，配合下面的 r_hold 持续奖励，
        #   使「抬满并保持」每步收益严格高于「抬一半悬停」。
        if lift > self.lift_z:
            self._success = True
        # 成功奖励只发一次（避免每步都发导致回报爆炸，critic 无法收敛）
        if self._success and not self._succ_given:
            reward += 20.0 * self.reward_scale
            self._succ_given = True
        done = False
        # 球掉下桌面 / 飞太远 → 提前终止（避免污染训练）
        #
        # ★ 判据不能太紧。实测（rl/_out_diag2.txt）：初始策略 30/30 回合
        #   都在 4~10 步内触发 ball_sunk，回合长度 mean=6.4 —— 因为掌心
        #   离球只有 ~6 cm，任何探索都会推动球。判据过紧会让「还没开始学
        #   就被判失败」，PPO 拿不到任何正向信号。
        #   现在：球心低于桌面 3.5 cm（真正掉下桌/压穿）或水平飞出 0.40 m
        #   才算失败；球在桌面上被轻推属于正常探索。
        ball_failed = (
            ball_z < self.table_top - 0.035
            or np.abs(ball[0] - u.BALL_POS[0]) > 0.40
            or np.abs(ball[1] - u.BALL_POS[1]) > 0.40
        )
        truncated = self.t >= self.horizon

        info = {
            "palm": palm.copy(),
            "ball": ball.copy(),
            "settle_z": self.settle_z,
            "lift": lift,
            "palm_ball_dist": palm_ball_dist,
            "tip_dist": tip_dist,
            "n_contact": n_contact,
            # success 现在反映「本回合是否曾经达成过」，而不是「此刻是否终止」。
            # 因为 done 恒为 False（成功后不终止回合），若仍用 done 会导致
            # 所有评估都读到 False。用闩锁标记才能正确统计成功率。
            "success": self._success,
        }
        return self._get_obs(), reward, done, truncated or ball_failed, info

    def _substeps(self) -> int:
        """每个 RL 动作推进的物理步数（模拟 ~0.02s 的控制周期）。"""
        return max(1, int(round(0.02 / self.model.opt.timestep)))

    # ------------------------------------------------------------------ #
    # 可视化（可选）
    # ------------------------------------------------------------------ #
    # 相机参数（对齐 C++ 查看器 src/viewer.cpp 的观感：mjCAMERA_FREE + 固定斜角）。
    #
    # 这组值由离屏渲染实测挑出：需要同时看到「球池 + 3x3 宫格 + 整条手臂」，
    # 同时让抓取时的 LEAP Hand 足够大、能看清手指与球的接触。
    # 1.15 m / elevation -28° 是清晰度和覆盖范围的折中（旧值 1.35 m 手太小）。
    VIEW_LOOKAT = (0.42, 0.26, 0.05)    # 工作区中心（球池与宫格之间）
    VIEW_DISTANCE = 1.15
    VIEW_AZIMUTH = 90.0
    VIEW_ELEVATION = -28.0

    # 明确保留的 vis flag：mjVIS_STATIC 必须为 1，否则桌面/托盘/宫格
    # 这些 static body 会整体消失（离屏实测：关掉后 23 万像素变化，
    # 画面只剩机械臂悬在天空盒上）。其余「显脏」的叠加层
    # （关节轴/接触点/质心/惯量框/执行器…）在 MjvOption 里默认就是 0，
    # 无需干预。
    VIEW_KEEP_ON = ("mjVIS_STATIC", "mjVIS_TEXTURE")

    def _setup_viewer(self):
        """打开被动查看器，并把相机调成和 C++ 查看器一致的「干净」观感。

        ★ 这里有一个必须小心的地方（曾导致「每帧弹一个新窗口」+ 卡死）：
          `mujoco.viewer.Handle` 只暴露 `cam` / `opt` / `perturb` /
          `user_scn` / `m` / `d` / `viewport`，**没有 `scn`**。
          旧代码写 `v.scn.flags[...]` 会抛 AttributeError，而异常被
          外层 `except Exception: self._viewer = None` 吞掉 ——
          窗口其实已经开出来了，但句柄被丢弃，于是下一帧 `render()`
          又新建一个窗口，几百帧后 GLFW 上下文耗尽，
          `launch_passive` 永久阻塞在 `handle_return.get()`。

        ★ 现在的写法：句柄一拿到就立刻赋值给 `self._viewer`（先占位），
          之后的外观配置全部单独 try 包住，任何一项失败都不再丢弃句柄。
          另外用 `self._viewer_failed` 做一次性失败闩锁，确保
          「开窗失败」不会退化成「每帧重试开窗」。
        """
        if self._viewer is not None or self._viewer_failed:
            return
        try:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        except Exception as exc:          # GLFW 初始化失败 / 无显示环境
            self._viewer = None
            self._viewer_failed = True
            print(f"[viewer] 打开查看器失败，降级为无窗口运行：{exc}")
            return

        # --- 以下只是「外观」，任何一项失败都不影响已经开出来的窗口 ---
        v = self._viewer
        try:
            cam = v.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = self.VIEW_LOOKAT
            cam.distance = self.VIEW_DISTANCE
            cam.azimuth = self.VIEW_AZIMUTH
            cam.elevation = self.VIEW_ELEVATION
        except Exception:
            pass

        try:
            for nm in self.VIEW_KEEP_ON:
                fid = getattr(mujoco.mjtVisFlag, nm, None)
                if fid is not None:
                    v.opt.flags[fid] = 1
        except Exception:
            pass

        try:
            v.sync()
        except Exception:
            pass

    def sync_viewer(self):
        """每步调用：把仿真状态推给查看器（无查看器时静默跳过）。"""
        if self._viewer is None:
            return
        try:
            self._viewer.sync()
        except Exception:
            self._viewer = None
            self._viewer_failed = True

    def render(self):
        """刷新画面。返回 False 表示画面已不可用（窗口被用户关掉）。"""
        if self._viewer is None and not self._viewer_failed:
            self._setup_viewer()
        if self._viewer is None:
            return False
        # 用户点了窗口关闭按钮 → 句柄还在但底层 simulate 已退出。
        # 这时主动丢弃句柄并闩锁失败，避免反复 sync 空转。
        try:
            if not self._viewer.is_running():
                self._viewer = None
                self._viewer_failed = True
                return False
            self._viewer.sync()
            return True
        except Exception:
            self._viewer = None
            self._viewer_failed = True
            return False

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        self._viewer_failed = True


if __name__ == "__main__":
    # 冒烟测试：随机动作跑若干步，打印状态/奖励
    env = GraspEnv(render=False)
    obs = env.reset()
    print("obs shape:", obs.shape)
    for i in range(100):
        a = np.random.uniform(-1, 1, env.action_dim)
        obs, r, done, trunc, info = env.step(a)
        if i % 20 == 0:
            print(f"step {i:3d}  palm={info['palm'].round(3)}  ball={info['ball'].round(3)}  "
                  f"lift={info['lift']:+.3f}  dist={info['palm_ball_dist']:.3f}  r={r:.3f}")
    print("smoke test OK")

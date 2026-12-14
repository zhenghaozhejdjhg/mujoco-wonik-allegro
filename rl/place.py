"""
抓取后的「装箱」放置控制器：把球从球池搬到 3x3 宫格的指定格子里。

为什么需要这个模块
------------------
运动学 IK 能解出精确的关节角（残差 ≈ 0），但 PD 刚度 `kp=80` 在远伸/低姿态
下存在 **4~8 cm 的位姿相关稳态下垂**（`rl/_out_pderr.txt` 实测关节误差最大
0.072 rad，放大成掌心 5 cm 误差）。所以纯 IK 开环执行必然把球放歪。

本模块用 **物理闭环**：IK 出关节角 → 跑物理 → 量球心的真实误差 → 把误差
加回 IK 目标 → 迭代。配合两个抑制震荡的技巧（从上一轮的实际 q 出发插值、
关节解做低通），9 个格子实测 **9/9 落点误差 < 1.5 cm**（`rl/_out_placefb.txt`）。

用法
----
    from place import PlaceController
    ctl = PlaceController(model, data)
    q = ctl.grasp_and_lift()            # 闭合 + 抬升，返回抬升后的关节角
    ctl.move_ball_to_cell(4, q)         # 把球送到格 4 上方
    ctl.release()                       # 张手释放 + 撤离
    ctl.ball_cell()                     # -> 4（或 None）

坐标 / 常量全部来自 `ur5e_leap`，改几何只需改那一处。
"""
from __future__ import annotations

import numpy as np
import mujoco

import ur5e_leap as u


# 与训练环境完全一致的姿态（见 grasp_env.GraspEnv）。
# 掌背贴法兰、掌板中心位于末端关节轴线上；掌面水平、手指朝 +x。
# 球垫在 4cm 高的球座上；掌心按「闭合后」球在手内的位置来放，
# 闭合阶段球只滑移 ~1cm（不会被挤下球座），手部最低点 +0.031 m。
ARM_HOME = np.array(
    [-0.102078, -1.323460, 2.204811, -2.452148, -1.570796, 3.039514],
    dtype=np.float64,
)
HAND_OPEN = np.zeros(16, dtype=np.float64)
HAND_CLOSE = np.array(
    [1.8, 0, 1.5, 1.5, 1.8, 0, 1.5, 1.5, 1.8, 0, 1.5, 1.5, 1.5, 0.5, 1.2, 0.8],
    dtype=np.float64,
)

# 放置时球心比「格底 + 半径」再高一点。
# 掌背安装后手部结构紧凑，0.07 时张开手掌也不会碰到宫格壁（手部网格最低
# +0.048 m，宫格壁顶 +0.030 m），落点误差反而更小（0.4~1.4 cm）。
RELEASE_EXTRA_Z = 0.070

# 搬运安全高度（球心）。先抬到该高度再水平移动，最后垂直下降，
# 避免旧版“直线冲向目标”把球和手指压进桌面（实测手最低到 -0.058 m）。
SAFE_Z = 0.17

# ramp 的关节速度上限（rad/s）。闭环 IK 每次迭代的关节增量不再瞬间完成，
# 而是按这个速度均匀走完，显著减少机械臂在搬运过程中的甩动。
MAX_JOINT_SPEED = 0.7

# 闭环迭代参数（增益过大在远伸姿态会震荡，见模块注释）
FB_ITERS = 16
FB_GAIN = 0.45
FB_TOL = 1.5e-3


class PlaceController:
    """基于物理闭环的搬运/放置控制器（纯 numpy + MuJoCo，不依赖 Gym）。"""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 kp: float = 80.0, kd: float = 8.0):
        self.m = model
        self.d = data
        self.kp = kp
        self.kd = kd
        # 每推进一步物理后调用，用于演示时逐帧渲染 / 限速
        self.on_step = None

        self.nu_arm = 6
        self.nu_hand = 16
        self.nu = self.nu_arm + self.nu_hand

        self.palm_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "leap_palm")
        self.ball_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "ball")

        # 宫格底板顶面 z，以及球放进去后的球心 z
        self.grid_floor_top = float(u.TABLE_TOP + u.GRID_FLOOR)
        self.ball_rest_z = self.grid_floor_top + float(u.BALL_RADIUS)

    # ------------------------------------------------------------------ #
    # 底层：PD 推进
    # ------------------------------------------------------------------ #
    def pd_run(self, q_arm, q_hand, steps: int) -> None:
        """PD + 重力补偿跑 `steps` 个物理步。

        ★ ctrl 必须每个物理步重算。冻结 ctrl 连跑多步会把球弹飞
        （见 grasp_env.step 的注释）。
        """
        qt = np.concatenate([q_arm, q_hand])
        for _ in range(int(steps)):
            self.d.ctrl[: self.nu] = (
                self.kp * (qt - self.d.qpos[: self.nu])
                - self.kd * self.d.qvel[: self.nu]
                + self.d.qfrc_bias[: self.nu]
            )
            mujoco.mj_step(self.m, self.d)
            if self.on_step is not None:
                self.on_step()

    def ramp(self, qa, qb, steps: int, q_hand) -> None:
        """把臂关节从 qa 线性插值到 qb（手保持 q_hand）。

        按 MAX_JOINT_SPEED 自动拉长插值步数：闭环 IK 偶尔会给出较大的
        关节跳变，固定 90~130 步会让机械臂突然甩动。
        """
        dq = float(np.max(np.abs(np.asarray(qb, dtype=np.float64)
                                 - np.asarray(qa, dtype=np.float64))))
        min_steps = int(np.ceil(
            dq / (MAX_JOINT_SPEED * self.m.opt.timestep)))
        steps = max(int(steps), min_steps)
        for k in range(int(steps)):
            self.pd_run(qa + (qb - qa) * ((k + 1) / steps), q_hand, 1)

    def hand_ramp(self, q_arm, h_from, h_to, steps: int) -> None:
        """手指从 h_from 线性插值到 h_to（臂保持 q_arm）。"""
        for k in range(int(steps)):
            self.pd_run(
                q_arm, h_from + (h_to - h_from) * ((k + 1) / steps), 1)

    # ------------------------------------------------------------------ #
    # 运动学：FK / IK
    # ------------------------------------------------------------------ #
    def fk_palm(self, q_arm, q_hand=HAND_CLOSE) -> np.ndarray:
        """给定关节角，返回掌心世界坐标（只做 kinematics，不动物理状态）。"""
        return self.fk_palm_pose(q_arm, q_hand)[0]

    def fk_palm_pose(self, q_arm, q_hand=HAND_CLOSE):
        """给定关节角，返回掌心世界位置 (3,) 与旋转矩阵 (3,3)。"""
        qs = self.d.qpos.copy()
        self.d.qpos[: self.nu] = np.concatenate([q_arm, q_hand])
        mujoco.mj_kinematics(self.m, self.d)
        p = self.d.xpos[self.palm_id].copy()
        R = self.d.xmat[self.palm_id].reshape(3, 3).copy()
        self.d.qpos[:] = qs
        mujoco.mj_kinematics(self.m, self.d)
        return p, R

    def ik_palm(self, q0, tgt, iters: int = 200, eps: float = 0.02,
                lam: float = 5e-3) -> np.ndarray:
        """6 关节阻尼最小二乘 IK，把掌心送到 tgt。

        ★ 只能用掌心做代理目标，**不能用球**：球的 `xpos` 由 freejoint 的
        qpos 决定，只改臂关节再 `mj_kinematics` 时球不跟臂动，
        Jacobian 会全零（`rl/_out_place.txt` v1 的 bug）。

        法兰安装后新的 ARM_HOME 够不到远排格子，因此 6 个关节全放开；
        冗余自由度用零空间项把关节拉回 q0，避免手腕乱飘。
        """
        q = q0.copy()
        lo = self.m.jnt_range[:6, 0].copy()
        hi = self.m.jnt_range[:6, 1].copy()
        I6 = np.eye(6)
        for _ in range(iters):
            err = np.asarray(tgt, dtype=np.float64) - self.fk_palm(q)
            if np.linalg.norm(err) < 3e-4:
                break
            J = np.zeros((3, 6))
            for k in range(6):
                qp = q.copy()
                qp[k] += eps
                qm = q.copy()
                qm[k] -= eps
                J[:, k] = (self.fk_palm(qp) - self.fk_palm(qm)) / (2 * eps)
            Jpinv = J.T @ np.linalg.inv(J @ J.T + lam * np.eye(3))
            dq = Jpinv @ err
            # 冗余自由度：零空间里把关节拉回初始位形
            dq += (I6 - Jpinv @ J) @ (0.1 * (q0 - q))
            q = np.clip(q + np.clip(dq, -0.06, 0.06), lo, hi)
        return q

    # ------------------------------------------------------------------ #
    # 抓取
    # ------------------------------------------------------------------ #
    def reset_scene(self) -> None:
        """把球放回球池、臂回 ARM_HOME，并让球落稳。"""
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[: self.nu_arm] = ARM_HOME
        self.d.qpos[self.nu_arm: self.nu] = 0.0
        self.d.qpos[self.m.nq - 7: self.m.nq - 4] = u.BALL_POS
        self.d.qpos[self.m.nq - 4: self.m.nq] = [1, 0, 0, 0]
        self.d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.pd_run(ARM_HOME, HAND_OPEN, 600)

    def close_hand(self, steps: int = 120) -> None:
        """慢速闭合手指夹住球（太快会把球弹飞）。"""
        for k in range(steps):
            self.pd_run(ARM_HOME, HAND_CLOSE * min(1.0, (k + 1) / (steps * 0.8)), 1)
        self.pd_run(ARM_HOME, HAND_CLOSE, 60)

    def lift(self, lift_rad: float = 0.42) -> np.ndarray:
        """把肩关节 j1 负向转 lift_rad，抬起掌心。返回抬升后的关节角。"""
        q = ARM_HOME.copy()
        q[1] -= lift_rad
        self.ramp(ARM_HOME, q, 150, HAND_CLOSE)
        self.pd_run(q, HAND_CLOSE, 60)
        return q

    def grasp_and_lift(self, lift_rad: float = 0.42) -> np.ndarray:
        """闭合 + 抬升一条龙，返回抬升后的臂关节角。"""
        self.close_hand()
        return self.lift(lift_rad)

    # ------------------------------------------------------------------ #
    # 搬运（物理闭环）
    # ------------------------------------------------------------------ #
    def move_ball_to(self, q_from, ball_tgt, iters: int = FB_ITERS,
                     gain: float = FB_GAIN, log: list | None = None) -> np.ndarray:
        """把球心送到 ball_tgt（世界坐标），返回实际到达最好位置时的关节角。

        每轮：IK 解掌心目标 → 跑物理 → 量球心误差 → 把误差加回掌心目标。

        ★ 两个防震荡的关键点（`rl/_out_placefb.txt` 反复实测得出）：
          1. 每轮从**上一轮实际的 q** 出发插值，不能每轮都从抬升姿态重来
             （否则每轮都要重走一大段，误差来回摆、永不收敛）。
          2. IK 解和上一轮的 q 做 0.6/0.4 低通混合。远伸姿态下 IK 对 j0
             极敏感，纯解会在 ±10 cm 间震荡。
        """
        q_prev = np.asarray(q_from, dtype=np.float64).copy()
        # 球心相对掌心的偏移记在**掌心局部坐标系**：手腕转动时偏移自动跟着转。
        # 若用世界坐标固定偏移，DLS 转腕会让球不再位于掌心正下方，
        # 闭环每轮把目标往外推，球越送越偏（实测远排误差 +0.14~0.27 m）。
        _, R0 = self.fk_palm_pose(q_prev)
        off_local = R0.T @ (self.d.xpos[self.ball_id]
                            - self.d.xpos[self.palm_id])
        best = (1e9, q_prev.copy())
        corr = np.zeros(3)  # 世界坐标下的累计误差修正（处理球在指间滑移/下垂）

        for it in range(iters):
            _, R_cur = self.fk_palm_pose(q_prev)
            palm_tgt = np.asarray(ball_tgt, dtype=np.float64) - R_cur @ off_local + corr
            q_ik = self.ik_palm(q_prev, palm_tgt)
            q = 0.6 * q_ik + 0.4 * q_prev
            n = 130 if it == 0 else 90
            self.ramp(q_prev, q, n, HAND_CLOSE)
            self.pd_run(q, HAND_CLOSE, n)
            q_prev = q

            bp = self.d.xpos[self.ball_id].copy()
            err = np.asarray(ball_tgt, dtype=np.float64) - bp
            e = float(np.linalg.norm(err))
            if e < best[0]:
                best = (e, q.copy())
            if log is not None:
                log.append(
                    '      it%-2d q=(%.3f,%.3f,%.3f) ball=(%.4f,%.4f,%.4f) |e|=%.4f'
                    % (it, q[0], q[1], q[2], *bp, e))
            if e < FB_TOL:
                break
            corr = corr + gain * err
        return best[1]

    def move_ball_to_cell(self, idx: int, q_from, log: list | None = None,
                          extra_z: float = RELEASE_EXTRA_Z) -> np.ndarray:
        """把球搬到第 idx 个格子（0..8，行优先）的释放高度上。

        分三段走，避免旧版直线冲刺把手指扫进桌面/宫格：
          1. 原地抬到 SAFE_Z；
          2. 保持 SAFE_Z 水平移到目标格正上方；
          3. 小增益垂直下降到释放高度。
        """
        c = u.cell_center(idx)
        tgt = np.array([c[0], c[1], self.ball_rest_z + extra_z])

        def emit(s):
            if log is not None:
                log.append(s)

        q = np.asarray(q_from, dtype=np.float64).copy()
        b = self.d.xpos[self.ball_id].copy()
        if b[2] < SAFE_Z - 0.02:
            emit(f"      [抬升] 原地抬到安全高度 z={SAFE_Z:.3f}")
            q = self.move_ball_to(q, np.array([b[0], b[1], SAFE_Z]),
                                  iters=5, gain=0.28, log=log)

        emit(f"      [搬运] 安全高度平移到格 {idx} 上方")
        q = self.move_ball_to(q, np.array([tgt[0], tgt[1], SAFE_Z]),
                              iters=7, gain=0.28, log=log)

        emit(f"      [下降] 垂直降到释放高度 z={tgt[2]:.3f}")
        return self.move_ball_to(q, tgt, iters=10, gain=0.16, log=log)

    # ------------------------------------------------------------------ #
    # 释放
    # ------------------------------------------------------------------ #
    def release(self, q_goal, open_steps: int = 100, rise_rad: float = 0.32,
                away_rad: float = 0.30, away_steps: int = 120,
                settle_steps: int = 250) -> None:
        """张手与抬肩同步、缓慢松开 → 继续抬臂撤离 → 等球落稳。

        ★ 张手与抬臂**同步**：
          - 只慢张不抬臂（旧版 300 步）会让球在指间被搓出自旋、滚出格子；
          - 瞬张（1 步）+ 10 步抬肩虽然稳（9/9），但视觉上「丢球」太快。
          现在用 100 个物理步（0.2s）线性张手、同比例抬肩 0.32 rad，
          视觉柔和，实测 9 格全部进格、落点误差 0.4~1.4 cm。
        """
        q0 = np.asarray(q_goal, dtype=np.float64)
        n = max(int(open_steps), 1)
        for k in range(n):
            f = (k + 1) / n
            qk = q0.copy()
            qk[1] -= rise_rad * f
            h = HAND_CLOSE * (1.0 - f) + HAND_OPEN * f
            self.pd_run(qk, h, 1)
        q_open = np.asarray(q_goal, dtype=np.float64).copy()
        q_open[1] -= rise_rad
        q_away = q_open.copy()
        q_away[1] -= away_rad
        self.ramp(q_open, q_away, away_steps, HAND_OPEN)
        self.pd_run(q_away, HAND_OPEN, settle_steps)

    def place_to_cell(self, idx: int, q_from=None, log: list | None = None,
                      extra_z: float = RELEASE_EXTRA_Z) -> dict:
        """一站式：搬运 → 释放 → 撤离 → 判定。返回结果字典。

        `q_from` 省略时用当前臂关节角（即抓取抬升后的姿态）。
        """
        if q_from is None:
            q_from = self.d.qpos[: self.nu_arm].copy()
        q_goal = self.move_ball_to_cell(idx, q_from, log=log, extra_z=extra_z)
        self.release(q_goal)
        err = self.ball_error_to_cell(idx)
        got = self.ball_cell()
        return {
            "ok": got == idx,
            "cell": got,
            "target": idx,
            "pos": self.ball_pos(),
            "err_xy": err,
            "q_goal": q_goal,
        }

    # ------------------------------------------------------------------ #
    # 结果判定
    # ------------------------------------------------------------------ #
    def ball_pos(self) -> np.ndarray:
        return self.d.xpos[self.ball_id].copy()

    def ball_cell(self, tol: float | None = None) -> int | None:
        """球落在哪个格子里；不在任何格子内返回 None。"""
        if tol is None:
            tol = u.GRID_CELL / 2.0
        p = self.d.xpos[self.ball_id]
        for idx in range(u.GRID_N * u.GRID_N):
            c = u.cell_center(idx)
            if abs(p[0] - c[0]) < tol and abs(p[1] - c[1]) < tol:
                return idx
        return None

    def ball_error_to_cell(self, idx: int) -> np.ndarray:
        """球相对第 idx 格中心的 xy 偏差。"""
        c = u.cell_center(idx)
        p = self.d.xpos[self.ball_id]
        return np.array([p[0] - c[0], p[1] - c[1]], dtype=np.float64)

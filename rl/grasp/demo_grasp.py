"""
抓取 + 放置演示：UR5e + LEAP Hand 把球从球池搬进 3x3 宫格的指定格子。

演示的完整阶段：
    接近 → 闭合 → 抬升 → 搬运 → 放置 → 释放 → 撤离

放置用 `rl/place.PlaceController` 的物理闭环 IK（9 格实测 9/9 进格）。
目标格会用绿色边框高亮（`ur5e_leap.set_grid_highlight`）。

用法（必须从仓库根运行）：
    python rl/grasp/demo_grasp.py                     # 抓取 + 放进格 4
    python rl/grasp/demo_grasp.py --cell 8            # 放进格 8（右下）
    python rl/grasp/demo_grasp.py --no-place          # 只抓取，不放置
    python rl/grasp/demo_grasp.py --speed 0.5         # 半速慢放
    python rl/grasp/demo_grasp.py --no-viewer         # 无窗口，只打印数据
    python rl/grasp/demo_grasp.py --ckpt rl/grasp/checkpoints/ppo_grasp.npz
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ur5e_leap as u                                          # noqa: E402
from grasp_env import GraspEnv                                 # noqa: E402
from place import PlaceController                               # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out_demo.txt")


class _TeeLog:
    """同时写入日志文件与终端（PlaceController 只认 append 接口）。"""

    def __init__(self, sink: list):
        self._sink = sink

    def append(self, s: str) -> None:
        self._sink.append(s)
        print(s)


def scripted_action(env: GraspEnv, k: int, close_steps: int, lift_steps: int,
                    lift_rad: float, hold_steps: int) -> np.ndarray:
    """三阶段脚本策略：闭合 → 抬升 → 保持。返回 22 维动作。"""
    a = np.zeros(env.action_dim, dtype=np.float64)
    n_arm = env.nu_arm

    if k < close_steps:
        # 阶段 1：只闭合手指，臂保持不动。
        # 分母乘 0.8 让闭合在前 80% 的步数内完成，留出接触稳定时间。
        cf = min(1.0, (k + 1) / (close_steps * 0.8))
        a[n_arm:] = cf * 2.0 - 1.0
    elif k < close_steps + lift_steps:
        # 阶段 2：夹住后抬升（只动 shoulder_lift，负向）。
        frac = (k - close_steps + 1) / lift_steps
        a[n_arm:] = 1.0
        a[env.LIFT_JOINT] = (lift_rad / env.arm_delta_max) * frac
    else:
        # 阶段 3：保持。
        a[n_arm:] = 1.0
        a[env.LIFT_JOINT] = lift_rad / env.arm_delta_max
    return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--close-steps", type=int, default=8,
                   help="手指闭合步数。默认 8：球坐在 4cm 球座上，"
                        "慢速闭合会把球挤下球座（见 grasp_env.hand_speed）")
    p.add_argument("--lift-steps", type=int, default=100)
    p.add_argument("--lift-rad", type=float, default=-0.42)
    p.add_argument("--hold-steps", type=int, default=150)
    p.add_argument("--speed", type=float, default=1.0, help="播放倍速")
    p.add_argument("--no-viewer", action="store_true", help="不开窗口")
    p.add_argument("--ckpt", type=str, default=None, help="用 PPO 权重代替脚本策略")
    p.add_argument("--seed", type=int, default=0)
    # --- 放置阶段 ---
    p.add_argument("--cell", type=int, default=4,
                   help="目标格索引 0..8（行优先：0 1 2 / 3 4 5 / 6 7 8）")
    p.add_argument("--no-place", action="store_true", help="只抓取，不放置")
    args = p.parse_args()

    lines = []
    def log(s):
        lines.append(s)
        print(s)

    env = GraspEnv(horizon=args.close_steps + args.lift_steps + args.hold_steps,
                   render=not args.no_viewer, seed=args.seed)
    try:
        return _run(env, args, log, lines)
    finally:
        # ★ 必须无条件关闭查看器：Ctrl+C / 异常退出时若漏掉这一步，
        #   GLFW 窗口和渲染子线程会残留在进程里，下一次运行
        #   launch_passive 就可能拿不到图形上下文而永久阻塞。
        env.close()


def _run(env: GraspEnv, args, log, lines) -> None:
    """演示主体（拆出来是为了让 main 能用 try/finally 保证 env.close()）。"""

    # 目标格高亮：演示一开始就点亮，全程可见
    if not args.no_place:
        u.set_grid_highlight(env.model, args.cell)

    agent = None
    if args.ckpt:
        from ppo import PPOAgent
        agent = PPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim)
        agent.load(args.ckpt)
        log(f"已加载 PPO 权重: {args.ckpt}")

    log(f"模式: {'PPO 策略' if agent else '脚本策略'}   "
        f"close={args.close_steps} lift={args.lift_steps} hold={args.hold_steps}")
    if not args.no_place:
        c = u.cell_center(args.cell)
        log(f"放置目标: 格 {args.cell}  中心=({c[0]:.3f},{c[1]:.3f})  "
            f"容差 ±{u.GRID_CELL / 2:.3f} m")
    log(f"{'step':>5} {'阶段':>6} {'lift':>8} {'球z':>7} {'掌心距':>7} {'指尖距':>7} {'接触':>4} {'奖励':>7}")
    log("-" * 62)

    obs = env.reset()
    total_r = 0.0
    max_lift = -1e9
    reported_done = False
    step_dt = env._substeps() * env.model.opt.timestep / max(args.speed, 1e-6)
    t_next = time.perf_counter()
    viewer_alive = True

    def render_and_pace():
        """刷新画面 + 按真实时间节奏播放（倍速可调）。

        窗口被用户关掉时 `env.render()` 返回 False：此后不再限速，
        让演示直接全速跑完（否则会对着一个已关闭的窗口白等）。
        """
        nonlocal t_next, viewer_alive
        if args.no_viewer or not viewer_alive:
            return
        if not env.render():
            viewer_alive = False
            log(f"{'':>5} {'':>6} ---- 查看器已关闭，转为全速运行 ----")
            return
        t_next += step_dt
        slp = t_next - time.perf_counter()
        if slp > 0:
            time.sleep(slp)
        else:
            t_next = time.perf_counter()

    # 放置阶段的限速器：PlaceController 每推进一个**物理步**回调一次，
    # 所以步长必须用 model.opt.timestep，而不是 RL 步长
    # (_substeps()*timestep)。旧实现沿用 RL 步长，每物理步都按 20 倍
    # 时长等待，闭环 IK 的 3000+ 步看起来就像"卡死"数分钟。
    place_dt = env.model.opt.timestep / max(args.speed, 1e-6)
    place_stride = 5          # 每 5 个物理步刷新一帧，减少 viewer.sync 开销
    place_count = 0
    t_next_place = None

    def place_pace():
        nonlocal place_count, t_next_place, viewer_alive
        if args.no_viewer or not viewer_alive:
            return
        place_count += 1
        if place_count % place_stride:
            return
        if not env.render():
            viewer_alive = False
            log(f"{'':>5} {'':>6} ---- 查看器已关闭，转为全速运行 ----")
            return
        if t_next_place is None:
            t_next_place = time.perf_counter()
        t_next_place += place_dt * place_stride
        slp = t_next_place - time.perf_counter()
        if slp > 0:
            time.sleep(slp)
        else:
            t_next_place = time.perf_counter()

    # 放置演示：脚本策略抬到最高点后立刻进入放置，不再保留 hold 阶段的停顿。
    # （--no-place 时仍跑满 horizon，方便观察保持；PPO 策略没有固定阶段划分，
    #   抬升过程一直持续到 horizon 结束，保持原逻辑。）
    n_grasp_steps = env.horizon
    if not args.no_place and agent is None:
        n_grasp_steps = min(env.horizon, args.close_steps + args.lift_steps)

    for k in range(n_grasp_steps):
        if agent is not None:
            act = agent.act(obs, deterministic=True)
        else:
            act = scripted_action(env, k, args.close_steps, args.lift_steps,
                                  args.lift_rad, args.hold_steps)

        obs, r, done, trunc, info = env.step(act)
        total_r += r
        max_lift = max(max_lift, info["lift"])
        render_and_pace()

        if k % 20 == 0:
            # 阶段标签：
            #   脚本策略按固定步数划分（close_steps / lift_steps）；
            #   PPO 策略没有固定阶段，用物理状态推断更准确 ——
            #   否则会出现「标着『抬升』但 lift 还是 0」的误导显示。
            if agent is not None:
                if info["n_contact"] < 2:
                    phase = "接近"
                elif info["lift"] <= env.lift_z:
                    phase = "闭合"
                else:
                    phase = "抬升"
            elif k < args.close_steps:
                phase = "闭合"
            elif k < args.close_steps + args.lift_steps:
                phase = "抬升"
            else:
                phase = "保持"
            log(f"{k:5d} {phase:>6} {info['lift']:+8.4f} {info['ball'][2]:7.4f} "
                f"{info['palm_ball_dist']:7.4f} {info['tip_dist']:7.4f} "
                f"{info['n_contact']:4d} {r:+7.3f}")

        # 注意：env.step 在 lift > lift_z 后不再返回 done=True，
        # 而是把 info["success"] 闩锁为 True（成功后继续跑满 horizon，
        # 用于给「保持抬升」发持续奖励，见 grasp_env.step 的注释）。
        # 演示需要展示「抬升后稳定保持」，所以这里只报告一次首次成功，
        # 只有 truncated（到达 horizon 或球掉落）才退出循环。
        if info["success"] and not reported_done:
            reported_done = True
            log(f"{'':>5} {'':>6} ---- 已越过成功阈值 lift_z={env.lift_z} ----")
        if trunc:
            break

    ok = info["lift"] > env.lift_z and info["n_contact"] >= 1
    log("-" * 62)
    log(f"抓取：总回报={total_r:+.2f}  最大lift={max_lift:+.4f}  "
        f"最终lift={info['lift']:+.4f}  最终接触={info['n_contact']}  "
        f"球距掌心={info['palm_ball_dist']:.4f}")
    log(f"判定：{'✅ 成功抓取并抬升' if ok else '❌ 未能抓住球'}")

    # ------------------------------------------------------------------ #
    # 放置阶段：接管物理，用闭环 IK 把球送进目标格
    # ------------------------------------------------------------------ #
    placed_ok = False
    if not args.no_place:
        log("-" * 62)
        log(f"进入放置阶段 → 格 {args.cell}")
        ctl = PlaceController(env.model, env.data)
        # 让控制器每推进一个物理步就刷新一次画面并按倍速限速，
        # 这样演示里能看到手臂一路挪过去，而不是瞬间跳位。
        ctl.on_step = place_pace

        log(f"{'':>5} {'搬运':>6} 闭环 IK 迭代中…")
        q_goal = ctl.move_ball_to_cell(args.cell, env.data.qpos[: ctl.nu_arm],
                                       log=_TeeLog(lines))
        bp = env.data.xpos[ctl.ball_id]
        log(f"{'':>5} {'搬运':>6} 到位 球=({bp[0]:.4f},{bp[1]:.4f},{bp[2]:.4f})")

        log(f"{'':>5} {'释放':>6} 张手 + 抬臂撤离…")
        ctl.release(q_goal)

        fb = env.data.xpos[ctl.ball_id].copy()
        err_xy = ctl.ball_error_to_cell(args.cell)
        got = ctl.ball_cell()
        placed_ok = (got == args.cell)
        log(f"{'':>5} {'结果':>6} 球=({fb[0]:.4f},{fb[1]:.4f},{fb[2]:.4f})  "
            f"dx={err_xy[0]:+.4f} dy={err_xy[1]:+.4f}  落格={got}")
        log(f"判定：{'✅ 球已放入格 %d' % args.cell if placed_ok else '❌ 球未进目标格'}")

        # 最后停留一小段，方便观察终态（高亮格 + 球在格内）
        if not args.no_viewer:
            for _ in range(120):
                if not env.render():
                    break          # 窗口被关掉了，提前结束停留
                time.sleep(1.0 / 60.0)

    # 演示结束后不自动关闭窗口：保持最终画面，等用户手动关闭。
    if not args.no_viewer and viewer_alive:
        log("演示结束，窗口保持打开；关闭窗口后程序退出。")
        while env.render():
            time.sleep(1.0 / 60.0)

    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

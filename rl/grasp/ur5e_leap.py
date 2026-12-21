"""
第一步：把 LEAP Hand 挂载到 UR5e 末端，并加入小球与箱子，做可视化验证。

组合方式（MuJoCo 4.1 的 Spec API，纯 Python，无手工拼接 XML）：
  1. 加载 UR5e 为主模型（parent），加载 LEAP Hand 为子模型（child）。
  2. 删除 child 自带的静态元素（地面 / 灯光 / 相机），否则 attach 后它们会
     被当作动态体，编译报错 "plane only allowed in static bodies"。
  3. 在 wrist_3_link 末端法兰面（4 个安装孔所在平面）加安装 site，再用
     `parent.attach(child, prefix="leap_", site=...)` 把整只手的 palm 挂上；
     调 frame.pos/quat 把掌根贴合法兰、手指沿法兰轴向外。
  4. 在 parent 的 worldbody 里补一个桌面 + 小球 + 箱子。
  5. compile 成 MjModel，用 launch_passive 弹窗渲染验证。

坐标系约定（重要）：
  - LEAP Hand 原始姿态下：手指（if/mf/rf）沿 -y 伸展，拇指在 -x 侧，
    掌根（安装接口）在 palm 局部 +y 端（网格 y 范围 -0.117~+0.008）。
  - UR5e 法兰面在 wrist_3 局部 y=0.10（末端外端面），安装 site 的 +z 取
    法兰外法线（wrist_3 局部 +y）。
  - 安装姿态 Rx(-90)：掌根 +y 贴法兰，手指 -y 转到 site +z（沿法兰轴向外），
    整只手像机械臂的延伸；掌心法向垂直于臂轴，由腕关节姿态决定。

运行：
    python rl/grasp/ur5e_leap.py                 # 渲染验证（弹窗）
    python rl/grasp/ur5e_leap.py --dump path.xml # 把组合模型导出成 XML 文件
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import mujoco
import mujoco.viewer  # noqa: F401  让 mujoco.viewer 子模块可用

HERE = os.path.dirname(os.path.abspath(__file__))          # rl/grasp
ROOT = os.path.dirname(os.path.dirname(HERE))              # 项目根目录

UR5E_XML = os.path.join(ROOT, "model", "universal-robots-ur5e", "universal-robots-ur5e.xml")
LEAP_XML = os.path.join(ROOT, "model", "leap-hand", "leap-hand.xml")


# ------------------------------------------------------------------ #
# 位姿参数（可调）
# ------------------------------------------------------------------ #
# 安装位置：UR5e wrist_3_link 末端的法兰面（4 个安装孔所在平面）。
# 法兰圆柱在 wrist_3 局部 pos=(0,0.08,0)、半长 0.02，外端面在 y=0.10。
# 安装 site 的 +z 取法兰外法线（wrist_3 局部 +y）。
FLANGE_Y = 0.10
FLANGE_SITE_QUAT = np.array([0.70710678, -0.70710678, 0.0, 0.0])  # Rx(-90°): site z -> +y
# 掌背（palm 局部 +z，法兰安装面）贴法兰时，掌板中心对准末端关节轴线：
# palm 网格在自身坐标里整体偏向 -x/-y（原点在手腕根部而不是掌板中心），
# 这里把偏移补回来，使掌板 AABB 中心落在法兰轴线上（实测 (0.0000, 0.0000)）。
PALM_OFFSET = np.array([0.124, -0.0544, 0.0377], dtype=np.float64)

# 手掌相对法兰安装 site 的朝向（四元数 w x y z）。
# LEAP 四颗安装螺钉在**掌背**（palm 局部 +z 面），因此：
#   掌背 +z 朝法兰内侧（site -z），手指（palm 局部 -y）在法兰平面内向外伸
#   => Rx(180°)（palm +z -> site -z，palm -y -> site +y）
# 这样机械臂连杆垂直于掌板、从手掌正上方接入（与参考图一致），
# 手指方向绕法兰轴（=掌面法线）的 90° 由 wrist_3 姿态决定。
PALM_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

# 桌面（在 UR5e 前方偏下，方便手够到）
# y 放到臂工作平面 0.134，让球落在手掌正下方的工作平面内。
# x=0.476 使球心落在手指闭合后形成的 C 形弧线内部（指尖 rel_x≈+0.025~0.03）。
TABLE_POS = np.array([0.476, 0.134, 0.0], dtype=np.float64)
TABLE_SIZE = np.array([0.35, 0.35, 0.02], dtype=np.float64)

# 小球（半径 0.03，球心坐在球座顶面上，桌顶 z=0.02）
# 注意：半径必须 ≥0.028，否则手指闭合后指尖(贴桌面 z≈0.023)碰不到球，
# 无法夹住（已验证 0.02 太小抓不住）。
#
# ★ 球座：LEAP 四指闭合时要从球底包抄，指尖会低于球心 ~4 cm。
#   球直接坐在桌面（z=0.05）时指尖必然穿进桌面（实测 4.7 cm）。
#   把球垫高 3.5 cm（球心 0.085）后，闭合全程手部网格都在桌面之上。
BALL_STAND_H = 0.040
BALL_STAND_R = 0.018
BALL_POS = np.array([0.476, 0.134, 0.093], dtype=np.float64)
BALL_RADIUS = 0.030

# 碰撞位掩码：UR5e 的 <default><geom contype="0" conaffinity="0"> 会让 add_geom
# 加的几何全部继承 contype=0/conaffinity=0（球会掉穿桌面、手也抓不住球）。
# 这里给 table/ball/box 统一设一个宽掩码 0x1FFFF（bit0~bit16 全开）：
#   - 球能碰桌面/箱子（双向 bit0）
#   - 球能碰手：手 box contype 为 2 的幂（bit1~16），conaffinity 为奇数（含 bit0）
CONTYPE_ALL = 0x1FFFF
CONAFFINITY_ALL = 0x1FFFF

# ------------------------------------------------------------------ #
# 碰撞位掩码方案（v2：专用 bit 隔离，彻底解决抓取失败）
# ------------------------------------------------------------------ #
# 历史教训：
#   UR5e 的 URDF 用「每连杆一个 bit」编号（shoulder=bit1 ... wrist_3=bit6），
#   LEAP Hand 的 URDF 也从 bit1 开始（if_bs=bit1 ... th_ds=bit16）。
#   两套编号完全重叠 → wrist_2(bit5) 撞 leap_mf_bs(bit5)，
#   产生 61 N·m 的假约束力，关节 PD 稳态误差 0.18 rad 且不随 kp 减小。
#
# 更致命的第二层问题：
#   LEAP 自身的 conaffinity 设计有缺陷 —— leap_th_px(bit15) 的
#   conaffinity=16383(bit0~13) 包含 bit4，而 leap_if_ds 的 contype=bit4，
#   于是「拇指中节 ↔ 食指末节」必然互撞（实测 dist=-0.0056）。
#   结果 HAND_CLOSE 时手部 PD 误差 0.376 rad 关不动，指尖离球 9~14cm。
#
# 解决方案：抛弃原来的「每连杆一个 bit」方案，改用 3 个专用 bit：
#   ROBOT_BIT  (bit0) — 机械臂 + 手掌 + 手指（全部机器人几何）
#   BALL_BIT   (bit1) — 小球
#   TABLE_BIT  (bit2) — 桌面
#
#   机器人: contype=ROBOT, conaffinity=BALL
#   小球  : contype=BALL,  conaffinity=BALL|TABLE
#   桌面  : contype=TABLE, conaffinity=BALL|TABLE
#
#   逐对验证（碰撞条件 = c1&a2 || c2&a1）：
#     机器人↔机器人 : ROBOT&BALL=0, ROBOT&BALL=0        → 不碰 ✓（关掉自碰撞）
#     机器人↔小球   : ROBOT&(BALL|TABLE)=0, BALL&BALL≠0 → 碰   ✓
#     机器人↔桌面   : ROBOT&(BALL|TABLE)=0, TABLE&BALL=0→ 不碰 ✓
#     小球↔桌面     : BALL&(BALL|TABLE)≠0               → 碰   ✓
#
#   这样「手指-球」和「球-桌」都保留，其余全部关掉 —— 正是抓取任务需要的。
ROBOT_BIT = 0x1
BALL_BIT = 0x2
TABLE_BIT = 0x4

# 箱子（开口盒子，放在桌面一侧，用于后续装箱；这里先放一个可视化）
BOX_POS = np.array([0.35, 0.25, 0.03], dtype=np.float64)
BOX_HALF = np.array([0.08, 0.08, 0.03], dtype=np.float64)
BOX_WALL = 0.01  # 箱壁厚

# 箱子是「插孔任务」的遗留物，位置 [0.35,0.25,0.03] 正好罩住腕部，
# 抓取任务不需要它。
WITH_BOX = False

# 托盘与宫格开关（默认开）
WITH_TRAY = True
WITH_GRID = True

# ------------------------------------------------------------------ #
# 托盘 / 3x3 宫格（「抓起 -> 选择性放置」任务的目标区）
# ------------------------------------------------------------------ #
# 俯视布局（+x 向远、+y 向左）：
#
#      +----------------------------+   <- 3x3 宫格（棕色，目标区）
#      |  0 |  1 |  2 |             |
#      |----+----+----|             |
#      |  3 |  4 |  5 |             |
#      |----+----+----|             |
#      |  6 |  7 |  8 |             |
#      +----------------------------+
#         +--------------------+         <- 球池（灰色，待抓区）
#         |        o (球)       |
#         +--------------------+
#   机械臂底座在 -x 侧
#
# 位置由实测可达域决定（rl/_out_wide.txt）：
#   抓住球并抬升后，球的 xy 可达 x in [0.231, 0.633]、y in [-0.101, 0.444]。
#   球池沿用 ARM_HOME 的抓取位（球心 0.476, 0.134）不动，否则已训练的
#   checkpoint 会失效；宫格沿 +y 方向摆在可达域的「甜区」。
TABLE_TOP = float(TABLE_POS[2] + TABLE_SIZE[2])   # 桌面上表面 z = 0.02

# 球池（灰色托盘，球坐在里面；只有四壁、没有底板，球仍直接坐在桌面上，
# 因此 settle_z 与训练时完全一致，已训练的 checkpoint 不受影响）
TRAY_POS = np.array([0.476, 0.134], dtype=np.float64)
TRAY_INNER = 0.055      # 内腔半长（xy）；球半径 0.03，四周留 2.5cm
TRAY_WALL = 0.008       # 壁厚
TRAY_H = 0.010          # 壁高
TRAY_RGBA = np.array([0.52, 0.54, 0.57, 1.0])            # 灰

# 3x3 宫格（棕色托盘，9 个放置位）
GRID_POS = np.array([0.420, 0.336], dtype=np.float64)
GRID_N = 3
GRID_CELL = 0.085     # 单格内边长（球直径 0.06，四周各留 12.5mm 余量）
GRID_SEP = 0.004      # 格间隔条厚
GRID_FRAME = 0.006    # 外框厚
GRID_FLOOR = 0.001    # 底板厚（顶面比桌面高 1mm，避免 z-fighting）
GRID_H = 0.010        # 壁高
GRID_RGBA = np.array([0.56, 0.42, 0.29, 1.0])            # 棕
GRID_HI_RGBA = np.array([0.20, 0.85, 0.35, 1.0])         # 目标格高亮（绿）

# 宫格外沿半长
GRID_HALF = (GRID_N * GRID_CELL + (GRID_N - 1) * GRID_SEP) / 2.0 + GRID_FRAME


def cell_center(idx: int) -> np.ndarray:
    """第 idx 个格子（0..8，行优先）的世界 xy 中心。"""
    r, c = divmod(int(idx), GRID_N)
    pitch = GRID_CELL + GRID_SEP
    ox = (c - (GRID_N - 1) / 2.0) * pitch
    oy = (r - (GRID_N - 1) / 2.0) * pitch
    return np.array([GRID_POS[0] + ox, GRID_POS[1] + oy], dtype=np.float64)


def strip_static(spec: mujoco.MjSpec) -> None:
    """删除一个 spec 的 worldbody 里所有静态元素（地面/灯光/相机）。

    这些元素在被 attach 到另一个模型时会被当成动态体，导致编译报错。
    """
    wb = spec.worldbody
    for g in list(wb.geoms):
        spec.delete(g)
    for l in list(wb.lights):
        spec.delete(l)
    for c in list(wb.cameras):
        spec.delete(c)


def build_ur5e_leap() -> mujoco.MjSpec:
    """组合 UR5e + LEAP Hand，并添加桌面/球/箱子，返回可 compile 的 spec。"""
    parent = mujoco.MjSpec.from_file(UR5E_XML)
    child = mujoco.MjSpec.from_file(LEAP_XML)

    # 1) 去掉 child 的静态元素，只保留 palm 手指链 + actuator + sensor
    strip_static(child)

    # 2) 在腕部法兰面（wrist_3 末端，4 个安装孔所在面）添加安装 site
    mount_site = None
    for body in parent.bodies:
        if body.name == "wrist_3_link":
            mount_site = body.add_site(
                name="leap_mount_site",
                pos=np.array([0.0, FLANGE_Y, 0.0], dtype=np.float64),
                quat=FLANGE_SITE_QUAT,
            )
            break
    if mount_site is None:
        raise RuntimeError("wrist_3_link not found in UR5e model")

    # 3) 把 LEAP Hand 挂到法兰安装 site，手掌背板直接贴合法兰面
    frame = parent.attach(child, prefix="leap_", site=mount_site)
    frame.pos = PALM_OFFSET
    frame.quat = PALM_QUAT

    # 4) 添加桌面（只与球碰撞，见 ROBOT_BIT 注释）
    parent.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=TABLE_POS,
        size=TABLE_SIZE,
        rgba=np.array([0.6, 0.5, 0.4, 1.0], dtype=np.float64),
        contype=TABLE_BIT,
        conaffinity=TABLE_BIT | BALL_BIT,
    )

    # 4b) 球座：把球垫高 3.5cm（只与球碰撞），避免抓取时指尖穿桌面
    parent.worldbody.add_geom(
        name="ball_stand",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=np.array([BALL_POS[0], BALL_POS[1], TABLE_TOP + BALL_STAND_H / 2]),
        size=np.array([BALL_STAND_R, BALL_STAND_H / 2, 0.0]),
        rgba=np.array([0.50, 0.52, 0.55, 1.0], dtype=np.float64),
        contype=TABLE_BIT,
        conaffinity=TABLE_BIT | BALL_BIT,
    )

    # 5) 添加小球（freejoint 让它能被抓起）
    ball_body = parent.worldbody.add_body(name="ball", pos=BALL_POS)
    ball_body.add_freejoint()
    ball_body.add_geom(
        name="ball_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=np.zeros(3),
        size=np.array([BALL_RADIUS], dtype=np.float64),
        rgba=np.array([0.9, 0.2, 0.2, 1.0], dtype=np.float64),
        mass=0.05,
        # 摩擦（滑动, 扭转, 滚动）。默认 (1.0, 0.005, 0.0001) 抓球太滑：
        #   _out_slip.txt 证明 friction>=8.0 时闭合阶段就把球弹飞（接触 0、球 dz=-0.10）；
        #   2.0 是最佳平衡点：闭合接触 13、保持 dz球=+0.1465、保持接触 37（最高）。
        friction=np.array([2.0, 0.02, 0.001], dtype=np.float64),
        contype=BALL_BIT,
        conaffinity=BALL_BIT | TABLE_BIT,
    )

    # 6) 添加箱子（固定在地面的开口盒，四壁 + 底）
    if WITH_BOX:
        add_box(parent, BOX_POS, BOX_HALF, BOX_WALL)

    # 6b) 球池（灰色围栏）+ 3x3 宫格（棕色托盘）
    if WITH_TRAY:
        add_tray(parent)
    if WITH_GRID:
        add_grid(parent)
        add_grid_highlight(parent)

    # 7) 统一重写所有机器人 geom 的碰撞掩码（见 ROBOT_BIT 注释）
    apply_robot_collision_mask(parent)

    return parent


# 机器人侧需要重写掩码的 body 前缀/名称
_ROBOT_BODY_PREFIXES = ("base", "shoulder", "upper_arm", "forearm",
                        "wrist_", "leap_")


def apply_robot_collision_mask(spec: mujoco.MjSpec) -> None:
    """把所有机器人 geom 的碰撞掩码统一改成 ROBOT_BIT / BALL_BIT。

    效果（详见 ROBOT_BIT 注释的逐对验证表）：
      - 机器人内部完全不碰（关闭手指-手指、手指-腕、腕-臂等所有自碰撞）
      - 机器人只与小球碰
      - 机器人不与桌面碰（避免手指推桌面把臂顶高）

    这样 ARM_HOME 下 ncon 只有 1（球-桌）；闭合后只有 手指-球 + 球-桌。
    """
    n = 0
    for body in spec.bodies:
        if not body.name.startswith(_ROBOT_BODY_PREFIXES):
            continue
        for g in body.geoms:
            g.contype = ROBOT_BIT
            g.conaffinity = BALL_BIT
            n += 1
    print(f"  [collision] 已重写 {n} 个机器人 geom 的碰撞掩码 "
          f"(contype=ROBOT, conaffinity=BALL)")


def add_box(spec: mujoco.MjSpec, center: np.ndarray, half: np.ndarray, wall: float) -> None:
    """在 worldbody 里加一个固定在地面的开口箱子（5 个面，朝上开口）。"""
    cx, cy, cz = center
    hx, hy, hz = half
    rgba = np.array([0.3, 0.5, 0.7, 1.0], dtype=np.float64)

    # 底面
    spec.worldbody.add_geom(
        name="box_bottom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=np.array([cx, cy, cz - hz + wall / 2]),
        size=np.array([hx, hy, wall / 2]),
        rgba=rgba,
        contype=CONTYPE_ALL,
        conaffinity=CONAFFINITY_ALL,
    )
    # 四壁（+x, -x, +y, -y）
    for name, pos, size in [
        ("box_wall_px", np.array([cx + hx, cy, cz]), np.array([wall / 2, hy, hz])),
        ("box_wall_nx", np.array([cx - hx, cy, cz]), np.array([wall / 2, hy, hz])),
        ("box_wall_py", np.array([cx, cy + hy, cz]), np.array([hx, wall / 2, hz])),
        ("box_wall_ny", np.array([cx, cy - hy, cz]), np.array([hx, wall / 2, hz])),
    ]:
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=rgba,
            contype=CONTYPE_ALL,
            conaffinity=CONAFFINITY_ALL,
        )


def add_tray(spec: mujoco.MjSpec) -> None:
    """球池：一个只有四壁、没有底板的灰色方形围栏。

    不放底板是刻意的 —— 球仍然直接坐在桌面上，`settle_z` 与训练时完全一致，
    已训练的 checkpoint 不会因为多了一层底板而失配。
    """
    cx, cy = TRAY_POS
    zc = TABLE_TOP + TRAY_H / 2.0
    h = TRAY_INNER + TRAY_WALL / 2.0
    for name, pos, size in [
        ("tray_px", np.array([cx + h, cy, zc]), np.array([TRAY_WALL / 2, h, TRAY_H / 2])),
        ("tray_nx", np.array([cx - h, cy, zc]), np.array([TRAY_WALL / 2, h, TRAY_H / 2])),
        ("tray_py", np.array([cx, cy + h, zc]), np.array([h, TRAY_WALL / 2, TRAY_H / 2])),
        ("tray_ny", np.array([cx, cy - h, zc]), np.array([h, TRAY_WALL / 2, TRAY_H / 2])),
    ]:
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=TRAY_RGBA,
            contype=TABLE_BIT,
            conaffinity=TABLE_BIT | BALL_BIT,
        )


def add_grid(spec: mujoco.MjSpec) -> None:
    """3x3 宫格托盘：一块底板 + 井字形隔条 + 外框。

    底板顶面比桌面高 GRID_FLOOR，避免与桌面共面产生 z-fighting。
    碰撞掩码与桌面同组（TABLE_BIT），球放进去后能停在底板上。
    """
    cx, cy = GRID_POS
    pitch = GRID_CELL + GRID_SEP
    zf = TABLE_TOP + GRID_FLOOR / 2.0          # 底板中心 z
    zw = TABLE_TOP + GRID_H / 2.0              # 壁中心 z

    def add(name, pos, size):
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=np.asarray(pos, dtype=np.float64),
            size=np.asarray(size, dtype=np.float64),
            rgba=GRID_RGBA,
            contype=TABLE_BIT,
            conaffinity=TABLE_BIT | BALL_BIT,
        )

    # 底板
    add("grid_floor", [cx, cy, zf], [GRID_HALF, GRID_HALF, GRID_FLOOR / 2])

    # 外框四壁
    eh = GRID_HALF
    add("grid_px", [cx + eh, cy, zw], [GRID_FRAME / 2, eh + GRID_FRAME / 2, GRID_H / 2])
    add("grid_nx", [cx - eh, cy, zw], [GRID_FRAME / 2, eh + GRID_FRAME / 2, GRID_H / 2])
    add("grid_py", [cx, cy + eh, zw], [eh, GRID_FRAME / 2, GRID_H / 2])
    add("grid_ny", [cx, cy - eh, zw], [eh, GRID_FRAME / 2, GRID_H / 2])

    # 井字隔条：2 条竖 + 2 条横
    half_inner = GRID_N * GRID_CELL / 2.0 + (GRID_N - 1) * GRID_SEP / 2.0
    for i in range(1, GRID_N):
        off = (i - GRID_N / 2.0) * pitch
        add(f"grid_v{i}", [cx + off, cy, zw], [GRID_SEP / 2, half_inner, GRID_H / 2])
        add(f"grid_h{i}", [cx, cy + off, zw], [half_inner, GRID_SEP / 2, GRID_H / 2])


def add_grid_highlight(spec: mujoco.MjSpec) -> None:
    """在 9 个格子上各加一圈高亮边框（4 根细条）。

    默认 alpha=0 完全透明，运行时通过 `model.geom_rgba` 把目标格改亮即可。
    geom 命名为 `grid_hi_<idx>_<side>`，方便按格子索引查 id。
    """
    half = GRID_CELL / 2.0
    t = 0.0025                      # 高亮条粗细
    zw = TABLE_TOP + GRID_H / 2.0
    for idx in range(GRID_N * GRID_N):
        cx, cy = cell_center(idx)
        for side, pos, size in [
            ("px", [cx + half, cy, zw], [t / 2, half + t / 2, GRID_H / 2]),
            ("nx", [cx - half, cy, zw], [t / 2, half + t / 2, GRID_H / 2]),
            ("py", [cx, cy + half, zw], [half + t / 2, t / 2, GRID_H / 2]),
            ("ny", [cx, cy - half, zw], [half + t / 2, t / 2, GRID_H / 2]),
        ]:
            spec.worldbody.add_geom(
                name=f"grid_hi_{idx}_{side}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=np.asarray(pos, dtype=np.float64),
                size=np.asarray(size, dtype=np.float64),
                rgba=np.array([*GRID_HI_RGBA[:3], 0.0], dtype=np.float64),
                contype=0,
                conaffinity=0,
                group=2,          # 独立渲染组，不参与碰撞
            )


# 高亮边框的 4 条边名字后缀
HI_SIDES = ("px", "nx", "py", "ny")

# 目标格高亮颜色（RGB），alpha 由 set_grid_highlight 控制
_hi_cache: dict[int, list[int]] = {}


def _hi_geom_ids(model: mujoco.MjModel) -> dict[int, list[int]]:
    """缓存每个格子对应的 4 个高亮 geom id。"""
    if _hi_cache:
        return _hi_cache
    for idx in range(GRID_N * GRID_N):
        ids = []
        for side in HI_SIDES:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                    f"grid_hi_{idx}_{side}")
            if gid >= 0:
                ids.append(gid)
        _hi_cache[idx] = ids
    return _hi_cache


def set_grid_highlight(model: mujoco.MjModel, idx: int | None = None) -> None:
    """把第 idx 个格子（0..8）的高亮边框点亮，其余熄灭；idx=None 全灭。

    只改 `model.geom_rgba` 的 alpha，不动几何与碰撞，可每帧调用。
    """
    ids = _hi_geom_ids(model)
    for i, gids in ids.items():
        a = 1.0 if (idx is not None and i == int(idx)) else 0.0
        for gid in gids:
            model.geom_rgba[gid, 3] = a


def grid_cell_of_ball(model: mujoco.MjModel, data: mujoco.MjData,
                      ball_id: int) -> int | None:
    """判断球当前落在哪个格子里；不在任何格子内则返回 None。"""
    p = data.geom_xpos[ball_id]
    half = GRID_CELL / 2.0
    for idx in range(GRID_N * GRID_N):
        c = cell_center(idx)
        if abs(p[0] - c[0]) < half and abs(p[1] - c[1]) < half:
            return idx
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=str, default=None, help="导出组合模型到 XML 路径")
    parser.add_argument("--seconds", type=float, default=None, help="渲染持续秒数（默认无限）")
    args = parser.parse_args()

    spec = build_ur5e_leap()
    model = spec.compile()
    data = mujoco.MjData(model)

    # 把 UR5e 放到一个自然姿态，让手悬在桌面上方（便于观察）
    # qpos 前 6 个是 UR5e 关节，之后是 LEAP Hand 的 16 个关节
    if model.nq >= 6:
        home = np.array([0.0, -np.pi / 2, np.pi / 2, 0.0, 0.0, 0.0])
        data.qpos[:6] = home
    mujoco.mj_forward(model, data)

    print("=" * 60)
    print("组合模型编译成功")
    print(f"  nbody = {model.nbody}")
    print(f"  nq    = {model.nq}   (UR5e 6 + Leap Hand 16 + 球 7)")
    print(f"  nu    = {model.nu}   (UR5e 6 + Leap Hand 16)")
    print(f"  末端 site : ur5e_eef_site")
    print(f"  手掌 body : leap_palm")
    print(f"  小球 body : ball")
    print(f"  箱子      : box_bottom / box_wall_*")
    print("=" * 60)

    if args.dump:
        model.save_xml(args.dump)
        print(f"已导出组合模型 -> {args.dump}")

    if args.seconds is not None and args.seconds <= 0:
        print("--seconds <= 0，跳过渲染")
        return

    # 渲染验证（阻塞式 viewer）
    print("\n启动 MuJoCo 渲染窗口（关闭窗口退出）...")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()
        if args.seconds is None:
            # 无限循环，直到用户关闭窗口
            try:
                while viewer.is_running():
                    mujoco.mj_step(model, data)
                    viewer.sync()
            except KeyboardInterrupt:
                pass
        else:
            t0 = os.times().elapsed if hasattr(os, "times") else 0.0
            import time
            t0 = time.time()
            while time.time() - t0 < args.seconds:
                mujoco.mj_step(model, data)
                viewer.sync()


if __name__ == "__main__":
    main()

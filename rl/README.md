# UR5e 机械臂到达任务 —— 纯手写 PPO 强化学习

一个**纯 NumPy + MuJoCo** 实现的 PPO（Proximal Policy Optimization）训练闭环，
用于控制 UR5e 六轴机械臂末端到达目标点。**不依赖 PyTorch / TensorFlow**，
所有网络前向、反向传播、梯度下降均为手写，便于理解 RL 原理。

## 目录

```
rl/
├── grasp/                      # 任务一：UR5e + LEAP Hand 抓球 + 9 宫格放置
│   ├── ur5e_leap.py            # UR5e + LEAP Hand 组合模型装配（碰撞位掩码 v2）
│   ├── grasp_env.py            # 抓取环境（36 维观测 / 22 维动作）
│   ├── bc_pretrain.py          # 行为克隆预热（脚本专家 → actor + critic）
│   ├── train_grasp.py          # 抓取训练脚本（BC 预热 + PPO 微调）
│   ├── demo_grasp.py           # 抓取 + 装箱演示
│   ├── place.py                # 闭环放置控制器（9 宫格选择性投放）
│   └── checkpoints/            # ppo_grasp.npz / ppo_grasp_bc.npz / grasp_metrics.json
│
├── inhand/                     # 任务二：Shadow Hand 掌内立方体旋转（OpenAI 2018）
│   ├── inhand_env.py           # 掌内旋转环境（65 维观测 / 18 维 × 11 bins）
│   ├── train_inhand.py         # 训练脚本（纯 NumPy PPO，yaw → 3D 课程）
│   ├── demo_inhand.py          # 演示脚本
│   └── checkpoints/            # ppo_inhand_discrete.npz / ppo_inhand.npz / metrics
│
├── reach_env.py                # 到达任务环境（MuJoCo + NumPy，Gymnasium 风格）
├── train.py                    # 到达任务训练脚本
├── demo.py                     # 到达任务演示脚本
│
├── ppo.py                      # 共享：纯手写 PPO（连续高斯 + 离散 11 bins）
├── checkpoints/                # 到达任务产物（ppo_reach.npz / metrics.json）
└── README.md
```

## 任务设计

**任务：定点到达（Reach）** —— 控制 UR5e 末端执行器（`ur5e_eef_site`）移动到给定目标点。

| 项 | 设定 |
| --- | --- |
| 状态 S | 末端→目标相对向量 (3) + 末端位置 (3) + 6 关节 sin/cos (12) = **18 维** |
| 动作 A | 6 关节的**目标角度增量**（∈[-1,1]⁶，乘 `delta_max=1.5`） |
| 底层控制 | **PD + 重力补偿**（关节空间，kp=80, kd=8） |
| 奖励 R | `-dist + 1.0·𝟙[dist < 0.04]`（稠密负距离 + 到达 bonus） |
| 回合 | 最长 200 步，或末端进入目标 0.04m 球内提前结束 |
| 初始姿态 | 经典 elbow-down home 姿态（非奇异、稳定） |

### 为什么用 PD 而不是纯力矩？

这是本 demo 的**核心设计决策**。如果策略直接输出关节力矩（`control_mode="torque"`），
那么网络必须**从零自学重力补偿**——UR5e 肩关节的重力矩达 **-52 N·m**，
纯手写 PPO 在数万步内几乎无法收敛（实验验证 reward 停滞在 -100）。

真实 UR5e 同样采用**底层关节控制器 + 上层轨迹规划**的分层架构。
这里用 PD + 重力补偿充当底层控制器，让策略只需学习"往哪个角度动"，
物理稳定性由控制器保证，收敛快、演示稳定。

两种模式可在 `reach_env.py` 里切换（`control_mode` 参数），建议对比体验。

## 快速开始

### 1. 训练

```bash
python rl/train.py                       # 固定目标训练（默认 10 万步）
python rl/train.py --random              # 每回合随机目标
python rl/train.py --total 50000         # 指定总步数
```

### 2. 演示

```bash
python rl/demo.py                        # 固定目标演示（无渲染，打印过程）
python rl/demo.py --render               # 开启 MuJoCo 可视化窗口
python rl/demo.py --random --episodes 5  # 随机目标 5 回合
```

> 注意：请从项目根目录运行（或使用绝对路径），确保 `model/...` 相对路径可解析。

## 为什么选 PPO 而不是 SAC？

对于这个 UR5e 到达任务：

- **PPO**：on-policy、实现简单、超参鲁棒、样本效率足够。连续控制 + 短 horizon（200 步）
  场景下 PPO-Clip 是工程上最省心的选择，也是本 demo 想展示的"可手写"算法。
- **SAC**：off-policy、样本效率更高，但需要经验回放、双 Q 网络、目标网络、熵温度自动调节，
  手写复杂度和调参难度显著上升。

**结论**：教学/演示场景选 **PPO**；若未来扩展到需要大量样本的抓取-装箱任务，再考虑 SAC。

---

# 第二阶段：UR5e + LEAP Hand 抓取任务

在到达任务基础上，给 UR5e 末端装上 **LEAP Hand**（16 自由度灵巧手），
让策略学习**夹住桌面小球并抬离桌面**。

## 任务设计

| 项 | 设定 |
| --- | --- |
| 状态 S | 球相对掌心向量 (3) + 掌心位置 (3) + [球高, 掌球距] (2) + 臂 6 关节 sin/cos (12) + 手 16 关节 (16) = **36 维** |
| 动作 A | 臂 6 关节目标角增量 + 手 16 关节目标角（∈[-1,1]²²） |
| 底层控制 | **关节空间 PD + 重力补偿**（kp=80, kd=8），每 RL 步 20 个物理子步（0.02 s） |
| 成功判据 | `lift = ball_z - settle_z > lift_z = 0.04 m` |
| 回合 | 固定 300 步，**成功后不终止**（见下文"奖励设计踩坑"） |

## 三级训练流水线

纯 PPO 从随机初始化直接学抓取**不可能收敛**（22 维连续动作 + 稀疏成功信号）。
采用 **脚本专家 → 行为克隆 → PPO 微调** 三级流水线：

```bash
# 1) 行为克隆预热：用脚本专家轨迹同时预训练 actor 和 critic
python rl/grasp/bc_pretrain.py

# 2) PPO 微调（从 BC 权重出发，小学习率避免破坏已学策略）
python rl/grasp/train_grasp.py --init rl/grasp/checkpoints/ppo_grasp_bc.npz \
    --total 40000 --lr 1e-4 --horizon 300 --seed 0

# 3) 演示
python rl/grasp/demo_grasp.py --ckpt rl/grasp/checkpoints/ppo_grasp.npz --no-viewer
python rl/grasp/demo_grasp.py --ckpt rl/grasp/checkpoints/ppo_grasp.npz   # 开可视化
```

### 为什么必须先做行为克隆？

1. **探索空间太大**：22 维动作，随机策略碰到「指尖同时接触球两侧」的概率近乎 0。
2. **奖励稀疏**：`r_lift` 要求 `n_contact >= 2`，纯随机几乎拿不到正梯度。
3. **critic 也需要预热**：只预热 actor 时，critic 输出随机值 → GAE 优势全错 →
   PPO 第一步就把好策略摧毁（实测成功率从 1.00 直接归零）。`bc_pretrain.py`
   的 `critic_fit()` 用专家回报做 MSE 回归解决这个问题。

## 奖励设计（含三个已修复的奖励黑客）

```python
# 1) 基础奖励（_reward）：接近 + 闭合 + 接触数 + 抬升
r_tip   = exp(-tip_dist / 0.05)                          # 指尖接近球
r_close = 0.5 * close_frac * 𝟙[tip_dist < 0.10]          # 手指闭合程度
r_grip  = min(n_contact, 3) / 3                          # 接触点数量
r_lift  = 2.0 * clip(lift / lift_z, 0, 1) * 𝟙[n_contact>=2]  # 抬升（在阈值处饱和）

# 2) 持续保持奖励：必须用「当前 lift」而非「曾经成功」
r_hold   = 𝟙[lift > lift_z]

# 3) 分级高度奖励：填补阈值以上的零梯度区
r_height = 0.5 * clip(lift / lift_z, 0, 3.0) * 𝟙[n_contact>=2]

reward = (r_tip + r_close + r_grip + r_lift + r_hold + r_height) * 0.2
```

### 踩坑 1：成功即终止回合 → 策略故意不抬满

最初设计是「`lift > lift_z` 就 `done=True` 并给 +20 成功奖励」。
PPO 学到的却是：**抬到刚好 0.0257（阈值 0.04 以下）就停手**——
因为一旦真抬过去，回合立刻结束，后续所有 `r_tip`/`r_close` 密集奖励全部拿不到。

**修复**：成功**不终止回合**，改用 `_success` 闩锁 + 每步 `r_hold` 持续奖励。
现在抬得越高、保持越久，总回报越高。

### 踩坑 2：阈值以上零梯度 → 策略"刚好达标就收手"

`r_lift` 用 `clip(lift/lift_z, 0, 1)`，越过 `lift_z` 就饱和为 1.0；`r_hold` 又是二值量。
于是**阈值以上整片区域奖励梯度为 0**，PPO 没有任何动机继续往上抬。

**证据**：确定性策略的 `max_lift` 精确停在 **0.0634**，10 个 seed 之间差异只有
**±0.0004**——这是"刚好越过阈值就收手"的典型特征，而非"抬不动"（BC 能到 0.2195）。

**修复**：新增 `r_height = 0.5 * clip(lift/lift_z, 0, 3.0)`，封顶 `3×lift_z = 0.12 m`。
必须用 `n_contact >= 2` 门控，否则"把球拍飞到空中"也能拿满高度奖励。

### 踩坑 3：checkpoint 保存判据只看离散成功率

原代码 `if eval_succ >= best_eval_succ: save()`。一旦某轮达到 1.00，
之后**每次评估都满足 `>=`** 并覆盖保存 → 磁盘上留下的是"最后一轮"而非"最好一轮"。
实测 `eval_lift` 从 0.191 一路退化到 0.063，保存的却是 0.063。

**修复**：成功率 + 抬升高度双判据。
```python
better = (eval_succ > best_eval_succ) or (
    eval_succ == best_eval_succ and eval_lift > best_eval_lift)
```

## 实测结果

修复上述三个问题后，PPO 微调带来了**真实策略改进**（而非仅保持 BC 水平）：

| 指标 | 修复前 | 修复后 | 变化 |
| --- | --- | --- | --- |
| 最大抬升 `max_lift` | 0.0634 m | **0.2367 m** | **+273%** |
| 平均总回报 | 244.50 | **306.48** | +25% |
| 首次成功步数 | 108 | **89** | 快 19 步 |
| 成功率（10 seed 确定性） | 10/10 | **10/10** | 持平 |

对照参考：BC 预热模型 `max_lift = 0.2195`，脚本专家 `0.1411`。
新 PPO 模型的 0.2367 已**超过 BC**，说明微调阶段确实在优化策略。

## 其他实现要点

- **碰撞位掩码 v2**：`ROBOT_BIT=0x1 / BALL_BIT=0x2 / TABLE_BIT=0x4`。
  机器人 geom 全部设为 `contype=ROBOT_BIT, conaffinity=BALL_BIT`，
  既消除初始姿态下 73 个自碰撞，又避免手指根节穿透桌面。
- **PD 控制的 `ctrl` 必须每个物理子步重算**。若冻结 `ctrl` 连跑 20 步，
  重力累积会让球被弹飞数米。
- **抬升前不能 `data.qvel[:] = 0.0`**。清零速度会破坏接触约束导致球滑落，
  正确做法是保存 `qpos/qvel` 后只调用 `mj_forward`。
- **`MjsGeom.size` 必须赋 3 元素数组**（球只用第 1 个分量）。
- **奖励量级要匹配 critic 容量**：原始奖励总和达 5888，压缩 `reward_scale=0.2` 后
  约 234，critic 才能拟合。

---

# 第三阶段：抓取 → 搬运 → 装箱（球池 → 3×3 宫格）

在第一阶段到达、第二阶段抓取之上，把任务串成完整的**装箱流水线**：

```
球池(灰色托盘) ──抓取──▶ 抬升 ──闭环搬运──▶ 3×3 棕色宫格(可选格) ──释放──▶ 撤离
```

场景在 `ur5e_leap.py` 里程序化生成（`ngeom 120 → 169`）：

| 元素 | 位置 / 尺寸 |
| --- | --- |
| 桌面 `table` | `pos=(0.476, 0.134, 0.000)`，`size=(0.35, 0.35, 0.02)` |
| 球池托盘 `tray` | 桌面上 `(0.476, 0.134)`，内腔 0.055、壁厚 0.008、高 0.010 |
| 宫格底板 `grid_floor` | `pos=(0.420, 0.330, 0.021)`，`size=(0.114, 0.114, 0.0005)` |
| 宫格分隔筋 `grid_*` | 4 条边框 + 内部 4 条分隔，高 0.010 |
| 高亮边框 `grid_hi_<i>_<side>` | 每格 4 条，共 36 个 geom，默认 `alpha=0` |
| 球 | 半径 0.030，`contype=BALL_BIT`，`conaffinity=TABLE_BIT` |

### 宫格几何常量

```python
TABLE_TOP      = 0.020   # 桌面高度
GRID_POS       = (0.420, 0.330)
GRID_N         = 3
GRID_CELL      = 0.068   # 单格边长
GRID_SEP       = 0.005   # 分隔筋厚
GRID_FRAME     = 0.007   # 外框厚
GRID_FLOOR     = 0.001   # 底板厚
GRID_HALF      = 0.114   # 宫格半宽
BALL_RADIUS    = 0.030
RELEASE_EXTRA_Z= 0.010   # 释放时球心额外抬高，防止弹跳滚出格
ball_rest_z    = TABLE_TOP + GRID_FLOOR + BALL_RADIUS   # = 0.051
```

### 9 个格子的中心坐标（行优先，`cell 0` 在左下角）

| idx | 中心 (x, y) | idx | 中心 (x, y) | idx | 中心 (x, y) |
| --- | --- | --- | --- | --- | --- |
| 0 | (0.347, 0.257) | 1 | (0.420, 0.257) | 2 | (0.493, 0.257) |
| 3 | (0.347, 0.330) | 4 | (0.420, 0.330) | 5 | (0.493, 0.330) |
| 6 | (0.347, 0.403) | 7 | (0.420, 0.403) | 8 | (0.493, 0.403) |

容差：`±GRID_CELL/2 = ±0.034 m`。

### 用法

```bash
# 抓球并放进格 4（中心格）
python rl/grasp/demo_grasp.py --cell 4

# 放进格 8（最难的对角格）
python rl/grasp/demo_grasp.py --cell 8

# 半速播放，便于观察
python rl/grasp/demo_grasp.py --cell 4 --speed 0.5

# 只抓取不放置
python rl/grasp/demo_grasp.py --no-place
```

演示开始时会先把目标格的高亮边框点亮（`set_grid_highlight(model, idx)`），
结束后用 `ball_cell()` 判定球落在第几格。

## 为什么放置必须闭环

这是本阶段**最反直觉的一点**。运动学 IK 可以收敛到残差 `≈0.0000`，
但物理执行后掌心只能到 `z=0.155~0.172`（目标更低）——
**`kp=80` 的 PD 控制器在远伸/低姿态下存在 4~8 cm 的位姿相关稳态下垂**。
开环「算一次 IK → 执行 → 松手」必然把球放歪出格。

诊断链条（累积记录，避免重复踩坑）：

1. 初版用 `d.xpos[ball_id]` 做 Jacobian 目标 → **Jacobian 全零**。
   球的 `xpos` 由 freejoint 的 `qpos[22:25]` 决定，只改臂关节再 `mj_kinematics`
   时球不跟臂动。**修复：改用 `leap_palm` 的 `xpos` 作代理**。
2. 只解 xy → 掌心 z 失控 → 球从 35~45 cm 高空掉落，全部 MISS。
3. 3D IK 运动学完美（`res≈0.0000`）但物理不跟随 → 确认是 PD 稳态误差，
   不是碰撞（空手下降到格 4，`ncon=0` 却 `z_err=+0.038~+0.085`）。
4. 闭环迭代震荡 → 增益过高。

### 闭环算法（`rl/grasp/place.py` 的 `move_ball_to`）

```python
q_prev   = q_from.copy()
palm_tgt = ball_tgt - (xpos[ball] - xpos[palm])   # 用当前相对位姿换算掌心目标
best     = (1e9, q_prev.copy())

for it in range(FB_ITERS):        # 16 轮
    q_ik = ik_palm(q_prev, palm_tgt)          # 3-DOF 阻尼最小二乘 (j0,j1,j2)
    q    = 0.6 * q_ik + 0.4 * q_prev          # ★ 低通，抑制远伸震荡
    ramp(q_prev, q, 130 if it == 0 else 90)   # 从上轮实际 q 插值出发
    q_prev = q

    err = ball_tgt - xpos[ball]
    if |err| < best[0]: best = (|err|, q.copy())
    if |err| < 1.5e-3:  break
    palm_tgt = palm_tgt + 0.45 * err          # ★ 增益不能高，0.8 会震荡

return best[1]                                # 返回历史最优，而非最后一轮
```

三个关键常数：`FB_GAIN=0.45`、`FB_ITERS=16`、`FB_TOL=1.5e-3`。

### 释放高度

`RELEASE_EXTRA_Z = 0.010`。实测 `extra=0.004` 时 3/6 出界（球在格底弹跳后滚出），
`extra=0.010` 时 6/6 进格。

### 实测结果（9/9 全部进格）

```
格 0 (0.347,0.257): 释放后 (0.3528,0.2547,0.0471) dx=+0.0058 dy=-0.0023  IN CELL
格 1 (0.420,0.257): 释放后 (0.4203,0.2541,0.0471) dx=+0.0003 dy=-0.0029  IN CELL
格 2 (0.493,0.257): 释放后 (0.4921,0.2442,0.0472) dx=-0.0009 dy=-0.0128  IN CELL
格 3 (0.347,0.330): 释放后 (0.3471,0.3292,0.0471) dx=+0.0001 dy=-0.0008  IN CELL
格 4 (0.420,0.330): 释放后 (0.4202,0.3304,0.0471) dx=+0.0002 dy=+0.0004  IN CELL
格 5 (0.493,0.330): 释放后 (0.5059,0.3339,0.0463) dx=+0.0129 dy=+0.0039  IN CELL
格 6 (0.347,0.403): 释放后 (0.3418,0.3887,0.0479) dx=-0.0052 dy=-0.0143  IN CELL
格 7 (0.420,0.403): 释放后 (0.4303,0.4309,0.0540) dx=+0.0103 dy=+0.0279  IN CELL
格 8 (0.493,0.403): 释放后 (0.5038,0.4119,0.0462) dx=+0.0108 dy=+0.0089  IN CELL
成功 9/9
```

最大偏差 `dy=+0.0279`（格 7，接近 ±0.034 容差边界），其余均在 ±0.013 内。

## `place.py` 的接口

```python
from place import PlaceController, HAND_CLOSE, HAND_OPEN

ctl = PlaceController(model, data)   # kp=80, kd=8 与训练时一致
ctl.on_step = callback               # 每个物理步后回调，用于逐帧渲染/限速

q_lift = ctl.grasp_and_lift(0.42)    # 闭合手 + 抬臂
r = ctl.place_to_cell(4, q_lift)     # 一站式：搬运 → 释放 → 撤离
# r = {ok, cell, target, pos, err_xy, q_goal}
```

底层方法：`pd_run` / `ramp` / `hand_ramp` / `fk_palm` / `ik_palm` / `reset_scene` /
`close_hand` / `lift` / `move_ball_to` / `move_ball_to_cell` / `release` /
`ball_pos` / `ball_cell` / `ball_error_to_cell`。

## 可视化

`grasp_env.py` 的 `_setup_viewer()` 与 C++ 查看器（`src/viewer.cpp`）保持一致的
「简洁」观感：

- 相机：`mjCAMERA_FREE`、`lookat=(0.40, 0.28, 0.06)`、`distance=0.95`、
  `azimuth=135°`、`elevation=-25°`
- 关闭 13 个 `mjtVisFlag`（关节轴 / 执行器 / 质心 / 惯量 / 接触点 / 接触力 /
  选中高亮 / 肌腱 / 测距仪 / 约束 / 自动连接 / 扰动力 / 静态体）
- 打开 5 个 `mjtRndFlag`（阴影 / 反射 / 天空盒 / 雾），关闭 `WIREFRAME` / `HAZE` /
  `SEGMENT` / `IDCOLOR`
- 碰撞体设为 `group="3"` + `rgba="0 0 0 0"`，只在需要时用高亮边框指示目标格

---

## 扩展方向

1. **随机目标**：已内置（`--random`），观测用相对向量，天然支持目标泛化。
2. **视觉输入**：把状态换成 MuJoCo 渲染的相机图像 + CNN 策略（需引入卷积）。
3. **多球装箱**：当前只有一颗球。扩展到多球需要处理球池内的球间碰撞、
   目标格占用判定，以及一个简单的调度器（先挑最近的可达球）。
4. **SAC 对照**：在 `ppo.py` 旁新增 `sac.py`，复用 `reach_env.py`，对比样本效率。

## 实现要点（供学习）

- **手写反向传播**：`MLP.forward` 缓存中间量，`backward` 手动计算 `dW1,db1,dW2,db2`。
- **PPO-Clip 梯度**：`min(surr1, surr2)` 的分支梯度——`surr1<=surr2` 时取
  `ratio*adv`，否则裁剪分支梯度为 0。
- **对角高斯策略**：`log_std` 是可学习参数，`d logp/d log_std = diff² - 1`。
- **GAE(λ)**：在 `train.py` 的 `compute_gae` 里倒序递推计算优势。
- **梯度缩放**：损失是对 **minibatch** 求 mean，故梯度除以 `m`（而非总 batch `n`）。

---

## 新任务：Shadow Hand 掌内立方体旋转（复现 OpenAI 2018）

参考：*Learning Dexterous In-Hand Manipulation*（OpenAI, 2018）。

- **模型**：`model/shadow-hand/`，Shadow Hand E3M5（24 关节 / 20 电机，
  四指远端两节 J1+J2 用腱耦合），掌心朝上固定，5 cm / 0.1 kg 立方体自由放在掌心。
  `shadow-hand.xml` 是 urdfbase 的原始导出，`shadow-hand-inhand.xml` 是任务场景
  （Menagerie 模型 + 掌心朝上安装 + 立方体 + 2 ms 物理步）。
- **环境**：`rl/inhand/inhand_env.py`
  - 80 ms 控制周期（40 × 2 ms 物理步）
  - 动作 18 维（**手腕锁死**，只留手指电机，与论文固定基座一致），
    **每维 11 个等宽 bin（论文原版离散动作）**，映射到 [-1,1]
    后作为相对当前关节角/腱长度的目标增量，EMA 平滑系数 0.3
  - 观测默认 278 维：4 帧历史 ×（手 qpos/qvel + 立方体位姿/速度 + 目标四元数，65）
    + 上一步动作（18）；`--history 0` 退回单帧 65 维（兼容旧 checkpoint）
  - 奖励：`r = d_t − d_{t+1}`；达成（`d < 0.4 rad`）+5；掉落 −20
  - 回合：掉落 / 8 s 未达成当前目标 / 连续 50 个目标 / 600 步
- **训练**：`rl/inhand/train_inhand.py`（复用纯 NumPy `ppo.py`）
  - 默认课程：目标角 yaw 0.8 → 1.57、3D 0.5 → 1.0，容差 0.6 → 0.4（每阶段重新退火），
    可用 `--angle-start / --angle-ramp-steps / --switch-angle-start / --tol-start / --tol-end / --tol-steps` 调整
  - 动作平滑：变化惩罚默认 0.005（`--action-penalty`）、中间 bin 初始偏置 0.5（`--mid-bias`）
  - 目标采样：`--min-gap`（训练默认 0.05 = 旧行为；调大到 0.25 会让每个目标至少比
    容差远 0.25 rad，迫使策略学更大幅度的真实转动；演示默认 0.25）
  - 熵系数按总步数从 1e-3 线性衰减到 1e-4（`--entropy-start / --entropy-end`）
  - 并行采集：默认自动开 `min(6, CPU-2)` 个 worker 进程（`--workers`，1 = 单进程），
    每进程独立 MuJoCo 环境 + 策略副本，实测 6 进程约 2.4x 端到端加速
  - 评估修正：独立 eval 环境，固定「阶段最终角 + tol_end」跑 `--eval-episodes`（默认 10）回合，
    checkpoint 选择标准与部署目标一致
  - `--minibatch 256`（默认）：NumPy 下比 64 快约 3.7x
  - LSTM 策略：`--lstm`（论文结构）。观测自动用 1 帧 + 上一步动作（83 维），
    手写 BPTT，训练用「存储隐状态 + 分块截断」（`--chunk-len 64`）；
    checkpoint 为 `checkpoints/ppo_inhand_lstm.npz`
  - 阶段切换：`--switch-at` 步后从 yaw 切到 3D，切换时把 yaw 最优模型另存为
    `checkpoints/ppo_inhand_discrete_yaw.npz`（LSTM 为 `..._lstm_yaw.npz`）
- **演示**：`rl/inhand/demo_inhand.py`

```bash
py rl/inhand/train_inhand.py                                   # 默认离散动作 + yaw 20 万步后切 3D
py rl/inhand/train_inhand.py --goal-mode 3d --goal-angle 1.0   # 直接训 3D 目标
py rl/inhand/train_inhand.py --lstm                            # LSTM 策略（论文结构）
py rl/inhand/train_inhand.py --continuous                      # 对照组：连续高斯动作
py rl/inhand/train_inhand.py --history 0                       # 单帧观测（对照旧 checkpoint）
py rl/inhand/demo_inhand.py                                    # 加载离散 checkpoint + 可视化
py rl/inhand/demo_inhand.py --lstm --goal-angle 0.8            # LSTM 演示
py rl/inhand/demo_inhand.py --zero-action                      # 零动作基线
```

### 手腕锁死后的评估结果（30 回合确定性评估，`--min-gap 0.2`）

> 重要修正：早期 20 维动作里包含 `rh_WRJ1/WRJ2` 两个手腕电机，策略通过**转手腕把
> 整只手连同方块一起转**来达成目标，并非真正的掌内指间旋转。现已把动作改为
> **18 维纯手指**（手腕恒为 0，论文的手是固定基座），观测 278 维（LSTM 为 83 维）。
> 旧的 20 维 checkpoint 与此不兼容，仅作历史留档。

手腕锁死后从头训练 MLP 200 万步（min-gap 0.2、yaw→3D 课程）的结果：

| 目标 | checkpoint | 成功回合（seed 1 / 3） | 平均转角 |
| --- | --- | --- | --- |
| 3D 0.8 rad | `ppo_inhand_discrete.npz` | 3/30 / 3/30 | 22~29° |
| 3D 1.0 rad | 同上 | 2/30 | 24° |
| yaw ±1.57 | `ppo_inhand_discrete_yaw.npz` | 0/30 | 22° |

结论：去掉手腕后任务难度大幅上升，当前仅学会小幅搓动方块（平均 20~30°），
单目标成功率约 10%，偶尔掉落；与论文的连续再定向仍有很大差距。

观测与演示命令（渲染窗口需手动运行，脚本调用一律加 `--no-render`）：

```bash
py rl/inhand/demo_inhand.py --goal-mode 3d --goal-angle 0.8 --min-gap 0.2 --episodes 8 --seed 1
py rl/inhand/demo_inhand.py --no-render --goal-mode 3d --goal-angle 0.8 --episodes 8 --seed 1
```

注意：训练日志里的 `[评估]` 只用单个 eval 环境跑 10 回合，数值偏乐观；
30 回合多种子 demo 才是可信指标。演示用 `--min-gap 0.25/0.3` 会让每次成功
至少需要转动 14°~17°，肉眼更容易看清（成功率会与表格不同）。

演示每 25 步会打印 `rot=`（相对回合起始姿态的累计转角），查看器镜头
跟随立方体做 0.26 m 特写（3/4 视角，方块三面带红/绿/蓝凸出角标）；
如果仍被手指挡住，可用鼠标拖动/滚轮调整视角。

与论文的差异（受单机纯 NumPy PPO 限制）：

- 默认 MLP 策略用 4 帧观测历史 + 上一步动作替代记忆；`--lstm` 已是论文的
  循环结构（单帧观测 + 上一步动作 + LSTM），但仍无视觉、域随机化、观测噪声、动作延迟
- 物理步长 2 ms（论文 8 ms；Menagerie 手部位置伺服在 8 ms 下接触会发散）
- 复位用固定的「包住方块」手型 + 随机立方体朝向（论文用 100 步随机动作初始化）
- 成功容差用 0.6 → 0.4 的课程退火（论文固定 0.4），目标角也从 0.8 逐步放开

动作分布已按论文改成 **每维 11 个 bin 的离散 categorical**（`ppo.py` 的
`PPOAgentDiscrete`，各维独立采样、log 概率求和、熵正则逐维计算）；
`--continuous` 可切回原来的对角高斯策略做对照。三种策略的 checkpoint 分开保存：
`ppo_inhand_discrete.npz`、`ppo_inhand_lstm.npz` 和 `ppo_inhand.npz`。

# wonik-allegro-sim

一个**精简的 C++ MuJoCo 仿真查看器**，用于加载并可视化
[wonik-allegro](https://github.com/WonikRobotics/wonik-allegro)（Allegro 灵巧手）模型。

项目基于 [MuJoCo](https://github.com/google-deepmind/mujoco) 4.0.1 官方 `basic.cc`
示例改写，只保留「加载模型 → 渲染 → 交互」核心逻辑，便于二次开发。

---

## 功能

- 加载 `model/wonik-allegro/wonik-allegro.xml`（由 URDF 转换而来的 MJCF）
- 自由视角 + 模型内置 `fixed_view` 相机
- 鼠标旋转 / 平移 / 缩放
- 键盘暂停、复位、逐关节角度微调
- 构建后自动拷贝 `mujoco.dll` 与 `model/` 到输出目录

## 目录结构

```
fangzhen/
├── CMakeLists.txt                 # 构建脚本
├── src/
│   └── main.cpp                   # 查看器主程序
├── model/
│   └── wonik-allegro/
│       ├── wonik-allegro.xml          # MJCF 模型（供查看器加载）
│       ├── wonik-allegro.scene.xml    # 场景配置（机器人 / 仿真参数）
│       ├── wonik-allegro.params.xml   # 关节 / 控制参数
│       ├── wonik-allegro.urdf         # 原始 URDF
│       ├── meshes/                    # 11 个 STL 网格
│       ├── LICENSE
│       └── NOTICE.txt
└── README.md
```

---

## 依赖

| 依赖      | 版本   | 默认路径                        |
| --------- | ------ | ------------------------------- |
| MuJoCo    | 4.0.1  | `D:/develop/mujoco-4.0.1`       |
| GLFW      | 3.4    | `D:/develop/glfw-3.4-msvc`      |
| GLEW      | 2.2.0  | `D:/develop/glew-2.2.0-msvc`    |
| OpenGL    | 系统   | —                               |
| CMake     | ≥3.16  | —                               |
| Visual Studio | 2022 (MSVC x64) | —              |

依赖目录需包含：

```
mujoco-4.0.1/
├── include/mujoco/...
├── lib/mujoco.lib
└── bin/mujoco.dll
glfw-3.4-msvc/
├── include/GLFW/glfw3.h
└── lib/glfw3.lib
glew-2.2.0-msvc/
├── include/GL/glew.h
└── lib/glew32s.lib
```

> 若依赖不在 `D:/develop`，配置时用 `-DMUJOCO_DEPS_ROOT=<你的路径>` 指定，
> 或设置同名环境变量 `MUJOCO_DEPS_ROOT`。

---

## 构建

```powershell
# 1. 配置（Visual Studio 2022，x64）
cmake -S . -B build -G "Visual Studio 17 2022" -A x64

# 自定义依赖根目录
# cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DMUJOCO_DEPS_ROOT=E:/deps

# 2. 构建 Release
cmake --build build --config Release
```

产物：`build/bin/wonik_allegro_sim.exe`
（同目录下会自动出现 `mujoco.dll`、`mujoco_plugin/`、`model/`）

## 运行

```powershell
# 方式一：从项目根目录运行（使用相对路径加载模型）
build/bin/wonik_allegro_sim.exe

# 方式二：直接进入输出目录运行（model 已拷贝过去）
cd build/bin
./wonik_allegro_sim.exe

# 指定其他模型
./wonik_allegro_sim.exe path/to/other.xml
```

### 操作说明

| 输入                | 功能                          |
| ------------------- | ----------------------------- |
| 鼠标左键拖动        | 旋转视角                      |
| 鼠标右键拖动        | 平移视角                      |
| 鼠标中键 / 滚轮     | 缩放                          |
| `Space`             | 暂停 / 恢复物理仿真           |
| `Backspace`         | 复位仿真                      |
| `Tab`               | 循环选择关节                  |
| `←` / `→`           | 微调选中关节角度              |
| `Esc`               | 退出                          |

---

## 模型说明

`model/wonik-allegro/` 由原始 URDF 通过
[`urdf2mjcf`](https://github.com/WonikRobotics) 工具转换而来：

- 16 个主动转动关节：`rfj0-3`、`mfj0-3`、`ffj0-3`、`thj0-3`
- 16 个执行器，命名前缀 `allegro_left`
- 21 个 link，含地面平面与 `fixed_view` 相机

> 转换时 URDF 未定义惯性，可动 link 使用 `1e-3 kg` 占位质量，
> 因此默认仅作**运动学可视化**。如需动力学仿真，请补充真实惯性与质量参数。

---

## 上传到 GitHub

```powershell
git init
git add .
git commit -m "feat: wonik-allegro MuJoCo 精简仿真查看器"

# 在 GitHub 上先创建仓库，然后：
git remote add origin https://github.com/zhenghaozhejdjhg/wonik-allegro-sim.git
git branch -M main
git push -u origin main
```

## 拉取本项目

```powershell
git clone https://github.com/zhenghaozhejdjhg/wonik-allegro-sim.git
cd wonik-allegro-sim
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

---

## 许可

- 本项目代码：MIT
- `model/wonik-allegro/` 模型资源版权见其内 `LICENSE` 与 `NOTICE.txt`

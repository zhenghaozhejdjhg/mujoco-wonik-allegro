# fangzhen

一个**精简的 C++ MuJoCo 仿真查看器**，支持加载并可视化**多个模型**，内置：

- [wonik-allegro](https://github.com/WonikRobotics/wonik-allegro) —— Allegro 灵巧手（16 自由度）
- [universal-robots-ur5e](https://github.com/ros-industrial/universal_robot) —— UR5e 六轴机械臂（6 自由度）

项目基于 [MuJoCo](https://github.com/google-deepmind/mujoco) 4.0.1 官方 `basic.cc`
示例改写，只保留「加载模型 → 渲染 → 交互」核心逻辑，便于二次开发。

---

## 功能

- 内置**模型注册表**，运行中可随时切换模型
- 加载各模型目录下由 URDF 转换而来的 MJCF
- 自由视角 + 模型内置 `fixed_view` 相机
- 鼠标旋转 / 平移 / 缩放
- 键盘暂停、复位、逐关节角度微调、切换模型
- 构建后自动拷贝 `mujoco.dll` 到输出目录

## 模型选择

有三种方式选择要运行的模型：

| 方式 | 说明 |
| ---- | ---- |
| **数字键 `1` / `2` / …** | 运行中按序号直接切换 |
| **`M` 键** | 循环切换下一个模型 |
| **命令行 `-m <名称>`** | 启动时指定，如 `-m universal-robots-ur5e` |

启动时会在控制台列出全部可用模型及其序号。

## 目录结构

```
fangzhen/
├── CMakeLists.txt                     # 构建脚本（含模型注册表 FANGZHEN_MODELS）
├── src/
│   └── main.cpp                       # 查看器主程序
├── cmake/
│   └── model_path.h.in                # 模型注册表头模板（CMake 生成）
├── tools/
│   └── ascii2binary_stl.py            # ASCII→二进制 STL 转换（备用）
├── model/
│   ├── wonik-allegro/                 # 灵巧手模型
│   │   ├── wonik-allegro.xml              # MJCF（供查看器加载）
│   │   ├── wonik-allegro.scene.xml        # 场景配置
│   │   ├── wonik-allegro.params.xml       # 关节 / 控制参数
│   │   ├── wonik-allegro.urdf             # 原始 URDF
│   │   ├── meshes/                        # 11 个 STL 网格
│   │   ├── LICENSE
│   │   └── NOTICE.txt
│   └── universal-robots-ur5e/         # UR5e 机械臂模型
│       ├── universal-robots-ur5e.xml      # MJCF（供查看器加载）
│       ├── universal-robots-ur5e.scene.xml
│       ├── universal-robots-ur5e.params.xml
│       ├── universal-robots-ur5e.urdf
│       ├── meshes/                        # 20 个 OBJ 网格
│       ├── LICENSE
│       └── NOTICE.txt
└── README.md
```

### 新增模型步骤

1. 把模型目录放到 `model/<名称>/`，其 MJCF 命名为 `model/<名称>/<名称>.xml`
   （可用 `urdf2mjcf` 等工具从 URDF 转换）
2. 在 `CMakeLists.txt` 的 `FANGZHEN_MODELS` 列表中加入 `<名称>`
3. 重新配置构建即可，程序会自动出现新的模型序号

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
（同目录下会自动出现 `mujoco.dll`、`mujoco_plugin/`）

## 运行

```powershell
# 直接运行（默认加载注册表中第一个模型 wonik-allegro）
build/bin/wonik_allegro_sim.exe

# 用 -m 指定要运行的模型（名称见启动时列出的清单）
build/bin/wonik_allegro_sim.exe -m universal-robots-ur5e

# 也可直接给一个 MJCF 文件路径
build/bin/wonik_allegro_sim.exe path/to/other.xml
```

运行中按 `1` / `2` / …（或 `M`）即可在已注册的模型间切换。

> 程序**不依赖**构建目录下拷贝的 `model/`：默认从源 `model/` 目录
> （编译期绝对路径）加载。这是为了规避企业透明加密软件对构建期拷贝资源的
> 二次加密问题，详见下方「已知环境问题」。

### 操作说明

| 输入                | 功能                          |
| ------------------- | ----------------------------- |
| `1` / `2` / …       | 切换到对应序号的模型          |
| `M`                 | 循环切换模型                  |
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

### wonik-allegro（灵巧手）

`model/wonik-allegro/` 由原始 URDF 通过 `urdf2mjcf` 工具转换而来：

- 16 个主动转动关节：`rfj0-3`、`mfj0-3`、`ffj0-3`、`thj0-3`
- 16 个执行器，命名前缀 `allegro_left`
- 21 个 link，含地面平面与 `fixed_view` 相机

> 转换时 URDF 未定义惯性，可动 link 使用 `1e-3 kg` 占位质量，
> 因此默认仅作**运动学可视化**。如需动力学仿真，请补充真实惯性与质量参数。

### universal-robots-ur5e（六轴机械臂）

`model/universal-robots-ur5e/` 由原始 URDF（OBJ 网格）通过 `urdf2mjcf` 转换而来：

- 6 个转动关节（`shoulder_pan`、`shoulder_lift`、`elbow`、`wrist_1/2/3`）
- 6 个执行器，命名前缀 `ur5e`
- 7 个 link，20 个 OBJ 网格

---

## 已知环境问题：企业透明加密

若系统安装了企业透明加密软件（例如 **E-SafeNet / 亿赛通 Cobra DocGuard**），
会出现以下现象：

- 源目录 `model/` 里的网格（STL/OBJ）是**明文**，但 `cmake -E copy_directory` 等
  「被监控进程」拷贝出来的副本会被**重新加密**；
- MuJoCo 读取加密后的网格会报错：
  `stl_decoder: number of faces should be between 1 and 200000 ... perhaps this is an ASCII file?`

**本项目已规避**：程序默认直接从**源 `model/` 目录的绝对路径**加载模型
（编译期由 `cmake/model_path.h.in` 写入），不依赖构建期拷贝。
如需改为拷贝模型，可用 `-DCOPY_MODEL_TO_OUTPUT=ON`，但加密环境下会失效。

---

## 上传到 GitHub

```powershell
git init
git add .
git commit -m "feat: wonik-allegro MuJoCo 精简仿真查看器"

# 先在 GitHub 网页创建空仓库（标准 git push 不会自动创建），然后：
git remote add origin https://github.com/zhenghaozhejdjhg/mujoco-wonik-allegro.git
git branch -M main
git push -u origin main
```

## 拉取本项目

```powershell
git clone https://github.com/zhenghaozhejdjhg/mujoco-wonik-allegro.git
cd mujoco-wonik-allegro
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

---

## 许可

- 本项目代码：MIT
- `model/wonik-allegro/` 模型资源版权见其内 `LICENSE` 与 `NOTICE.txt`

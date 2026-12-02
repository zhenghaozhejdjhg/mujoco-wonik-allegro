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
# 直接运行（默认加载编译期写入的源模型绝对路径）
build/bin/wonik_allegro_sim.exe

# 指定其他模型
build/bin/wonik_allegro_sim.exe path/to/other.xml
```

> 程序**不依赖**构建目录下拷贝的 `model/`：默认从源 `model/` 目录
> （编译期绝对路径）加载。这是为了规避企业透明加密软件对构建期拷贝资源的
> 二次加密问题，详见下方「已知环境问题」。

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

## 已知环境问题：企业透明加密

若系统安装了企业透明加密软件（例如 **E-SafeNet / 亿赛通 Cobra DocGuard**），
会出现以下现象：

- 源目录 `model/` 里的 STL 是**明文**，但 `cmake -E copy_directory` 等
  「被监控进程」拷贝出来的副本会被**重新加密**；
- MuJoCo 读取加密后的 STL 会报错：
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

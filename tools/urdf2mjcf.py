#!/usr/bin/env python3
"""URDF → MuJoCo XML 脚手架生成器。

把 URDF 的 link / joint / inertial / mesh 转成项目约定的 MJCF：
  - actuator 名 <robot>_trq_ctrl<N>（<robot> 必须与 robot_config.xml 的 <Robot name> 一致）
  - sensor 名 <robot>_joint<N>_pos / _vel
  - 末端 site <robot>_eef_site
  - worldbody 默认生成固定视角相机 fixed_view（对准末端，--no-camera 关闭）
  - URDF <mimic> → <equality><joint>
  - 惯性张量做主轴分解（URDF 满矩阵 → MuJoCo quat + diaginertia）
  - 碰撞默认按 ur5e.xml 的位掩码（超过 30 个连杆自动改用 <contact><exclude>）

用法：
    python tools/urdf2mjcf.py model/UR5e/UR5e.urdf
    python tools/urdf2mjcf.py model/UR5e/UR5e.urdf -o model/UR5e/ur5e.xml --prefix UR5e --force
    python tools/urdf2mjcf.py model/YC200/complete_lc.urdf -o build/complete_lc_gen.xml
    python tools/urdf2mjcf.py model/arx-l5/arx-l5.urdf -o model/arx-l5/arx-l5.xml --emit-config --force

--emit-config：在 MJCF 旁额外生成 <output>.scene.xml（默认 <Scene> 场景，内含
               <RobotParameters file="./xxx.params.xml"/>）与模板文件，供 robot_config.xml 索引。

注意：使用 Pinocchio 后端时，MJCF 的 joint/body 名会按名字到 URDF 里查找，
     不要用 --prefix 改名（保持与 URDF 一致）；UR5e 走 DH 后端，改名不受影响。
"""

from __future__ import annotations

import argparse
import math
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]

IDENTITY_QUAT: Quat = (1.0, 0.0, 0.0, 0.0)

# 连杆兜底颜色（URDF 未声明材质时使用）
DEFAULT_LINK_COLOR: tuple[float, float, float, float] = (0.75, 0.75, 0.78, 1.0)
# 按角色着色的默认色：基座 / 连杆 / 关节段 / 末端
DEFAULT_ROLE_COLORS: dict[str, tuple[float, float, float, float]] = {
    "base": (0.42, 0.46, 0.52, 1.0),
    "link": DEFAULT_LINK_COLOR,
    "joint": (0.29, 0.55, 0.85, 1.0),
    "end": (0.90, 0.45, 0.26, 1.0),
}


# ---------------------------------------------------------------------------
# 数值与格式化
# ---------------------------------------------------------------------------

def fmt(x: float) -> str:
    """MuJoCo 属性格式：去掉无意义的小数与负零。"""
    if abs(x) < 1e-12:
        return "0"
    s = f"{x:.8g}"
    return "0" if s == "-0" else s


def vfmt(v: tuple[float, ...]) -> str:
    return " ".join(fmt(x) for x in v)


def parse_vec(text: str | None, n: int = 3, default: tuple[float, ...] | None = None) -> tuple[float, ...]:
    if not text:
        return default if default is not None else (0.0,) * n
    vals = [float(v) for v in text.replace(",", " ").split()]
    if len(vals) != n:
        raise ValueError(f"期望 {n} 个数，实际为 '{text}'")
    return tuple(vals)


def quat_is_identity(q: Quat) -> bool:
    return abs(q[0] - 1.0) < 1e-12 and all(abs(v) < 1e-12 for v in q[1:])


def rpy_to_mat(rpy: Vec3) -> tuple[tuple[float, float, float], ...]:
    """URDF 固定轴 XYZ（roll/pitch/yaw）→ 旋转矩阵。"""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def mat_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def transpose(a):
    return tuple(tuple(a[j][i] for j in range(3)) for i in range(3))


def mat_to_quat(m) -> Quat:
    """旋转矩阵 → (w, x, y, z)。"""
    m00, m01, m02 = m[0]
    m10, m11, m12 = m[1]
    m20, m21, m22 = m[2]
    tr = m00 + m11 + m22

    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-15:
        return IDENTITY_QUAT
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    return (w, x, y, z)


def jacobi_eigen(a) -> tuple[list[float], tuple[tuple[float, float, float], ...]]:
    """3x3 对称矩阵特征分解（Jacobi），返回按特征值降序排列的值与特征向量矩阵。"""
    A = [list(row) for row in a]
    V = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    for _ in range(64):
        off = A[0][1] ** 2 + A[0][2] ** 2 + A[1][2] ** 2
        if off < 1e-24:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = A[p][q]
            if abs(apq) < 1e-18:
                continue
            tau = (A[q][q] - A[p][p]) / (2.0 * apq)
            if tau >= 0.0:
                t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
            else:
                t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c

            app, aqq = A[p][p], A[q][q]
            A[p][p] = app - t * apq
            A[q][q] = aqq + t * apq
            A[p][q] = A[q][p] = 0.0

            for r in range(3):
                if r != p and r != q:
                    arp, arq = A[r][p], A[r][q]
                    A[r][p] = c * arp - s * arq
                    A[p][r] = A[r][p]
                    A[r][q] = s * arp + c * arq
                    A[q][r] = A[r][q]

            for r in range(3):
                vrp, vrq = V[r][p], V[r][q]
                V[r][p] = c * vrp - s * vrq
                V[r][q] = s * vrp + c * vrq

    vals = [A[i][i] for i in range(3)]
    cols = [(V[0][i], V[1][i], V[2][i]) for i in range(3)]
    order = sorted(range(3), key=lambda i: vals[i], reverse=True)
    vals = [vals[i] for i in order]
    cols = [cols[i] for i in order]

    # 保证右手系（特征向量独立翻符号不改变分解，但四元数需要右手旋转）
    det = (
        cols[0][0] * (cols[1][1] * cols[2][2] - cols[1][2] * cols[2][1])
        - cols[0][1] * (cols[1][0] * cols[2][2] - cols[1][2] * cols[2][0])
        + cols[0][2] * (cols[1][0] * cols[2][1] - cols[1][1] * cols[2][0])
    )
    if det < 0.0:
        cols[2] = tuple(-v for v in cols[2])

    rot = tuple(tuple(cols[j][i] for j in range(3)) for i in range(3))
    return vals, rot


def mesh_min_z(path: Path) -> float | None:
    """读取 STL/OBJ 顶点，返回最小 z（用于自动放置地面）。"""
    try:
        data = path.read_bytes()
    except OSError:
        return None

    suffix = path.suffix.lower()
    if suffix == ".stl":
        if len(data) >= 84:
            count = struct.unpack_from("<I", data, 80)[0]
            if count > 0 and 84 + count * 50 <= len(data):
                zmin = math.inf
                for i in range(count):
                    base = 84 + i * 50 + 12
                    for k in range(3):
                        zmin = min(zmin, struct.unpack_from("<f", data, base + k * 12 + 8)[0])
                return zmin if math.isfinite(zmin) else None
        try:
            text = data.decode("utf-8", errors="ignore")
        except Exception:
            return None
        zmin = math.inf
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) == 4 and parts[0].lower() == "vertex":
                try:
                    zmin = min(zmin, float(parts[3]))
                except ValueError:
                    continue
        return zmin if math.isfinite(zmin) else None

    if suffix == ".obj":
        zmin = math.inf
        for line in data.decode("utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) >= 4 and parts[0] == "v":
                try:
                    zmin = min(zmin, float(parts[3]))
                except ValueError:
                    continue
        return zmin if math.isfinite(zmin) else None

    return None


# ---------------------------------------------------------------------------
# URDF 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Geom:
    kind: str                       # mesh / box / cylinder / sphere / capsule
    mesh: str | None = None
    size: tuple[float, ...] = ()
    pos: Vec3 = (0.0, 0.0, 0.0)
    quat: Quat = IDENTITY_QUAT
    scale: Vec3 = (1.0, 1.0, 1.0)
    rgba: tuple[float, float, float, float] | None = None


@dataclass
class Inertial:
    pos: Vec3
    quat: Quat
    mass: float
    diag: Vec3


@dataclass
class Link:
    name: str
    inertial: Inertial | None = None
    visuals: list[Geom] = field(default_factory=list)
    collisions: list[Geom] = field(default_factory=list)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    pos: Vec3 = (0.0, 0.0, 0.0)
    quat: Quat = IDENTITY_QUAT
    axis: Vec3 = (1.0, 0.0, 0.0)
    lower: float | None = None
    upper: float | None = None
    effort: float = 0.0
    velocity: float = 0.0
    mimic: tuple[str, float, float] | None = None


@dataclass
class ConvertOptions:
    """转换参数（CLI 与 GUI 共用）。"""
    name: str | None = None
    prefix: str = ""
    actuator_prefix: str | None = None
    damping: float = 5.0
    armature: float = 0.01
    ctrl_limit: float = 100.0
    eef_offset: float = 0.05
    ground_z: float | None = None
    collision: str = "auto"
    # 同时生成默认的 <output>.scene.xml / <output>.params.xml（配套 robot_config 索引）
    emit_config: bool = False
    # 外观：urdf=读取 URDF 材质，uniform=统一，role=按角色，per_link=逐连杆
    color_mode: str = "urdf"
    link_color: tuple[float, float, float, float] = DEFAULT_LINK_COLOR
    role_colors: dict[str, tuple[float, float, float, float]] = field(
        default_factory=lambda: dict(DEFAULT_ROLE_COLORS)
    )
    link_colors: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    # 自定义碰撞：记录被用户禁止的连杆对（URDF link 名，元组内部按字典序排序）
    custom_blocked_pairs: set[tuple[str, str]] = field(default_factory=set)
    # 固定视角相机：默认生成，对准末端 body
    camera: bool = True
    camera_pos: str = "1.5 -1.5 1.0"
    camera_fovy: float = 45.0
    force: bool = False


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child(elem: ET.Element, name: str) -> ET.Element | None:
    for c in elem:
        if local_name(c.tag) == name:
            return c
    return None


def children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in elem if local_name(c.tag) == name]


# ---------------------------------------------------------------------------
# mesh 资源解析
# ---------------------------------------------------------------------------

class MeshResolver:
    """package:// URI → 输出 XML 可用的相对路径 + 资产名。"""

    def __init__(self, urdf_dir: Path, out_dir: Path, warnings: list[str]):
        self.urdf_dir = urdf_dir
        self.out_dir = out_dir
        self.warnings = warnings
        self.mesh_elements: list[dict[str, str]] = []
        self._path_cache: dict[str, Path | None] = {}
        self._key_to_name: dict[tuple, str] = {}
        self._name_keys: dict[str, tuple] = {}

    def resolve(self, uri: str, scale: Vec3) -> tuple[str, str, Path | None]:
        """返回 (asset_name, xml 中 file 属性, 实际路径)。"""
        found = self._find(uri)
        file_attr = self._file_attr(uri, found)
        key = (str(found) if found else file_attr, scale)

        if key not in self._key_to_name:
            stem = Path(found.name if found else file_attr).stem or "mesh"
            base = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_") or "mesh"
            name = base
            index = 2
            while name in self._name_keys and self._name_keys[name] != key:
                name = f"{base}_{index}"
                index += 1
            self._name_keys[name] = key
            self._key_to_name[key] = name
            attrs = {"name": name, "file": file_attr}
            if any(abs(s - 1.0) > 1e-9 for s in scale):
                attrs["scale"] = vfmt(scale)
            self.mesh_elements.append(attrs)

        if found is None:
            msg = f"mesh 未找到：{uri}（已写入推测路径 {file_attr}）"
            if msg not in self.warnings:
                self.warnings.append(msg)
        return self._key_to_name[key], file_attr, found

    def _find(self, uri: str) -> Path | None:
        if uri in self._path_cache:
            return self._path_cache[uri]

        raw = uri.strip()
        package = None
        if raw.startswith("package://"):
            rest = raw[len("package://"):].lstrip("/")
            parts = rest.split("/", 1)
            package = parts[0]
            rel = parts[1] if len(parts) > 1 else ""
        elif raw.startswith("file://"):
            rel = raw[len("file://"):]
        else:
            rel = raw

        rel_path = Path(rel.replace("\\", "/"))
        name = rel_path.name
        candidates: list[Path] = []
        if rel_path.is_absolute():
            candidates.append(rel_path)
        else:
            candidates.append(self.urdf_dir / rel_path)
            candidates.append(self.out_dir / rel_path)
            if package:
                candidates.append(self.urdf_dir / package / rel_path)
                candidates.append(self.out_dir / package / rel_path)
            candidates.extend([
                self.urdf_dir / name,
                self.urdf_dir / "meshes" / name,
                self.out_dir / name,
                self.out_dir / "meshes" / name,
            ])

        seen: set[str] = set()
        for candidate in candidates:
            key = str(candidate.resolve()) if candidate.exists() else str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_file():
                self._path_cache[uri] = candidate
                return candidate

        # 最后在 URDF 目录下按文件名递归找一次
        try:
            match = next((p for p in self.urdf_dir.rglob(name) if p.is_file()), None)
        except OSError:
            match = None
        self._path_cache[uri] = match
        return match

    def _file_attr(self, uri: str, found: Path | None) -> str:
        if found is not None:
            try:
                return Path(os.path.relpath(found, self.out_dir)).as_posix()
            except ValueError:
                return found.as_posix()
        raw = uri.strip()
        if raw.startswith("package://"):
            return raw[len("package://"):].lstrip("/")
        if raw.startswith("file://"):
            return raw[len("file://"):]
        return raw.replace("\\", "/")


# ---------------------------------------------------------------------------
# 转换器
# ---------------------------------------------------------------------------

class Converter:
    def __init__(self, urdf_path: Path, out_path: Path, options: ConvertOptions):
        self.urdf_path = urdf_path
        self.out_path = out_path
        self.options = options
        self.warnings: list[str] = []

        self.links: OrderedDict[str, Link] = OrderedDict()
        self.joints: list[Joint] = []
        self.joint_by_name: dict[str, Joint] = {}
        self.joint_by_child: dict[str, Joint] = {}
        self.children: dict[str, list[Joint]] = {}

        self.prefix = (options.prefix or "").strip("_")
        self.model_name = options.name or out_path.stem
        self.class_name = re.sub(r"[^A-Za-z0-9_]+", "_", self.prefix or self.model_name).strip("_") or "robot"

        self.welded: set[str] = set()
        self.active: list[Joint] = []          # 可控关节
        self.mimics: list[Joint] = []          # 由 equality 跟随
        self.groups: OrderedDict[str, list[Joint]] = OrderedDict()
        self.eef_sites: dict[str, list[str]] = {}

        self.collision_mode = "off"
        self.collision_is_custom = False
        self.collidable: list[str] = []
        self.adjacent_pairs: set[tuple[str, str]] = set()
        self.bits: dict[str, tuple[int, int]] = {}
        self.ground_affinity = 0
        self.excludes: list[tuple[str, str]] = []

        self.resolver = MeshResolver(urdf_path.parent, out_path.parent, self.warnings)

        self.material_defs: dict[str, tuple[float, float, float, float]] = {}
        self.link_materials: dict[str, str] = {}
        self.visual_materials: dict[str, list[str]] = {}
        self.link_material_defs: list[dict[str, str]] = []
        self.root_links: list[str] = []

    # ---- 名称 -------------------------------------------------------------

    def body_name(self, name: str) -> str:
        return f"{self.prefix}_{name}" if self.prefix else name

    def joint_name(self, name: str) -> str:
        return f"{self.prefix}_{name}" if self.prefix else name

    # ---- 解析 -------------------------------------------------------------

    def parse(self) -> None:
        robot = ET.parse(self.urdf_path).getroot()
        self.model_name = self.options.name or robot.get("name") or self.out_path.stem
        self.class_name = re.sub(
            r"[^A-Za-z0-9_]+", "_", self.prefix or self.model_name
        ).strip("_") or "robot"

        # 先收集顶层 <material name="x"><color rgba/></material>，供 visual 引用
        for elem in robot:
            if local_name(elem.tag) == "material":
                name = elem.get("name")
                rgba = self._material_rgba(elem)
                if name and rgba is not None:
                    self.material_defs[name] = rgba

        for elem in robot:
            tag = local_name(elem.tag)
            if tag == "link":
                self._parse_link(elem)
            elif tag == "joint":
                self._parse_joint(elem)

        if not self.links:
            raise ValueError("URDF 中没有 <link>")

        for joint in self.joints:
            if joint.parent not in self.links:
                raise ValueError(f"关节 {joint.name} 的 parent '{joint.parent}' 不存在")
            if joint.child not in self.links:
                raise ValueError(f"关节 {joint.name} 的 child '{joint.child}' 不存在")
            if joint.child in self.joint_by_child:
                raise ValueError(f"link '{joint.child}' 有多个 parent 关节")
            self.joint_by_child[joint.child] = joint

        self.joint_by_name = {j.name: j for j in self.joints}
        self.children = {}
        for joint in self.joints:
            self.children.setdefault(joint.parent, []).append(joint)

        for link_name, link in self.links.items():
            if link_name.lower() == "world" and (
                link.visuals or link.collisions or link.inertial is not None
            ):
                self.warnings.append(
                    "根 link 'world' 的几何/惯量已忽略（MuJoCo 世界系不能有同名 body）"
                )

        roots = [n for n in self.links if n not in self.joint_by_child]
        if not roots:
            raise ValueError("URDF 运动学树有环（找不到根 link）")
        real_roots = [n for n in roots if not self._is_virtual(n)]
        self.root_links = real_roots
        if len(real_roots) > 1:
            self.warnings.append(
                "URDF 有多个根 link：" + ", ".join(real_roots) + "；将分别挂到 worldbody"
            )

    def _parse_link(self, elem: ET.Element) -> None:
        name = elem.get("name")
        if not name:
            return
        link = Link(name)
        link.inertial = self._parse_inertial(elem, name)
        for visual in children(elem, "visual"):
            geom = self._parse_geom(visual)
            if geom:
                link.visuals.append(geom)
        for collision in children(elem, "collision"):
            geom = self._parse_geom(collision)
            if geom:
                link.collisions.append(geom)
        self.links[name] = link

    def _origin(self, elem: ET.Element | None) -> tuple[Vec3, Quat]:
        if elem is None:
            return (0.0, 0.0, 0.0), IDENTITY_QUAT
        origin = child(elem, "origin")
        if origin is None:
            return (0.0, 0.0, 0.0), IDENTITY_QUAT
        pos = parse_vec(origin.get("xyz"))
        rpy = parse_vec(origin.get("rpy"))
        return pos, mat_to_quat(rpy_to_mat(rpy))

    def _parse_inertial(self, elem: ET.Element, link_name: str) -> Inertial | None:
        inertial = child(elem, "inertial")
        if inertial is None:
            return None
        mass_elem = child(inertial, "mass")
        inertia_elem = child(inertial, "inertia")
        if mass_elem is None or inertia_elem is None:
            return None
        try:
            mass = float(mass_elem.get("value", "0"))
        except ValueError:
            return None
        if mass <= 0.0:
            return None

        ixx = float(inertia_elem.get("ixx", "0"))
        ixy = float(inertia_elem.get("ixy", "0"))
        ixz = float(inertia_elem.get("ixz", "0"))
        iyy = float(inertia_elem.get("iyy", "0"))
        iyz = float(inertia_elem.get("iyz", "0"))
        izz = float(inertia_elem.get("izz", "0"))
        if max(abs(ixx), abs(iyy), abs(izz), abs(ixy), abs(ixz), abs(iyz)) < 1e-15:
            return None

        origin = child(inertial, "origin")
        pos = parse_vec(origin.get("xyz")) if origin is not None else (0.0, 0.0, 0.0)
        rpy = parse_vec(origin.get("rpy")) if origin is not None else (0.0, 0.0, 0.0)
        rot = rpy_to_mat(rpy)
        inertia = ((ixx, ixy, ixz), (ixy, iyy, iyz), (ixz, iyz, izz))
        inertia_link = mat_mul(mat_mul(rot, inertia), transpose(rot))

        values, axes = jacobi_eigen(inertia_link)
        if any(v < -1e-9 for v in values):
            self.warnings.append(f"{link_name}: 惯性矩阵不是正定，已截断负特征值")
        values = [max(v, 1e-9) for v in values]
        if values[0] > values[1] + values[2] + 1e-6:
            self.warnings.append(
                f"{link_name}: 主惯性矩不满足三角不等式 "
                f"({values[0]:.6g} > {values[1]:.6g}+{values[2]:.6g})，MuJoCo 可能拒绝该惯性"
            )
        return Inertial(pos=pos, quat=mat_to_quat(axes), mass=mass, diag=tuple(values))

    def _material_rgba(self, elem: ET.Element) -> tuple[float, float, float, float] | None:
        """URDF <material> → rgba；支持内联颜色与按名字引用顶层材质。"""
        color = child(elem, "color")
        if color is not None and color.get("rgba"):
            try:
                values = parse_vec(color.get("rgba"), 4)
            except ValueError:
                self.warnings.append(f"材质颜色 '{color.get('rgba')}' 无法解析，已忽略")
                return None
            return tuple(min(max(v, 0.0), 1.0) for v in values)
        name = elem.get("name")
        if name and name in self.material_defs:
            return self.material_defs[name]
        return None

    def _parse_geom(self, elem: ET.Element) -> Geom | None:
        geometry = child(elem, "geometry")
        if geometry is None or len(geometry) == 0:
            return None
        node = list(geometry)[0]
        kind = local_name(node.tag)
        pos, quat = self._origin(elem)
        material = child(elem, "material")
        rgba = self._material_rgba(material) if material is not None else None

        geom: Geom | None = None
        if kind == "mesh":
            filename = node.get("filename")
            if not filename:
                return None
            scale = parse_vec(node.get("scale"), 3, (1.0, 1.0, 1.0))
            geom = Geom(kind="mesh", mesh=filename, pos=pos, quat=quat, scale=scale)
        elif kind == "box":
            size = parse_vec(node.get("size"))
            geom = Geom(kind="box", size=tuple(v * 0.5 for v in size), pos=pos, quat=quat)
        elif kind == "cylinder":
            radius = float(node.get("radius", "0"))
            length = float(node.get("length", "0"))
            geom = Geom(kind="cylinder", size=(radius, length * 0.5), pos=pos, quat=quat)
        elif kind == "capsule":
            radius = float(node.get("radius", "0"))
            length = float(node.get("length", "0"))
            geom = Geom(kind="capsule", size=(radius, length * 0.5), pos=pos, quat=quat)
        elif kind == "sphere":
            radius = float(node.get("radius", "0"))
            geom = Geom(kind="sphere", size=(radius,), pos=pos, quat=quat)
        else:
            self.warnings.append(f"不支持的 URDF 几何 '{kind}'，已跳过")
            return None

        geom.rgba = rgba
        return geom

    def _parse_joint(self, elem: ET.Element) -> None:
        name = elem.get("name")
        parent_elem = child(elem, "parent")
        child_elem = child(elem, "child")
        parent_link = parent_elem.get("link") if parent_elem is not None else None
        child_link = child_elem.get("link") if child_elem is not None else None
        if not name or not parent_link or not child_link:
            self.warnings.append(f"关节 {name} 缺少 parent/child link，已跳过")
            return

        pos, quat = self._origin(elem)
        axis_elem = child(elem, "axis")
        axis = parse_vec(axis_elem.get("xyz"), 3, (1.0, 0.0, 0.0)) if axis_elem is not None else (1.0, 0.0, 0.0)
        norm = math.sqrt(sum(v * v for v in axis))
        if norm < 1e-12:
            self.warnings.append(f"关节 {name} 的 axis 为零，回退为 (1 0 0)")
            axis = (1.0, 0.0, 0.0)
        else:
            axis = tuple(v / norm for v in axis)

        limit = child(elem, "limit")
        lower = upper = None
        effort = 0.0
        velocity = 0.0
        if limit is not None:
            try:
                if limit.get("lower") is not None:
                    lower = float(limit.get("lower"))
                if limit.get("upper") is not None:
                    upper = float(limit.get("upper"))
                effort = float(limit.get("effort", "0") or "0")
                velocity = float(limit.get("velocity", "0") or "0")
            except ValueError:
                self.warnings.append(f"关节 {name} 的 limit 无法解析，按无限位处理")
        if lower is not None and not math.isfinite(lower):
            lower = None
        if upper is not None and not math.isfinite(upper):
            upper = None
        if not math.isfinite(effort):
            effort = 0.0
        if not math.isfinite(velocity):
            velocity = 0.0

        mimic = None
        mimic_elem = child(elem, "mimic")
        if mimic_elem is not None:
            master = mimic_elem.get("joint")
            if master:
                mimic = (
                    master,
                    float(mimic_elem.get("multiplier", "1")),
                    float(mimic_elem.get("offset", "0")),
                )

        self.joints.append(
            Joint(
                name=name,
                type=elem.get("type", "revolute"),
                parent=parent_link,
                child=child_link,
                pos=pos,
                quat=quat,
                axis=axis,
                lower=lower,
                upper=upper,
                effort=effort,
                velocity=velocity,
                mimic=mimic,
            )
        )

    # ---- 布局：关节分类 / 前缀分组 / 碰撞位 --------------------------------

    def _zero_travel(self, joint: Joint) -> bool:
        return (
            joint.type in ("revolute", "prismatic")
            and joint.lower is not None
            and joint.upper is not None
            and abs(joint.upper - joint.lower) < 1e-12
        )

    def _joint_movable(self, joint: Joint) -> bool:
        if joint.type == "floating":
            return True
        if joint.type in ("revolute", "continuous", "prismatic"):
            return joint.name not in self.welded
        return False

    def _joint_rigid(self, joint: Joint) -> bool:
        return not self._joint_movable(joint)

    def layout(self) -> None:
        for joint in self.joints:
            if joint.type == "fixed":
                continue
            if joint.type == "floating":
                continue
            if joint.type == "planar":
                self.warnings.append(f"关节 {joint.name}: URDF planar 不受支持，已按固定处理")
                self.welded.add(joint.name)
                continue
            if joint.type not in ("revolute", "continuous", "prismatic"):
                self.warnings.append(f"关节 {joint.name}: 未知类型 '{joint.type}'，已按固定处理")
                self.welded.add(joint.name)
                continue
            if self._zero_travel(joint):
                self.welded.add(joint.name)
                continue
            if joint.mimic is not None:
                master = self.joint_by_name.get(joint.mimic[0])
                master_ok = (
                    master is not None
                    and master.type in ("revolute", "continuous", "prismatic")
                    and master.name not in self.welded
                )
                if master_ok:
                    self.mimics.append(joint)
                    continue
                self.warnings.append(
                    f"关节 {joint.name}: mimic master '{joint.mimic[0]}' 不存在或不可动，按主动关节处理"
                )
            self.active.append(joint)

        self._build_groups()
        self._build_collision()

    def _build_groups(self) -> None:
        if self.options.actuator_prefix:
            self.groups = OrderedDict([(self._clean_group(self.options.actuator_prefix), self.active)])
        elif self.prefix:
            self.groups = OrderedDict([(self._clean_group(self.prefix), self.active)])
        else:
            detected = self._detect_groups()
            self.groups = detected

        self.eef_sites = {}
        for group, joints in self.groups.items():
            if joints:
                self.eef_sites.setdefault(joints[-1].child, []).append(group)

    def _detect_groups(self) -> OrderedDict[str, list[Joint]]:
        matched: list[str | None] = []
        for joint in self.active:
            group = None
            m = re.match(r"^(.+?)_J\d+(?:_\d+)?$", joint.name)
            if m:
                group = m.group(1)
            if not group:
                m = re.match(r"^(.+?)_joint\d+$", joint.name, re.IGNORECASE)
                if m:
                    group = m.group(1)
            matched.append(group)

        if not matched or any(g is None for g in matched):
            if self.active and any(g is not None for g in matched):
                self.warnings.append("关节命名混合，无法自动分组；全部使用模型名作为 actuator 前缀")
            return OrderedDict([(self._clean_group(self.model_name), self.active)])

        groups: OrderedDict[str, list[Joint]] = OrderedDict()
        for joint, group in zip(self.active, matched):
            groups.setdefault(self._clean_group(group), []).append(joint)
        return groups

    @staticmethod
    def _clean_group(name: str) -> str:
        return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "robot"

    def _is_virtual(self, link_name: str) -> bool:
        if link_name.lower() == "world":
            return True
        link = self.links[link_name]
        return (
            not link.visuals
            and not link.collisions
            and link.inertial is None
            and bool(self.children.get(link_name))
        )

    def _is_dynamic(self, link_name: str) -> bool:
        joint = self.joint_by_child.get(link_name)
        while joint is not None:
            if self._joint_movable(joint):
                return True
            joint = self.joint_by_child.get(joint.parent)
        return False

    def _custom_blocked_set(self) -> set[tuple[str, str]]:
        collidable = set(self.collidable)
        blocked: set[tuple[str, str]] = set()
        for first, second in self.options.custom_blocked_pairs:
            if first == second or first not in collidable or second not in collidable:
                continue
            blocked.add(tuple(sorted((first, second))))
        return blocked

    def _build_collision(self) -> None:
        collidable = [
            name for name, link in self.links.items()
            if link.collisions and self._is_dynamic(name)
        ]
        self.collidable = list(collidable)
        collidable_set = set(collidable)
        self.adjacent_pairs = set()
        for name in collidable:
            for neighbor in self._adjacent_collidable(name, collidable_set):
                self.adjacent_pairs.add(tuple(sorted((name, neighbor))))

        requested = self.options.collision
        custom = requested == "custom"
        auto = requested == "auto"
        mode = requested
        if custom or auto:
            mode = "bitmask" if len(collidable) <= 30 else "exclude"
        self.collision_mode = mode
        self.collision_is_custom = custom
        self.bits = {}
        self.excludes = []
        self.ground_affinity = 0

        if mode == "off":
            return
        if mode == "bitmask" and len(collidable) > 30:
            self.warnings.append("bitmask 最多支持 30 个碰撞连杆，已改用 exclude")
            mode = "exclude"
            self.collision_mode = mode

        if mode == "exclude":
            self.ground_affinity = 1
            if custom:
                for pair in sorted(self.adjacent_pairs | self._custom_blocked_set()):
                    self.excludes.append(pair)
            else:
                for joint in self.joints:
                    if self._is_virtual(joint.parent):
                        continue
                    self.excludes.append((joint.parent, joint.child))
                if auto:
                    self.warnings.append(
                        f"碰撞连杆 {len(collidable)} 个 > 30，改用 <contact><exclude> 排除相邻连杆"
                    )
            return

        bits = {name: 1 << (index + 1) for index, name in enumerate(collidable)}
        all_bits = sum(bits.values())
        blocked = self._custom_blocked_set() if custom else set()
        for name in collidable:
            if custom:
                # 从“只和地面碰撞”开始，按用户勾选的连杆对逐位放开
                affinity = 1
                for other in collidable:
                    if other == name:
                        continue
                    pair = tuple(sorted((name, other)))
                    if pair in self.adjacent_pairs or pair in blocked:
                        continue
                    affinity |= bits[other]
                self.bits[name] = (bits[name], affinity)
            else:
                adjacent_bits = 0
                for neighbor in self._adjacent_collidable(name, collidable_set):
                    adjacent_bits |= bits[neighbor]
                self.bits[name] = (bits[name], 1 | (all_bits & ~bits[name] & ~adjacent_bits))
        self.ground_affinity = all_bits

    def _adjacent_collidable(self, name: str, collidable: set[str]) -> set[str]:
        adjacent: set[str] = set()

        joint = self.joint_by_child.get(name)
        while joint is not None:
            if joint.parent in collidable:
                adjacent.add(joint.parent)
                break
            joint = self.joint_by_child.get(joint.parent)

        stack = [j.child for j in self.children.get(name, [])]
        while stack:
            current = stack.pop()
            if current in collidable:
                adjacent.add(current)
                continue
            stack.extend(j.child for j in self.children.get(current, []))

        return adjacent

    # ---- 遍历 -------------------------------------------------------------

    def _roots(self) -> list[str]:
        return [name for name in self.links if name not in self.joint_by_child]

    def walk_world(self):
        """按 worldbody 顺序遍历：yield (link_name, joint|None, 是否固定到世界, 世界 z)。"""
        for root in self._roots():
            if self._is_virtual(root):
                for joint in self.children.get(root, []):
                    yield from self._walk(
                        joint.child, joint, self._joint_rigid(joint), joint.pos[2]
                    )
            else:
                yield from self._walk(root, None, True, 0.0)

    def _walk(self, name: str, joint: Joint | None, static: bool, world_z: float):
        yield name, joint, static, world_z
        for child_joint in self.children.get(name, []):
            yield from self._walk(
                child_joint.child,
                child_joint,
                static and self._joint_rigid(child_joint),
                world_z + child_joint.pos[2],
            )

    def estimate_ground_z(self) -> float:
        if self.options.ground_z is not None:
            return self.options.ground_z

        # 近似：只累加固定关节的 z 平移，忽略基座旋转（脚手架初始摆位足够）
        zmin = math.inf
        for link_name, joint, static, world_z in self.walk_world():
            if not static:
                continue
            link = self.links[link_name]
            for geom in link.visuals + link.collisions:
                if geom.kind != "mesh" or not geom.mesh:
                    continue
                _, _, resolved = self.resolver.resolve(geom.mesh, geom.scale)
                if resolved is None:
                    continue
                vert_z = mesh_min_z(resolved)
                if vert_z is not None:
                    zmin = min(zmin, world_z + geom.pos[2] + vert_z)

        if not math.isfinite(zmin):
            self.warnings.append("无法从基座网格估算地面高度，ground 放在 z=0")
            return 0.0
        # 取基座网格最低点：机器人最低点与地面接触，不额外加减偏移
        return zmin

    # ---- 输出 -------------------------------------------------------------

    def _link_role(self, name: str) -> str:
        """按运动学结构给连杆归类：base / link / joint / end。"""
        if name in self.root_links:
            return "base"
        if name in self.eef_sites or not self.children.get(name):
            return "end"
        joint = self.joint_by_child.get(name)
        if joint is not None and self._joint_rigid(joint):
            return "joint"
        return "link"

    def _link_color(self, name: str, link: Link) -> tuple[float, float, float, float]:
        """连杆级颜色（无 visual 的连杆、合并碰撞几何的兜底）。"""
        mode = self.options.color_mode
        urdf_rgba = next((g.rgba for g in link.visuals if g.rgba is not None), None)
        if mode == "uniform":
            return self.options.link_color
        if mode == "role":
            role = self._link_role(name)
            return self.options.role_colors.get(role, self.options.link_color)
        if mode == "per_link":
            return self.options.link_colors.get(name) or urdf_rgba or self.options.link_color
        return urdf_rgba or self.options.link_color

    def _visual_color(
        self, name: str, geom: Geom
    ) -> tuple[float, float, float, float] | None:
        """单个 visual 的颜色；None 表示跟随连杆级颜色。"""
        mode = self.options.color_mode
        if mode == "urdf":
            return geom.rgba
        if mode == "per_link":
            return self.options.link_colors.get(name) or geom.rgba
        return None

    def _prepare_link_materials(self) -> None:
        """按颜色模式生成材质：urdf 模式下每个 visual 保留自己的颜色。"""
        self.link_materials = {}
        self.visual_materials = {}
        self.link_material_defs = []
        base_key = tuple(round(v, 6) for v in self.options.link_color)
        color_to_name: dict[tuple[float, ...], str] = {}
        used = {"link_mat", "floor_mat"}

        def material_for(
            link_name: str, rgba: tuple[float, float, float, float]
        ) -> str:
            """同色复用同一材质；与兜底色相同则直接用 link_mat。"""
            key = tuple(round(v, 6) for v in rgba)
            if key == base_key:
                return "link_mat"
            mat_name = color_to_name.get(key)
            if mat_name is None:
                base = re.sub(r"[^A-Za-z0-9_]+", "_", link_name).strip("_") or "link"
                mat_name = f"{base}_mat"
                index = 2
                while mat_name in used:
                    mat_name = f"{base}_mat{index}"
                    index += 1
                used.add(mat_name)
                color_to_name[key] = mat_name
                self.link_material_defs.append({
                    "name": mat_name, "rgba": vfmt(rgba),
                    "shininess": "0.85", "specular": "0.75", "reflectance": "0.65",
                })
            return mat_name

        for name, link in self.links.items():
            link_rgba = self._link_color(name, link)
            self.link_materials[name] = material_for(name, link_rgba)

            visual_materials: list[str] = []
            for geom in link.visuals:
                rgba = self._visual_color(name, geom)
                visual_materials.append(
                    material_for(name, rgba if rgba is not None else link_rgba)
                )
            self.visual_materials[name] = visual_materials

    def build_xml(self) -> ET.Element:
        root = ET.Element("mujoco", {"model": self.model_name})
        root.append(ET.Comment(
            f" 由 tools/urdf2mjcf.py 从 {self.urdf_path.name} 生成（脚手架，参数按需微调） "
        ))

        ET.SubElement(root, "compiler", {"angle": "radian"})
        ET.SubElement(root, "size", {"njmax": "600", "nconmax": "150", "nstack": "300000"})
        ET.SubElement(root, "option", {
            "timestep": "0.001",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
        })

        default = ET.SubElement(root, "default")
        ET.SubElement(default, "site", {
            "rgba": "0.8 0.6 0.7 0.3", "type": "ellipsoid", "group": "3",
        })
        ET.SubElement(default, "geom", {
            "contype": "0", "conaffinity": "0", "condim": "4", "margin": "1e-3",
            "solref": "0.05 0.8", "solimp": "0.8 0.99 0.01",
            "friction": "0.6 0.005 0.0001",
        })
        ET.SubElement(default, "joint", {
            "armature": fmt(self.options.armature), "damping": "0.1",
        })
        robot_class = ET.SubElement(default, "default", {"class": self.class_name})
        ET.SubElement(robot_class, "joint", {"damping": fmt(self.options.damping)})

        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "rgba", {
            "contactpoint": "1.0 1.0 0.6 0.8",
            "contactforce": "0.2 0.98 0.2 0.8",
            "com": "0.502 1.0 0 0.5",
        })
        ET.SubElement(visual, "scale", {
            "contactwidth": "0.08", "contactheight": "0.05",
            "forcewidth": "0.03", "com": "0.1",
        })

        self._prepare_link_materials()
        worldbody = ET.Element("worldbody")
        self._build_worldbody(worldbody)

        # mesh 资产在 worldbody 生成过程中收集，这里再插到 worldbody 前面
        asset = ET.Element("asset")
        for attrs in self.resolver.mesh_elements:
            ET.SubElement(asset, "mesh", attrs)
        ET.SubElement(asset, "texture", {
            "name": "sky_tex", "type": "skybox", "builtin": "gradient",
            "rgb1": "1 1 1", "rgb2": "0.3 0.3 0.8",
            "width": "100", "height": "100",
        })
        ET.SubElement(asset, "texture", {
            "name": "floor_tex", "type": "2d", "builtin": "checker",
            "rgb1": ".2 .3 .4", "rgb2": ".1 .2 .3", "width": "100", "height": "100",
        })
        ET.SubElement(asset, "material", {
            "name": "link_mat", "rgba": vfmt(self.options.link_color),
            "shininess": "0.85", "specular": "0.75", "reflectance": "0.65",
        })
        ET.SubElement(asset, "material", {
            "name": "floor_mat", "texture": "floor_tex",
            "texrepeat": "10 10", "reflectance": "0.5",
        })
        for attrs in self.link_material_defs:
            ET.SubElement(asset, "material", attrs)

        root.append(asset)
        root.append(worldbody)

        if self.collision_mode == "exclude" and self.excludes:
            contact = ET.SubElement(root, "contact")
            for parent, child_link in self.excludes:
                ET.SubElement(contact, "exclude", {
                    "body1": self.body_name(parent),
                    "body2": self.body_name(child_link),
                })

        if self.mimics:
            equality = ET.SubElement(root, "equality")
            for joint in self.mimics:
                assert joint.mimic is not None
                master, multiplier, offset = joint.mimic
                ET.SubElement(equality, "joint", {
                    "joint1": self.joint_name(joint.name),
                    "joint2": self.joint_name(master),
                    "polycoef": f"{fmt(offset)} {fmt(multiplier)} 0 0 0",
                    "solref": "0.004 1",
                    "solimp": "0.95 0.99 0.001",
                })

        self._build_actuator(root)
        self._build_sensor(root)
        return root

    def _build_worldbody(self, worldbody: ET.Element) -> None:
        ground_z = self.estimate_ground_z()
        if self.collision_mode == "off":
            contype, conaffinity = "0", "0"
        else:
            contype, conaffinity = "1", str(max(self.ground_affinity, 1))
        ET.SubElement(worldbody, "geom", {
            "name": "ground", "type": "plane",
            "pos": f"0 0 {fmt(ground_z)}", "size": "10 10 0.1",
            "contype": contype, "conaffinity": conaffinity, "material": "floor_mat",
        })
        ET.SubElement(worldbody, "light", {
            "directional": "true", "diffuse": "0.8 0.8 0.8",
            "specular": "0.3 0.3 0.3", "pos": "0 0 4", "dir": "0 0 -1",
            "castshadow": "true",
        })

        eef_body = next(iter(self.eef_sites), None)
        if eef_body:
            ET.SubElement(worldbody, "light", {
                "mode": "targetbodycom", "target": self.body_name(eef_body),
                "diffuse": "0.5 0.5 0.5", "pos": "0 4 4", "dir": "0 -1 -1",
            })

        if self.options.camera:
            worldbody.append(ET.Comment(
                " 固定视角相机：Viewer 中 Options → Camera 选择 "
            ))
            ET.SubElement(worldbody, "camera", {
                "name": "fixed_view",
                "pos": self.options.camera_pos,
                "mode": "targetbody",
                "target": self.body_name(eef_body) if eef_body else "world",
                "fovy": fmt(self.options.camera_fovy),
            })

        worldbody.append(ET.Comment(
            " 机器人链（URDF → MJCF）；固定到世界的基座仅渲染，需要碰撞时自行设置 contype/conaffinity "
        ))
        for root in self._roots():
            if self._is_virtual(root):
                for joint in self.children.get(root, []):
                    self._emit_body(
                        worldbody, joint.child, joint, self._joint_rigid(joint)
                    )
            else:
                self._emit_body(worldbody, root, None, True)

    def _emit_body(
        self,
        parent: ET.Element,
        link_name: str,
        joint: Joint | None,
        static: bool,
    ) -> None:
        attrs: dict[str, str] = {"name": self.body_name(link_name)}
        if joint is not None:
            if any(abs(v) > 1e-12 for v in joint.pos):
                attrs["pos"] = vfmt(joint.pos)
            if not quat_is_identity(joint.quat):
                attrs["quat"] = vfmt(joint.quat)
        body = ET.SubElement(parent, "body", attrs)

        link = self.links[link_name]
        if link.inertial is not None:
            ET.SubElement(body, "inertial", {
                "pos": vfmt(link.inertial.pos),
                "quat": vfmt(link.inertial.quat),
                "mass": fmt(link.inertial.mass),
                "diaginertia": vfmt(link.inertial.diag),
            })
        elif joint is not None and self._joint_movable(joint):
            x = self.body_name(link_name)
            self.warnings.append(f"{x}: 可动关节 link 缺少惯性，已填 1e-3 kg 占位")
            ET.SubElement(body, "inertial", {
                "pos": "0 0 0", "mass": "0.001",
                "diaginertia": "1e-5 1e-5 1e-5",
            })

        if joint is not None and self._joint_movable(joint):
            if joint.type == "floating":
                ET.SubElement(body, "freejoint")
            else:
                self._emit_joint(body, joint)

        self._emit_geoms(body, link, static)

        for group in self.eef_sites.get(link_name, []):
            ET.SubElement(body, "site", {
                "name": f"{group}_eef_site",
                "pos": f"0 0 {fmt(self.options.eef_offset)}",
                "size": "0.02",
                "rgba": "0 0 0 0",
            })

        for child_joint in self.children.get(link_name, []):
            self._emit_body(
                body,
                child_joint.child,
                child_joint,
                static and self._joint_rigid(child_joint),
            )

    def _emit_joint(self, body: ET.Element, joint: Joint) -> None:
        attrs: dict[str, str] = {
            "name": self.joint_name(joint.name),
            "class": self.class_name,
            "pos": "0 0 0",
            "axis": vfmt(joint.axis),
        }
        if joint.type == "prismatic":
            attrs["type"] = "slide"

        if joint.type == "continuous" or joint.lower is None or joint.upper is None:
            attrs["limited"] = "false"
        else:
            lower, upper = joint.lower, joint.upper
            if lower > upper:
                self.warnings.append(f"关节 {joint.name}: lower > upper，已交换")
                lower, upper = upper, lower
            attrs["limited"] = "true"
            attrs["range"] = f"{fmt(lower)} {fmt(upper)}"

        if joint.effort > 0.0:
            attrs["actuatorfrcrange"] = f"-{fmt(joint.effort)} {fmt(joint.effort)}"

        ET.SubElement(body, "joint", attrs)

    def _emit_geoms(self, body: ET.Element, link: Link, static: bool) -> None:
        mode = self.collision_mode
        bit_attrs: dict[str, str] = {}
        if not static:
            if mode == "bitmask" and link.name in self.bits:
                contype, conaffinity = self.bits[link.name]
                bit_attrs = {"contype": str(contype), "conaffinity": str(conaffinity)}
            elif mode == "exclude" and link.collisions:
                bit_attrs = {"contype": "1", "conaffinity": "1"}

        visual_keys = [self._geom_key(g) for g in link.visuals]
        collision_keys = [self._geom_key(g) for g in link.collisions]
        merged = bool(visual_keys) and visual_keys == collision_keys
        material = self.link_materials.get(link.name, "link_mat")
        visual_materials = self.visual_materials.get(link.name, [])

        if not link.visuals:
            for geom in link.collisions:
                self._add_geom(body, geom, visible=True, collision=not static,
                               bit_attrs=bit_attrs, material=material)
            return
        if merged:
            # 视觉与碰撞几何一一对应：碰撞几何直接充当可见几何，颜色按对应 visual 取
            for index, geom in enumerate(link.collisions):
                mat = visual_materials[index] if index < len(visual_materials) else material
                self._add_geom(body, geom, visible=True, collision=not static,
                               bit_attrs=bit_attrs, material=mat)
            return

        for index, geom in enumerate(link.visuals):
            mat = visual_materials[index] if index < len(visual_materials) else material
            self._add_geom(body, geom, visible=True, collision=False,
                           bit_attrs={}, material=mat)
        for geom in link.collisions:
            self._add_geom(body, geom, visible=False, collision=not static,
                           bit_attrs=bit_attrs, material=material)

    @staticmethod
    def _geom_key(geom: Geom) -> tuple:
        return (geom.kind, geom.mesh, geom.size, geom.pos, geom.quat)

    def _add_geom(
        self,
        body: ET.Element,
        geom: Geom,
        visible: bool,
        collision: bool,
        bit_attrs: dict[str, str],
        material: str,
    ) -> None:
        attrs: dict[str, str] = {}
        if any(abs(v) > 1e-12 for v in geom.pos):
            attrs["pos"] = vfmt(geom.pos)
        if not quat_is_identity(geom.quat):
            attrs["quat"] = vfmt(geom.quat)

        if geom.kind == "mesh" and geom.mesh:
            asset_name, _, _ = self.resolver.resolve(geom.mesh, geom.scale)
            attrs["type"] = "mesh"
            attrs["mesh"] = asset_name
        else:
            attrs["type"] = geom.kind
            attrs["size"] = vfmt(geom.size)

        if visible:
            attrs["material"] = material
        else:
            attrs["group"] = "3"
            attrs["rgba"] = "0 0 0 0"

        if collision:
            attrs.update(bit_attrs)

        ET.SubElement(body, "geom", attrs)

    def _build_actuator(self, root: ET.Element) -> None:
        actuator = ET.SubElement(root, "actuator")
        actuator.append(ET.Comment(" 电机名必须是 <Robot name>_trq_ctrl<N>，与 robot_config.xml 一致 "))
        for group, joints in self.groups.items():
            for index, joint in enumerate(joints, start=1):
                limit = joint.effort if joint.effort > 0.0 else self.options.ctrl_limit
                ET.SubElement(actuator, "motor", {
                    "name": f"{group}_trq_ctrl{index}",
                    "joint": self.joint_name(joint.name),
                    "ctrllimited": "true",
                    "ctrlrange": f"-{fmt(limit)} {fmt(limit)}",
                })

    def _build_sensor(self, root: ET.Element) -> None:
        sensor = ET.SubElement(root, "sensor")
        for group, joints in self.groups.items():
            for index, joint in enumerate(joints, start=1):
                ET.SubElement(sensor, "jointpos", {
                    "name": f"{group}_joint{index}_pos",
                    "joint": self.joint_name(joint.name),
                })
        for group, joints in self.groups.items():
            for index, joint in enumerate(joints, start=1):
                ET.SubElement(sensor, "jointvel", {
                    "name": f"{group}_joint{index}_vel",
                    "joint": self.joint_name(joint.name),
                })

    # ---- 配套配置（scene / params）-----------------------------------------

    @staticmethod
    def _xml_tag(name: str) -> str:
        """模板名转合法 XML 元素名（首字符不能是数字）。"""
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "robot"
        return tag if re.match(r"[A-Za-z_]", tag) else f"_{tag}"

    @staticmethod
    def _cfg_value(joint: Joint, value: float) -> float:
        """URDF 值 → 配置单位（转动 deg，移动 m）。"""
        return value if joint.type == "prismatic" else math.degrees(value)

    def _joint_config(self, joint: Joint) -> dict[str, float | int]:
        """单个关节的默认配套配置值（均为配置单位：转动 deg、移动 m）。"""
        prismatic = joint.type == "prismatic"
        if joint.type == "continuous":
            lower, upper = -2.0 * math.pi, 2.0 * math.pi
        elif joint.lower is None or joint.upper is None or not (joint.lower < joint.upper):
            lower, upper = (-0.5, 0.5) if prismatic else (-math.pi, math.pi)
        else:
            lower, upper = joint.lower, joint.upper
        home = min(max(0.0, lower), upper)
        velocity = joint.velocity if joint.velocity > 0.0 else (
            0.05 if prismatic else math.radians(120.0))
        acc = 0.5 if prismatic else math.radians(300.0)
        return {
            "lower": self._cfg_value(joint, lower),
            "upper": self._cfg_value(joint, upper),
            "home": self._cfg_value(joint, home),
            "vel": self._cfg_value(joint, velocity),
            "acc": self._cfg_value(joint, acc),
            "joint_type": 1 if prismatic else 0,
        }

    @staticmethod
    def _num_list(values) -> str:
        return ", ".join(fmt(v) for v in values)

    def _build_scene_xml(self) -> ET.Element:
        """默认 <Scene> 场景：每个 actuator 分组一台 <Robot>；有 mimic 时把最后一关节当夹爪。"""
        if not self.groups:
            raise ValueError("没有可动关节，无法生成 scene/params 配置")
        mimic_masters = {m.mimic[0] for m in self.mimics if m.mimic is not None}
        scene = ET.Element("Scene", {"name": next(iter(self.groups))})
        scene.append(ET.Comment(
            " 由 urdf2mjcf 生成：根节点 <Scene> 由 robot_config.xml 的 <Scene file=\"...\"/> 引用 "))
        scene.append(ET.Comment(
            " <Robot name> 必须与 MJCF actuator 前缀一致；HomePositions/TCP/EndEffector 按需调整 "))
        ET.SubElement(scene, "ModelPath").text = f"./{self.out_path.name}"
        ET.SubElement(scene, "RobotParameters",
                      {"file": f"./{self.out_path.stem}.params.xml"})
        if not self.prefix:
            try:
                urdf_rel = Path(os.path.relpath(self.urdf_path, self.out_path.parent)).as_posix()
            except ValueError:      # Windows: URDF 与输出不在同一盘符，退回绝对路径
                urdf_rel = self.urdf_path.as_posix()
            if not Path(urdf_rel).is_absolute() and not urdf_rel.startswith(("./", "../")):
                urdf_rel = f"./{urdf_rel}"
            ET.SubElement(scene, "URDF").text = urdf_rel

        for robot_id, (group, joints) in enumerate(self.groups.items()):
            robot = ET.SubElement(scene, "Robot", {"name": group, "id": str(robot_id)})
            cfgs = [self._joint_config(j) for j in joints]
            has_ee = len(joints) >= 2 and joints[-1].name in mimic_masters
            arm_cfgs = cfgs[:-1] if has_ee else cfgs

            ET.SubElement(robot, "HomePositions").text = self._num_list(c["home"] for c in arm_cfgs)
            ET.SubElement(robot, "JointNumber").text = str(len(joints))
            if has_ee:
                robot.append(ET.Comment(" ArmDof/EndEffector 由 mimic 关节推断；若末端不是夹爪请调整 "))
                ET.SubElement(robot, "ArmDof").text = str(len(joints) - 1)
            ET.SubElement(robot, "RobotType").text = self._xml_tag(group)
            ET.SubElement(robot, "MotionType").text = "PID"
            ET.SubElement(robot, "ControlMode").text = "KINEMATIC"
            ET.SubElement(robot, "Kinematics").text = "mujoco" if self.prefix else "pinocchio"

            if has_ee:
                ee = joints[-1]
                ee_cfg = cfgs[-1]
                ET.SubElement(robot, "EefBody").text = self.body_name(ee.parent)
                ee_elem = ET.SubElement(robot, "EndEffector",
                                        {"name": f"{group}_gripper", "type": "gripper"})
                ET.SubElement(ee_elem, "Dof").text = "1"
                ET.SubElement(ee_elem, "JointNames").text = self.joint_name(ee.name)
                ET.SubElement(ee_elem, "HomePosition").text = fmt(ee_cfg["lower"])
                presets = ET.SubElement(ee_elem, "Presets")
                ET.SubElement(presets, "Preset", {"name": "open"}).text = fmt(ee_cfg["upper"])
                ET.SubElement(presets, "Preset", {"name": "close"}).text = fmt(ee_cfg["lower"])

            tcp = ET.SubElement(robot, "TCP")
            ET.SubElement(tcp, "Position").text = "0.0, 0.0, 0.0"
            ET.SubElement(tcp, "euler").text = "0.0, 0.0, 0.0"
        return scene

    def _build_params_xml(self) -> ET.Element:
        """默认参数库：限位/关节类型取自 URDF，速度缺省 120 deg/s、加速度缺省 300 deg/s²。"""
        root = ET.Element("RobotParameters")
        root.append(ET.Comment(
            " 由 urdf2mjcf 生成：限位/关节类型取自 URDF；速度缺省 120 deg/s、加速度缺省 300 deg/s² "))
        root.append(ET.Comment(
            " PID/LADRC 为通用初值需整定；模板名 = <RobotType>，跨参数文件必须全局唯一 "))
        for group, joints in self.groups.items():
            tpl = ET.SubElement(root, self._xml_tag(group))
            cfgs = [self._joint_config(j) for j in joints]
            ET.SubElement(tpl, "UpperBound").text = self._num_list(c["upper"] for c in cfgs)
            ET.SubElement(tpl, "LowerBound").text = self._num_list(c["lower"] for c in cfgs)
            ET.SubElement(tpl, "VelBound").text = self._num_list(c["vel"] for c in cfgs)
            ET.SubElement(tpl, "AccBound").text = self._num_list(c["acc"] for c in cfgs)
            ET.SubElement(tpl, "JointType").text = ",".join(str(c["joint_type"]) for c in cfgs)
            pid = ET.SubElement(tpl, "PID")
            for _ in joints:
                ET.SubElement(pid, "Joint", {
                    "pospid": "80.0, 0.00, 20.0",
                    "velpid": "150.0, 0.001, 0.0",
                    "accpid": "0.0, 0.00, 0.0",
                })
            ladrc = ET.SubElement(tpl, "LADRC")
            for _ in joints:
                ET.SubElement(ladrc, "Joint", {"OmegaO": "30.0", "OmegaC": "8.0", "B0": "1.0"})
        return root

    def _config_payloads(self) -> tuple[dict[str, str], list[tuple[Path, bytes]]]:
        """生成 scene/params 的序列化结果（先全部序列化，成功后再落盘）。"""
        scene_path = self.out_path.with_name(f"{self.out_path.stem}.scene.xml")
        params_path = self.out_path.with_name(f"{self.out_path.stem}.params.xml")
        files = {"scene": str(scene_path), "params": str(params_path)}
        payloads: list[tuple[Path, bytes]] = []
        for elem, path in ((self._build_scene_xml(), scene_path),
                           (self._build_params_xml(), params_path)):
            ET.indent(elem, space="  ")
            payloads.append((path, ET.tostring(elem, encoding="utf-8", xml_declaration=True) + b"\n"))
        return files, payloads

    # ---- 入口 -------------------------------------------------------------

    def run(self, verbose: bool = True) -> dict[str, object]:
        self.parse()
        self.layout()
        root = self.build_xml()
        ET.indent(root, space="  ")
        data = ET.tostring(root, encoding="utf-8", xml_declaration=True)

        # 配套配置先全部序列化，成功后再与 MJCF 一起落盘，避免生成一半。
        config_files: dict[str, str] = {}
        config_payloads: list[tuple[Path, bytes]] = []
        if self.options.emit_config:
            config_files, config_payloads = self._config_payloads()

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_bytes(data + b"\n")
        for path, payload in config_payloads:
            path.write_bytes(payload)

        result: dict[str, object] = {
            "output": str(self.out_path),
            "model": self.model_name,
            "links": len(self.links),
            "active": len(self.active),
            "mimic": len(self.mimics),
            "actuators": sum(len(v) for v in self.groups.values()),
            "meshes": len(self.resolver.mesh_elements),
            "collision": (
                f"custom-{self.collision_mode}"
                if self.collision_is_custom
                else self.collision_mode
            ),
            "prefixes": list(self.groups),
            "warnings": list(self.warnings),
        }
        result.update(config_files)

        if verbose:
            try:
                shown = self.out_path.relative_to(ROOT)
            except ValueError:
                shown = self.out_path
            print(f"created: {shown}")
            print(
                f"  links={result['links']}  active={result['active']}  "
                f"mimic={result['mimic']}  actuators={result['actuators']}  "
                f"meshes={result['meshes']}  collision={result['collision']}"
            )
            print("  actuator prefixes: " + ", ".join(self.groups))
            if config_files:
                for label in ("scene", "params"):
                    try:
                        path = Path(config_files[label]).relative_to(ROOT)
                    except ValueError:
                        path = config_files[label]
                    print(f"created: {path}")
                print('  next: robot_config.xml 加 <Scene name="..." file="..."/> 索引（参数库已写入 scene）')
            else:
                print('  next: robot_config.xml 的 <Robot name="..."> 必须与上述前缀一致')
            for warning in self.warnings:
                print(f"warning: {warning}")
        return result


def inspect_urdf(urdf_path: Path) -> dict[str, object]:
    """读取 URDF 概要（不写文件），供 GUI 展示。"""
    options = ConvertOptions()
    converter = Converter(Path(urdf_path), Path(urdf_path).with_suffix(".xml"), options)
    converter.parse()
    converter.layout()
    meshes = {
        geom.mesh
        for link in converter.links.values()
        for geom in link.visuals + link.collisions
        if geom.kind == "mesh" and geom.mesh
    }
    return {
        "model": converter.model_name,
        "links": len(converter.links),
        "link_names": list(converter.links),
        "link_urdf_colors": {
            name: next((g.rgba for g in link.visuals if g.rgba is not None), None)
            for name, link in converter.links.items()
        },
        "active": len(converter.active),
        "mimic": len(converter.mimics),
        "meshes": len(meshes),
        "collision": converter.collision_mode,
        "collidable": list(converter.collidable),
        "adjacent_pairs": sorted(converter.adjacent_pairs),
        "auto_ground_z": converter.estimate_ground_z(),
        "warnings": list(converter.warnings),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="URDF → 项目风格 MuJoCo XML 脚手架生成器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python tools/urdf2mjcf.py model/UR5e/UR5e.urdf -o model/UR5e/ur5e.xml --prefix UR5e\n"
            "  python tools/urdf2mjcf.py model/YC200/complete_lc.urdf -o build/complete_lc_gen.xml\n"
            "  python tools/urdf2mjcf.py robot.urdf --collision exclude --ground-z -1.2"
        ),
    )
    parser.add_argument("urdf", help="输入 URDF 文件")
    parser.add_argument("-o", "--output", help="输出 XML（缺省与 URDF 同名 .xml）")
    parser.add_argument("--name", help="mjModel 名（缺省取 URDF <robot name>）")
    parser.add_argument("--prefix", help="body/joint 名前缀（如 UR5e；使用 Pinocchio 时不要加）")
    parser.add_argument("--actuator-prefix", help="强制所有 actuator/sensor 用同一个前缀")
    parser.add_argument("--damping", type=float, default=5.0, help="关节阻尼（缺省 5）")
    parser.add_argument("--armature", type=float, default=0.01, help="关节电枢惯量（缺省 0.01）")
    parser.add_argument("--ctrl-limit", type=float, default=100.0,
                        help="URDF effort<=0 时的电机力矩上限（缺省 100）")
    parser.add_argument("--eef-offset", type=float, default=0.05,
                        help="末端 site 沿 body z 的偏移（缺省 0.05 m）")
    parser.add_argument("--ground-z", type=float,
                        help="地面高度（缺省按基座网格最低点自动估算）")
    parser.add_argument("--collision", choices=("auto", "bitmask", "exclude", "off"),
                        default="auto", help="碰撞过滤方式（缺省 auto）")
    parser.add_argument("--color-mode", choices=("urdf", "uniform", "role", "per_link"),
                        default="urdf",
                        help="连杆颜色来源（缺省 urdf；per_link 需由 GUI 指定各连杆颜色）")
    parser.add_argument("--link-color",
                        help="统一/兜底连杆颜色（HEX，缺省 #BFBFC7）")
    parser.add_argument("--force", action="store_true", help="输出已存在时覆盖")
    parser.add_argument("--no-camera", action="store_true",
                        help="不生成固定视角相机 fixed_view（默认生成）")
    parser.add_argument("--camera-pos", default="1.5 -1.5 1.0",
                        help="固定相机位置 x y z（缺省 1.5 -1.5 1.0）")
    parser.add_argument("--camera-fovy", type=float, default=45.0,
                        help="固定相机垂直视场角（缺省 45）")
    parser.add_argument("--emit-config", action="store_true",
                        help="同时生成默认的 <output>.scene.xml 与 <output>.params.xml 配套配置")
    return parser.parse_args(argv)


def parse_hex_color(text: str) -> tuple[float, float, float, float]:
    raw = text.strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(c * 2 for c in raw)
    if len(raw) != 6:
        raise ValueError(f"颜色必须是 #RRGGBB 或 #RGB：'{text}'")
    try:
        rgb = [int(raw[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    except ValueError as exc:
        raise ValueError(f"颜色必须是 #RRGGBB 或 #RGB：'{text}'") from exc
    return rgb[0], rgb[1], rgb[2], 1.0


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    urdf_path = Path(args.urdf).expanduser().resolve()
    if not urdf_path.is_file():
        print(f"error: 找不到 URDF: {args.urdf}", file=sys.stderr)
        return 2
    if args.ctrl_limit <= 0.0:
        print("error: --ctrl-limit 必须为正数", file=sys.stderr)
        return 2
    try:
        link_color = (
            parse_hex_color(args.link_color) if args.link_color else DEFAULT_LINK_COLOR
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        camera_pos = parse_vec(args.camera_pos, 3)
    except ValueError as exc:
        print(f"error: --camera-pos 需要 3 个数值: {exc}", file=sys.stderr)
        return 2

    out_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else urdf_path.with_suffix(".xml")
    )
    if out_path.exists() and not args.force:
        print(f"error: 输出已存在: {out_path}（加 --force 覆盖）", file=sys.stderr)
        return 1

    options = ConvertOptions(
        name=args.name,
        prefix=args.prefix or "",
        actuator_prefix=args.actuator_prefix,
        damping=args.damping,
        armature=args.armature,
        ctrl_limit=args.ctrl_limit,
        eef_offset=args.eef_offset,
        ground_z=args.ground_z,
        collision=args.collision,
        emit_config=args.emit_config,
        color_mode=args.color_mode,
        link_color=link_color,
        camera=not args.no_camera,
        camera_pos=vfmt(camera_pos),
        camera_fovy=args.camera_fovy,
        force=args.force,
    )
    try:
        Converter(urdf_path, out_path, options).run()
    except (ET.ParseError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

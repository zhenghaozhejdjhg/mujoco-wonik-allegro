#!/usr/bin/env python3
"""将 ASCII STL 转换为二进制 STL。

MuJoCo 的 STL 解码器只支持二进制 STL，而部分 URDF 网格可能是 ASCII 格式。
用法：
    python tools/ascii2binary_stl.py <文件或目录> [...]
"""
import os
import struct
import sys


def is_binary_stl(path: str) -> bool:
    """通过文件头判断是否为二进制 STL。

    二进制 STL 前 80 字节为任意注释，随后 4 字节为三角形数量，
    且文件长度应满足 84 + 50 * n。
    """
    size = os.path.getsize(path)
    if size < 84:
        return False
    with open(path, "rb") as f:
        head = f.read(84)
    # 常见二进制 STL 头部标识
    if head[:6] in (b"STLB A", b"solid "):
        # "solid " 也可能出现在 ASCII 里，进一步用长度校验
        pass
    n = struct.unpack("<I", head[80:84])[0]
    return size == 84 + 50 * n


def read_ascii_stl(path: str):
    """解析 ASCII STL，返回 [(normal, v0, v1, v2), ...]。"""
    tris = []
    normal = (0.0, 0.0, 0.0)
    verts = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            tag = parts[0].lower()
            if tag == "facet":
                # facet normal nx ny nz
                normal = tuple(float(x) for x in parts[-3:])
                verts = []
            elif tag == "vertex":
                verts.append(tuple(float(x) for x in parts[1:4]))
            elif tag == "endfacet":
                if len(verts) == 3:
                    tris.append((normal, verts[0], verts[1], verts[2]))
                verts = []
    return tris


def write_binary_stl(path: str, tris, header: bytes = b"binary STL converted") -> None:
    header = header[:80].ljust(80, b" ")
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        for n, a, b, c in tris:
            f.write(struct.pack("<3f", *n))
            f.write(struct.pack("<3f", *a))
            f.write(struct.pack("<3f", *b))
            f.write(struct.pack("<3f", *c))
            f.write(struct.pack("<H", 0))


def convert(path: str) -> bool:
    if is_binary_stl(path):
        return False
    tris = read_ascii_stl(path)
    if not tris:
        print(f"  [跳过] {path}: 未解析到三角形")
        return False
    write_binary_stl(path, tris)
    print(f"  [转换] {os.path.basename(path)}: {len(tris)} 三角形 -> 二进制")
    return True


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    targets = []
    for arg in argv[1:]:
        if os.path.isdir(arg):
            targets += [
                os.path.join(arg, f)
                for f in sorted(os.listdir(arg))
                if f.lower().endswith(".stl")
            ]
        else:
            targets.append(arg)

    converted = 0
    for p in targets:
        if not os.path.isfile(p):
            print(f"  [错误] 文件不存在: {p}")
            continue
        try:
            if convert(p):
                converted += 1
        except Exception as e:  # noqa: BLE001
            print(f"  [失败] {p}: {e}")
    print(f"\n共转换 {converted} 个文件。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

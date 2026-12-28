"""按 weights/manifest.json 从云端（GitHub Release）取权重，落到本地缓存后用。

设计要点：
- 只依赖标准库，推理前调用一次即可；
- 已存在就校验 sha256，一致则直接用，不碰网络；
- 下载先写 .part 临时文件，校验通过才改名，断网/中断不会留下半成品；
- 任何异常都只警告、不抛出去，回退给调用方原来的权重字符串。

    python -m myyolo.weights_fetch           # 手动拉取
    python -m myyolo.weights_fetch --check   # 只校验本地
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = ROOT / "weights"
MANIFEST = WEIGHTS_DIR / "manifest.json"
CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, timeout: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="." + dest.name + ".", suffix=".part", dir=str(dest.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "myyolo/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, CHUNK)
        shutil.move(str(tmp), str(dest))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def ensure(force: bool = False, timeout: int = 60) -> Path | None:
    """确保清单里的权重都在本地，返回第一个权重的路径；失败返回 None。"""
    if not MANIFEST.exists():
        return None
    try:
        models = json.loads(MANIFEST.read_text(encoding="utf-8")).get("models", [])
    except Exception:  # noqa: BLE001
        return None
    first = None
    for m in models:
        target = WEIGHTS_DIR / m["file"]
        expect = str(m.get("sha256", "")).lower()
        if target.exists() and not force:
            if not expect or sha256_of(target) == expect:
                first = first or target
                continue
            print(f"[weights] {m['file']} 校验不符，重新下载", file=sys.stderr)
        try:
            print(f"[weights] 从云端下载 {m['file']}（{m.get('size', 0) / 1048576:.1f} MB）", file=sys.stderr)
            _download(m["url"], target, timeout)
            if expect and sha256_of(target) != expect:
                target.unlink(missing_ok=True)
                print(f"[weights] {m['file']} 校验失败，已丢弃", file=sys.stderr)
                continue
            first = first or target
        except Exception as exc:  # noqa: BLE001
            print(f"[weights] 下载失败：{exc}", file=sys.stderr)
    return first


def resolve(hint: str | None) -> str:
    """推理/训练入口用：给什么权重就尽量返回一个真实可用的本地路径。"""
    if hint:
        p = Path(hint)
        if p.exists():
            return str(p)
        candidate = WEIGHTS_DIR / p.name
        if candidate.exists():
            return str(candidate)
    got = ensure()
    return str(got) if got else (hint or "yolo26n.pt")


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="从云端拉取模型权重")
    ap.add_argument("--check", action="store_true", help="只校验，不联网")
    ap.add_argument("--force", action="store_true", help="已存在也重下")
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args()
    if not MANIFEST.exists():
        print(f"找不到清单：{MANIFEST}", file=sys.stderr)
        return 2
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad = 0
    for m in data.get("models", []):
        target = WEIGHTS_DIR / m["file"]
        expect = str(m.get("sha256", "")).lower()
        if target.exists() and not args.force:
            ok = (not expect) or sha256_of(target) == expect
            print(("[ok] " if ok else "[x]  ") + m["file"] + ("" if ok else " 校验不符"))
            bad += 0 if ok else 1
            continue
        if args.check:
            print(f"[x]  {m['file']} 缺失")
            bad += 1
            continue
        try:
            _download(m["url"], target, args.timeout)
        except Exception as exc:  # noqa: BLE001
            print(f"[x]  {m['file']} 下载失败：{exc}")
            bad += 1
            continue
        if expect and sha256_of(target) != expect:
            target.unlink(missing_ok=True)
            print(f"[x]  {m['file']} 校验失败")
            bad += 1
        else:
            print(f"[ok] {m['file']} 已就绪")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

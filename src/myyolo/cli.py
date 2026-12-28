"""myyolo 命令行：一台机器上跑 YOLO 的全部常用动作。

    python -m myyolo check                     看环境（torch / CUDA / 显存）
    python -m myyolo train   --data xx.yaml    训练
    python -m myyolo val     --data xx.yaml    验证（mAP）
    python -m myyolo predict --source a.jpg    推理出图 / 出视频
    python -m myyolo bench   --source a.mp4    测单帧耗时 p50 / p95
    python -m myyolo export  --format onnx     导出部署格式
    python -m myyolo demo    --source a.mp4    开窗实时看检测效果
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "weights"
OUTPUTS = ROOT / "outputs"
RUNS = ROOT / "runs"


def _default_weights() -> str:
    """优先用本地权重；本地没有就按 weights/manifest.json 从云端拉，最后才退回官方预训练模型。"""
    for name in ("yanyun-warn-best.pt", "demo-best.pt"):
        p = WEIGHTS / name
        if p.exists():
            return str(p)
    try:
        from .weights_fetch import ensure

        got = ensure()
        if got is not None:
            return str(got)
    except Exception:  # noqa: BLE001
        pass
    return "yolo26n.pt"


# ---------------------------------------------------------------- check
def cmd_check(args) -> int:
    rows = []
    rows.append(("python", sys.version.split()[0]))
    try:
        import ultralytics
        rows.append(("ultralytics", ultralytics.__version__))
    except Exception as exc:  # noqa: BLE001
        rows.append(("ultralytics", f"导入失败：{exc}"))

    try:
        import torch
        rows.append(("torch", torch.__version__))
        usable = torch.cuda.is_available()
        rows.append(("cuda", "可用" if usable else "不可用（会走 CPU，慢很多）"))
        if usable:
            rows.append(("gpu", torch.cuda.get_device_name(0)))
            try:
                free, total = torch.cuda.mem_get_info(0)
                rows.append(("显存", f"共 {total / 2**30:.1f} GB / 空闲 {free / 2**30:.1f} GB"))
            except Exception:
                pass
    except Exception as exc:  # noqa: BLE001
        rows.append(("torch", f"导入失败：{exc}"))

    rows.append(("权重目录", str(WEIGHTS)))
    for name in sorted(WEIGHTS.glob("*.pt")):
        rows.append(("  · 权重", f"{name.name}（{name.stat().st_size / 2**20:.1f} MB）"))

    width = max(len(k) for k, _ in rows) + 2
    for k, v in rows:
        print(f"{k:<{width}}{v}")
    return 0


# ---------------------------------------------------------------- train
def cmd_train(args) -> int:
    from ultralytics import YOLO

    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f"找不到数据集配置：{data}")

    model = YOLO(args.model)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=str(RUNS),
        name=args.name,
        exist_ok=True,
        cache=args.cache,
    )
    best = RUNS / args.name / "weights" / "best.pt"
    if best.exists():
        dest = WEIGHTS / f"{args.name}-best.pt"
        dest.write_bytes(best.read_bytes())
        print(f"最佳权重已复制到 → {dest}")
    return 0


# ---------------------------------------------------------------- val
def cmd_val(args) -> int:
    from ultralytics import YOLO

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        verbose=False,
    )
    try:
        print(f"mAP50      {metrics.box.map50:.4f}")
        print(f"mAP50-95   {metrics.box.map:.4f}")
    except Exception:
        print(metrics)
    return 0


# ---------------------------------------------------------------- predict
def cmd_predict(args) -> int:
    from ultralytics import YOLO

    model = YOLO(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project=str(out_dir),
        name=args.name,
        exist_ok=True,
        verbose=False,
    )
    results = list(results or [])
    boxes = sum(len(r.boxes) for r in results if r.boxes is not None)
    print(f"处理 {len(results)} 个输入｜检测框 {boxes} 个｜输出 → {out_dir / args.name}")
    return 0


# ---------------------------------------------------------------- bench
def cmd_bench(args) -> int:
    import cv2
    from ultralytics import YOLO

    path = Path(args.source)
    if not path.exists():
        raise SystemExit(f"找不到输入：{path}")

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit("视频打不开，换一个 mp4 试试")

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("视频读不到帧")
    # 预热一次，别把首帧的初始化开销算进统计
    model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)

    costs = []
    boxes = 0
    while len(costs) < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)
        costs.append((time.perf_counter() - t0) * 1000.0)
        if res and res[0].boxes is not None:
            boxes += len(res[0].boxes)
    cap.release()

    if not costs:
        raise SystemExit("没有采集到有效帧")

    costs_sorted = sorted(costs)
    p50 = statistics.median(costs_sorted)
    p95 = costs_sorted[min(len(costs_sorted) - 1, int(len(costs_sorted) * 0.95))]
    print(f"帧数 {len(costs)}｜单帧推理 p50 {p50:.2f} ms｜p95 {p95:.2f} ms｜累计检测框 {boxes}")
    print(f"理论上限 {1000.0 / p50:.1f} fps（不含抓屏与后处理开销）")
    return 0


# ---------------------------------------------------------------- export
def cmd_export(args) -> int:
    from ultralytics import YOLO

    model = YOLO(args.weights)
    out = model.export(format=args.format, imgsz=args.imgsz, opset=args.opset)
    print(f"导出完成 → {out}")
    return 0


# ---------------------------------------------------------------- windows
def cmd_windows(args) -> int:
    from . import win as winmod

    items = winmod.enum_windows()
    if not items:
        print("没找到可用窗口（可能都最小化了）")
        return 1

    print(f"{'序号':<5}{'进程':<22}{'尺寸':<13}标题")
    for i, it in enumerate(items, 1):
        size = f"{it['width']}x{it['height']}"
        print(f"{i:<7}{it['proc'][:20]:<22}{size:<13}{it['title'][:58]}")
    print(f"\n共 {len(items)} 个窗口。识别某个窗口： yolo.ps1 demo --window <序号或关键词>")
    return 0


# ---------------------------------------------------------------- demo
def cmd_demo(args) -> int:
    """开窗实时看检测：--source screen 盯全屏，--window 只抓一个窗口。"""
    import cv2
    import numpy as np
    from ultralytics import YOLO
    from . import win as winmod

    model = YOLO(args.weights)

    src_text = str(args.source).strip().lower()
    use_screen = src_text in ("screen", "s")
    target_hwnd = None
    cap = None
    sct = None
    monitor = None

    if args.window or args.pick:
        items = winmod.enum_windows()
        if not items:
            raise SystemExit("没有可用窗口（都最小化了？）")
        if args.window:
            chosen = winmod.pick(items, args.window)
        else:
            for i, it in enumerate(items, 1):
                print(f"{i:>3}. [{it['proc']:<18}] {it['width']}x{it['height']:<6} {it['title'][:52]}")
            raw = input("输入要识别的窗口序号：").strip()
            chosen = winmod.pick(items, raw)
        target_hwnd = chosen["hwnd"]
        print(f"识别窗口 → [{chosen['proc']}] {chosen['title']}（{chosen['width']}x{chosen['height']}）")
        print("窗口别被别的窗口遮住，抓到的是屏幕上那块像素｜按 ESC 退出")
        import mss
        sct = mss.mss()
    elif use_screen:
        import mss
        sct = mss.mss()
        monitor = sct.monitors[1]
        print(f"抓屏区域 {monitor['width']}x{monitor['height']}｜按 ESC 退出窗口")
    else:
        cap = cv2.VideoCapture(int(args.source) if str(args.source).isdigit() else args.source)
        if not cap.isOpened():
            raise SystemExit("输入打不开")
        print("按 ESC 退出窗口")

    t_start = time.perf_counter()
    last = t_start
    fps = 0.0
    try:
        while True:
            if target_hwnd is not None:
                left, top, width, height = winmod.window_rect(target_hwnd)
                if width < 40 or height < 40 or left < -20000:
                    time.sleep(0.03)
                    continue
                frame = np.asarray(
                    sct.grab({"left": left, "top": top, "width": width, "height": height})
                )[:, :, :3].copy()
                ok = True
            elif use_screen:
                frame = np.asarray(sct.grab(monitor))[:, :, :3].copy()
                ok = True
            else:
                ok, frame = cap.read()
            if not ok:
                break

            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)
            if res:
                frame = res[0].plot()

            now = time.perf_counter()
            fps = fps * 0.9 + (1.0 / max(1e-6, now - last)) * 0.1
            last = now
            cv2.putText(frame, f"myyolo {fps:.1f} fps", (14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2, cv2.LINE_AA)
            cv2.imshow("myyolo", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            if args.seconds and now - t_start >= args.seconds:
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    print(f"结束，用时 {time.perf_counter() - t_start:.1f}s")
    return 0


# ---------------------------------------------------------------- gui
def cmd_gui(args) -> int:
    """桌面窗口版：下拉选窗口，实时看检测结果。"""
    from .gui import run

    return run(
        preset_window=args.window,
        autoclose=args.autoclose,
        weights=args.weights,
        autostart=args.autostart,
        fps=args.fps,
    )


# ---------------------------------------------------------------- main
def _ensure_streams() -> None:
    """pythonw 启动时没有 stdout/stderr，很多库 print 一句就崩，这里兜底。"""
    import os

    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    _ensure_streams()
    ap = argparse.ArgumentParser(prog="myyolo", description="独立 YOLO 工作台")
    ap.add_argument("-v", "--version", action="version", version="myyolo 0.1.0")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="看环境和显卡")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("train", help="训练")
    p.add_argument("--data", default="datasets/my/data.yaml")
    p.add_argument("--model", default=str(WEIGHTS / "yolo26n.pt") if (WEIGHTS / "yolo26n.pt").exists() else "yolo26n.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--name", default="exp")
    p.add_argument("--cache", action="store_true", help="小数据集可加，加速但吃内存")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("val", help="验证集打分")
    p.add_argument("--weights", default=_default_weights())
    p.add_argument("--data", default="datasets/my/data.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.set_defaults(func=cmd_val)

    p = sub.add_parser("predict", help="出图 / 出视频")
    p.add_argument("--source", required=True, help="图片、文件夹、视频路径")
    p.add_argument("--weights", default=_default_weights())
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default=str(OUTPUTS))
    p.add_argument("--name", default="pred")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("bench", help="测单帧耗时")
    p.add_argument("--source", default="")
    p.add_argument("--weights", default=_default_weights())
    p.add_argument("--frames", type=int, default=90)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--device", default="0")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("export", help="导出 onnx / engine 等")
    p.add_argument("--weights", default=_default_weights())
    p.add_argument("--format", default="onnx")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=12)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("windows", help="列出可识别的窗口")
    p.set_defaults(func=cmd_windows)

    p = sub.add_parser("demo", help="开窗实时看效果")
    p.add_argument("--source", default="0", help="0 摄像头；screen 全屏；也可以给视频路径")
    p.add_argument("--window", default="", help="只识别某个窗口：序号或标题/进程关键词")
    p.add_argument("--pick", action="store_true", help="先列出窗口，交互选一个再开始")
    p.add_argument("--weights", default=_default_weights())
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--device", default="0")
    p.add_argument("--seconds", type=float, default=0)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("gui", help="桌面窗口版，下拉选窗口看实时检测")
    p.add_argument("--window", default="", help="启动时预选窗口：标题或进程名关键词")
    p.add_argument("--weights", default="", help="不给就用上次记住的权重")
    p.add_argument("--autostart", action="store_true", help="开窗后自动点开始")
    p.add_argument("--fps", type=int, default=0, help="目标帧率：0 不限制，60/30/20/15 限速")
    p.add_argument("--autoclose", type=float, default=0, help="多少秒后自动关闭（自测用）")
    p.set_defaults(func=cmd_gui)

    args = ap.parse_args(argv)
    if args.func is cmd_bench and not args.source:
        raise SystemExit("bench 需要 --source 指定一个视频")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

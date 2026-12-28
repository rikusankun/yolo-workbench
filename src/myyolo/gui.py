"""myyolo 桌面版：选一个窗口（或摄像头 / 视频 / 全屏），实时看它识别出了什么。

启动：  .\\yolo.ps1 gui
        .\\yolo.ps1 gui --window 传统模式

界面：上一行选「看哪里」，下一行调「怎么看」，中间是带框的实时画面，底部是 fps 与耗时。
"""

from __future__ import annotations

import sys
import json
import time
from pathlib import Path

from PySide6.QtCore import Qt, QPoint, QRect, QThread, QTimer, Signal
from PySide6.QtGui import QFont, QImage, QPixmap, QPainter, QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "weights"
OUTPUTS = ROOT / "outputs"
CONFIG = ROOT / "config.json"
INBOX = ROOT / "datasets" / "inbox"

SOURCES = ["窗口（进程）", "全屏", "摄像头", "视频文件"]

# 识别区域：只检测画面里的一块，省算力也少误检（Aimmy 里叫 FOV）
ROIS = [
    ("整个画面", (0.0, 0.0, 1.0, 1.0)),
    ("中间 60%", (0.2, 0.2, 0.8, 0.8)),
    ("中间 40%", (0.3, 0.3, 0.7, 0.7)),
    ("下半屏", (0.0, 0.45, 1.0, 1.0)),
    ("自定义…", None),
]


def _fmt_window(it: dict) -> str:
    return f"[{it['proc'] or '?'}] {it['title'][:40]}  {it['width']}x{it['height']}"


class RegionPicker(QWidget):
    """全屏半透明罩子，拖一个矩形出来当识别区域。"""

    picked = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setWindowState(Qt.WindowState.WindowFullScreen)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._start: QPoint | None = None
        self._end: QPoint | None = None
        self._geo = QApplication.primaryScreen().geometry()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 110))
        if self._start and self._end:
            r = QRect(self._start, self._end).normalized()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            p.fillRect(r, Qt.GlobalColor.transparent)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            p.setPen(QColor(120, 220, 255))
            p.drawRect(r)
            p.drawText(r.topLeft() + QPoint(6, -8), f"{r.width()} x {r.height()}")
        else:
            p.setPen(QColor(230, 230, 230))
            p.drawText(40, 60, "按住鼠标拖一个框，只识别框里的内容（Esc 退出）")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._start = event.position().toPoint()
        self._end = self._start
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._start is not None:
            self._end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._start and self._end:
            r = QRect(self._start, self._end).normalized()
            if r.width() > 40 and r.height() > 40:
                g = self._geo
                self.picked.emit(
                    (
                        max(0.0, (r.left() - g.left()) / g.width()),
                        max(0.0, (r.top() - g.top()) / g.height()),
                        min(1.0, (r.right() - g.left()) / g.width()),
                        min(1.0, (r.bottom() - g.top()) / g.height()),
                    )
                )
        self.close()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.close()



class Worker(QThread):
    """在后台线程里抓帧 + 推理，绝不卡界面。"""

    ready = Signal(QImage, float, int, float, float)  # 画面, fps, 框数, 抓屏毫秒, 推理毫秒
    details = Signal(list)  # [(类别, 置信度, x1, y1, x2, y2), ...]
    failed = Signal(str)
    info = Signal(str)

    def __init__(self, cfg: dict, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self._stop = False
        self.target_fps = float(cfg.get("target_fps") or 0)
        self._last_save = 0.0

    def stop(self) -> None:
        self._stop = True

    def info_line(self, msg: str) -> None:
        self.info.emit(msg)

    def _save_sample(self, r) -> None:
        """边跑边攒训练样本：存未画框的原图 + YOLO 格式的粗标注（每秒最多一张）。"""
        now = time.perf_counter()
        if now - self._last_save < 1.0:
            return
        self._last_save = now
        try:
            import cv2

            img = getattr(r, "orig_img", None)
            if img is None:
                return
            (INBOX / "images").mkdir(parents=True, exist_ok=True)
            (INBOX / "labels").mkdir(parents=True, exist_ok=True)
            stem = time.strftime("s_%Y%m%d_%H%M%S_") + f"{int(now * 1000) % 1000:03d}"
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                return
            (INBOX / "images" / f"{stem}.jpg").write_bytes(buf.tobytes())
            lines = []
            for b in r.boxes:
                x, y, w, h = [float(v) for v in b.xywhn[0].tolist()]
                lines.append(f"{int(b.cls[0])} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            (INBOX / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def run(self) -> None:  # noqa: C901
        import numpy as np

        try:
            from ultralytics import YOLO

            self.info.emit("正在加载模型…")
            from .weights_fetch import resolve as _resolve_weights

            model = YOLO(_resolve_weights(str(self.cfg["weights"])))
            names = getattr(model, "names", {}) or {}
            if names:
                self.info.emit("模型类别：" + "、".join(str(v) for v in list(names.values())[:6]))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"模型加载失败：{exc}")
            return

        kind = self.cfg["kind"]
        cap = None
        sct = None
        monitor = None
        cam = None
        sw = sh = 0

        try:
            if kind in ("window", "screen"):
                engine = self.cfg.get("engine", "auto")
                if engine in ("auto", "dxgi"):
                    try:
                        import bettercam as _cap  # type: ignore

                        cam = _cap.create(output_idx=0, output_color="BGR")
                        sw, sh = cam.width, cam.height
                        self.info.emit(f"抓屏引擎：BetterCam {sw}x{sh}（高速）")
                    except Exception:  # noqa: BLE001
                        try:
                            import dxcam as _cap2  # type: ignore

                            cam = _cap2.create(output_idx=0, output_color="BGR")
                            sw, sh = cam.width, cam.height
                            self.info.emit(f"抓屏引擎：DXGI {sw}x{sh}（高速）")
                        except Exception as exc:  # noqa: BLE001
                            cam = None
                            self.info.emit(f"高速抓屏不可用（{exc}），回退 mss")
                if cam is None:
                    import mss

                    sct = mss.mss()
                    monitor = sct.monitors[1]
                    sw, sh = monitor["width"], monitor["height"]
                    self.info.emit(f"抓屏引擎：mss {sw}x{sh}（兼容）")
            else:
                import cv2

                target = self.cfg.get("path") if kind == "video" else self.cfg.get("index", 0)
                cap = cv2.VideoCapture(target if not isinstance(target, str) else str(target))
                if not cap.isOpened():
                    self.failed.emit("视频/摄像头打不开，换一个源试试")
                    return

            from . import win as winmod
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"初始化失败：{exc}")
            if cap is not None:
                cap.release()
            return

        fps = 0.0
        last = time.perf_counter()
        interval = 1.0 / self.target_fps if self.target_fps > 0 else 0.0
        next_due = time.perf_counter()
        rx0, ry0, rx1, ry1 = self.cfg.get("roi") or (0.0, 0.0, 1.0, 1.0)
        self.info.emit("运行中")

        try:
            while not self._stop:
                t_frame = time.perf_counter()

                if kind in ("window", "screen"):
                    if kind == "window":
                        left, top, width, height = winmod.window_rect(self.cfg["hwnd"])
                        if width < 40 or height < 40 or left < -20000:
                            time.sleep(0.05)
                            continue
                    else:
                        left, top, width, height = 0, 0, sw, sh

                    # 只保留框出来的那块区域：比例换算成屏幕像素，之后直接抓这一小块
                    gx0 = max(0, left + int(round(width * rx0)))
                    gy0 = max(0, top + int(round(height * ry0)))
                    gx1 = min(sw, left + int(round(width * rx1)))
                    gy1 = min(sh, top + int(round(height * ry1)))
                    if gx1 - gx0 < 32 or gy1 - gy0 < 32:
                        time.sleep(0.05)
                        continue

                    if cam is not None:
                        frame = cam.grab(region=(gx0, gy0, gx1, gy1))
                        if frame is None:
                            time.sleep(0.001)
                            continue
                    else:
                        frame = np.asarray(
                            sct.grab(
                                {
                                    "left": gx0,
                                    "top": gy0,
                                    "width": gx1 - gx0,
                                    "height": gy1 - gy0,
                                }
                            )
                        )[:, :, :3].copy()
                else:
                    ok, frame = cap.read()
                    if not ok:
                        if kind == "video":
                            import cv2

                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            time.sleep(0.02)
                        else:
                            time.sleep(0.05)
                        continue
                    if rx0 > 0 or ry0 > 0 or rx1 < 1 or ry1 < 1:
                        fh, fw = frame.shape[:2]
                        frame = frame[
                            int(fh * ry0) : int(fh * ry1), int(fw * rx0) : int(fw * rx1)
                        ].copy()
                        if frame.size == 0:
                            continue

                grab_ms = (time.perf_counter() - t_frame) * 1000.0

                res = model.predict(
                    frame,
                    imgsz=self.cfg["imgsz"],
                    conf=self.cfg["conf"],
                    device=self.cfg["device"],
                    verbose=False,
                )
                infer_ms = (time.perf_counter() - t_frame) * 1000.0 - grab_ms

                boxes = 0
                dets: list = []
                if res:
                    box = res[0].boxes
                    boxes = 0 if box is None else len(box)
                    if boxes:
                        names = getattr(res[0], "names", {}) or {}
                        for b in box:
                            try:
                                cid = int(b.cls[0])
                                xy = [int(v) for v in b.xyxy[0].tolist()]
                                dets.append((str(names.get(cid, cid)), float(b.conf[0]), *xy))
                            except Exception:  # noqa: BLE001
                                pass
                        if self.cfg.get("collect"):
                            self._save_sample(res[0])
                    frame = res[0].plot()

                h, w = frame.shape[:2]
                img = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()

                now = time.perf_counter()
                fps = fps * 0.85 + (1.0 / max(1e-6, now - last)) * 0.15
                last = now
                self.ready.emit(img, fps, boxes, grab_ms, infer_ms)
                self.details.emit(dets)

                # 按目标帧率节流：用绝对时间表，避免每帧误差累积
                if interval > 0:
                    next_due += interval
                    now2 = time.perf_counter()
                    if next_due < now2 - interval:
                        next_due = now2 + interval
                    delay = next_due - now2
                    if delay > 0.0005:
                        time.sleep(delay)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"运行出错：{exc}")
        finally:
            if cap is not None:
                cap.release()
            if cam is not None:
                try:
                    cam.stop()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    cam.release()
                except Exception:  # noqa: BLE001
                    pass
                cam = None
                import gc

                gc.collect()


class MainWindow(QWidget):
    def __init__(
        self,
        preset_window: str = "",
        default_weights: str = "",
        autostart: bool = False,
        fps: int = 0,
    ) -> None:
        super().__init__()
        self.setWindowTitle("myyolo 桌面版")
        self.resize(1240, 800)
        self.worker: Worker | None = None
        self.last_image: QImage | None = None
        self._windows: list[dict] = []
        self._autostart = autostart
        self._roi_custom: tuple | None = None
        self._last_dets_update = 0.0
        self._hot_prev = False
        self._picker = None
        self._preset = preset_window

        try:
            import ctypes

            self._user32 = ctypes.windll.user32
        except Exception:  # noqa: BLE001
            self._user32 = None

        self._build_ui()
        self._load_cfg()
        self.refresh_windows(preset_window or getattr(self, "_preset", ""))
        if default_weights and Path(default_weights).exists():
            idx = self.cb_weights.findData(default_weights)
            if idx >= 0:
                self.cb_weights.setCurrentIndex(idx)
        if fps:
            idx = self.cb_fps.findData(fps)
            if idx >= 0:
                self.cb_fps.setCurrentIndex(idx)

        self.timer_hot = QTimer(self)
        self.timer_hot.timeout.connect(self._poll_hotkey)
        self.timer_hot.start(120)

    # ------------------------------------------------------------ 界面
    def _build_ui(self) -> None:
        self.cb_kind = QComboBox()
        self.cb_kind.addItems(SOURCES)
        self.cb_kind.currentTextChanged.connect(self._on_kind_changed)

        self.cb_window = QComboBox()
        self.cb_window.setMinimumWidth(420)
        self.cb_window.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)

        self.btn_refresh = QPushButton("刷新窗口")
        self.btn_refresh.clicked.connect(self.refresh_windows)

        self.ed_video = QLineEdit()
        self.ed_video.setPlaceholderText("选一个视频文件，或直接填路径")
        self.btn_video = QPushButton("浏览…")
        self.btn_video.clicked.connect(self._pick_video)

        self.cb_weights = QComboBox()
        self.cb_weights.setMinimumWidth(190)
        self.cb_weights.addItem("（用默认权重）", "")
        if WEIGHTS.exists():
            for p in sorted(WEIGHTS.glob("*.pt")):
                self.cb_weights.addItem(f"{p.name}  {p.stat().st_size / 2**20:.1f}MB", str(p))

        self.btn_weights = QPushButton("其他…")
        self.btn_weights.clicked.connect(self._pick_weights)

        self.sl_conf = QSlider(Qt.Orientation.Horizontal)
        self.sl_conf.setRange(5, 95)
        self.sl_conf.setValue(35)
        self.sl_conf.setFixedWidth(150)
        self.sl_conf.valueChanged.connect(self._on_conf_changed)
        self.lb_conf = QLabel("0.35")
        self.lb_conf.setFixedWidth(36)

        self.cb_imgsz = QComboBox()
        for v in (320, 480, 640, 960):
            self.cb_imgsz.addItem(str(v), v)
        self.cb_imgsz.setCurrentIndex(2)

        self.cb_device = QComboBox()
        self.cb_device.addItem("显卡 0", "0")
        self.cb_device.addItem("CPU", "cpu")

        self.cb_fps = QComboBox()
        for label, val in (("60", 60), ("30", 30), ("20", 20), ("15", 15), ("不限制", 0)):
            self.cb_fps.addItem(label, val)
        self.cb_fps.setCurrentIndex(0)

        self.cb_roi = QComboBox()
        for label, _v in ROIS:
            self.cb_roi.addItem(label)
        self.cb_roi.currentIndexChanged.connect(self._on_roi_changed)

        self.cb_engine = QComboBox()
        self.cb_engine.addItem("高速（DXGI）", "auto")
        self.cb_engine.addItem("兼容（mss）", "mss")

        self.btn_start = QPushButton("开始")
        self.btn_start.setMinimumHeight(34)
        self.btn_start.clicked.connect(self.start_watch)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_watch)
        self.btn_shot = QPushButton("截图")
        self.btn_shot.setMinimumHeight(34)
        self.btn_shot.setEnabled(False)
        self.btn_shot.clicked.connect(self.save_shot)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("看哪里"))
        row1.addWidget(self.cb_kind)
        row1.addWidget(self.cb_window, 1)
        row1.addWidget(self.ed_video, 1)
        row1.addWidget(self.btn_video)
        row1.addWidget(self.btn_refresh)
        row1.addWidget(self.btn_start)
        row1.addWidget(self.btn_stop)
        row1.addWidget(self.btn_shot)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("权重"))
        row2.addWidget(self.cb_weights, 1)
        row2.addWidget(self.btn_weights)
        row2.addSpacing(12)
        row2.addWidget(QLabel("置信度"))
        row2.addWidget(self.sl_conf)
        row2.addWidget(self.lb_conf)
        row2.addSpacing(12)
        row2.addWidget(QLabel("尺寸"))
        row2.addWidget(self.cb_imgsz)
        row2.addSpacing(12)
        row2.addWidget(QLabel("设备"))
        row2.addWidget(self.cb_device)
        row2.addSpacing(12)
        row2.addWidget(QLabel("帧率"))
        row2.addWidget(self.cb_fps)
        row2.addSpacing(12)
        row2.addWidget(QLabel("区域"))
        row2.addWidget(self.cb_roi)
        row2.addSpacing(12)
        row2.addWidget(QLabel("抓屏"))
        row2.addWidget(self.cb_engine)

        self.lb_view = QLabel("选一个窗口，点「开始」")
        self.lb_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lb_view.setStyleSheet("background:#14121a; color:#8a8399; border-radius:8px;")
        self.lb_view.setMinimumHeight(420)
        self.lb_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.lb_status = QLabel("就绪")
        self.lb_status.setStyleSheet("color:#cbbfe6; padding:2px 4px;")

        # 右侧：识别结果表 + 攒图开关（学 Aimmy 的 Image Collection / YOLOSHOW 的结果面板）
        self.tb_dets = QTableWidget(0, 4)
        self.tb_dets.setHorizontalHeaderLabels(["类别", "置信度", "位置 (x,y)", "大小"])
        self.tb_dets.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.tb_dets.verticalHeader().setVisible(False)
        self.tb_dets.setMinimumWidth(240)
        self.tb_dets.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tb_dets.setStyleSheet("background:#1a1722; color:#e6e1f0; border:none;")

        self.ck_collect = QCheckBox("边跑边攒训练图")
        self.ck_collect.setToolTip(
            "识别到目标时，把原图 + 自动框存进 datasets\\inbox，之后可以用它训练自己的模型"
        )
        self.ck_collect.setStyleSheet("color:#cbbfe6;")

        side = QVBoxLayout()
        lb_side = QLabel("识别结果")
        lb_side.setStyleSheet("color:#8a8399;")
        side.addWidget(lb_side)
        side.addWidget(self.tb_dets, 1)
        side.addWidget(self.ck_collect)

        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self.lb_view, 1)
        side_box = QWidget()
        side_box.setLayout(side)
        side_box.setFixedWidth(280)
        body.addWidget(side_box)

        tip = QLabel("提示：抓的是屏幕上的实际像素，被别的窗口盖住就看不到目标｜运行时请让目标窗口保持在最前")
        tip.setStyleSheet("color:#7d7690; font-size:12px;")

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#2a2633;")

        grid = QGridLayout()
        grid.setSpacing(8)
        grid.addLayout(row1, 0, 0)
        grid.addLayout(row2, 1, 0)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 10)
        root.addLayout(grid)
        root.addWidget(line)
        root.addLayout(body, 1)
        root.addWidget(self.lb_status)
        root.addWidget(tip)

        self._on_kind_changed()

    # ------------------------------------------------------------ 事件
    def _current_roi(self) -> tuple:
        label = self.cb_roi.currentText()
        for name, val in ROIS:
            if name == label:
                return val or self._roi_custom or (0.0, 0.0, 1.0, 1.0)
        return (0.0, 0.0, 1.0, 1.0)

    def _on_roi_changed(self) -> None:
        if self.cb_roi.currentText() == "自定义…":
            self._pick_roi()
        elif self.cb_roi.currentText() != "整个画面":
            self.lb_view.setText("只识别选定区域，点「开始」看效果")

    def _pick_roi(self) -> None:
        self.hide()
        QTimer.singleShot(220, self._open_picker)

    def _open_picker(self) -> None:
        picker = RegionPicker()
        picker.setGeometry(QApplication.primaryScreen().geometry())
        self._picker = picker

        def done(val) -> None:
            self._roi_custom = val
            self.show()
            self.lb_status.setText(
                f"识别区域：自定义 {int(val[0]*100)}%,{int(val[1]*100)}% → "
                f"{int(val[2]*100)}%,{int(val[3]*100)}%"
            )

        def closed() -> None:
            if self._roi_custom is None:
                self.cb_roi.setCurrentIndex(0)
            self.show()

        picker.picked.connect(done)
        picker.destroyed.connect(lambda *_: closed())
        picker.show()

    def _on_details(self, dets: list) -> None:
        now = time.perf_counter()
        # 没框就立刻清空，别让上一帧的结果留在表里和画面对不上
        if dets and now - self._last_dets_update < 0.1:
            return
        self._last_dets_update = now
        self.tb_dets.setRowCount(0)
        for name, conf, x1, y1, x2, y2 in dets[:20]:
            r = self.tb_dets.rowCount()
            self.tb_dets.insertRow(r)
            for c, text in enumerate(
                (name, f"{conf:.2f}", f"{x1},{y1}", f"{x2-x1}x{y2-y1}")
            ):
                self.tb_dets.setItem(r, c, QTableWidgetItem(text))

    def _poll_hotkey(self) -> None:
        try:
            down = bool(self._user32.GetAsyncKeyState(0x78) & 0x8000)  # F9
        except Exception:  # noqa: BLE001
            return
        if down and not self._hot_prev:
            if self.worker is None:
                self.start_watch()
            else:
                self.stop_watch()
        self._hot_prev = down

    def _load_cfg(self) -> None:
        try:
            data = json.loads(CONFIG.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        if data.get("kind") in SOURCES:
            self.cb_kind.setCurrentText(data["kind"])
        if data.get("weights") and Path(str(data["weights"])).exists():
            idx = self.cb_weights.findData(data["weights"])
            if idx < 0:
                self.cb_weights.addItem(Path(data["weights"]).name, data["weights"])
                idx = self.cb_weights.count() - 1
            self.cb_weights.setCurrentIndex(idx)
        if isinstance(data.get("conf"), int):
            self.sl_conf.setValue(data["conf"])
        for key, box, getter in (
            ("imgsz", self.cb_imgsz, lambda d: d.get("imgsz")),
            ("device", self.cb_device, lambda d: d.get("device")),
            ("fps", self.cb_fps, lambda d: d.get("fps")),
            ("engine", self.cb_engine, lambda d: d.get("engine")),
        ):
            val = getter(data)
            idx = box.findData(val)
            if idx >= 0:
                box.setCurrentIndex(idx)
        if isinstance(data.get("roi_custom"), list) and len(data["roi_custom"]) == 4:
            self._roi_custom = tuple(float(v) for v in data["roi_custom"])
        if isinstance(data.get("roi"), int) and 0 <= data["roi"] < self.cb_roi.count():
            if data["roi"] != self.cb_roi.currentIndex():
                self.cb_roi.blockSignals(True)
                self.cb_roi.setCurrentIndex(data["roi"])
                self.cb_roi.blockSignals(False)
        self.ck_collect.setChecked(bool(data.get("collect")))
        if data.get("video"):
            self.ed_video.setText(data["video"])
        if data.get("window"):
            self._preset = data["window"]

    def _save_cfg(self) -> None:
        data = {
            "kind": self.cb_kind.currentText(),
            "window": self.cb_window.currentText(),
            "weights": self._current_weights(),
            "conf": self.sl_conf.value(),
            "imgsz": self.cb_imgsz.currentData(),
            "device": self.cb_device.currentData(),
            "fps": self.cb_fps.currentData(),
            "engine": self.cb_engine.currentData(),
            "roi": self.cb_roi.currentIndex(),
            "roi_custom": list(self._roi_custom) if self._roi_custom else None,
            "collect": self.ck_collect.isChecked(),
            "video": self.ed_video.text().strip(),
        }
        try:
            CONFIG.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def _on_kind_changed(self) -> None:
        kind = self.cb_kind.currentText()
        is_window = kind.startswith("窗口")
        is_video = kind == "视频文件"
        self.cb_window.setVisible(is_window)
        self.btn_refresh.setVisible(is_window)
        self.ed_video.setVisible(is_video)
        self.btn_video.setVisible(is_video)
        if kind == "摄像头":
            self.lb_view.setText("点「开始」打开摄像头")
        elif kind == "全屏":
            self.lb_view.setText("点「开始」盯整个屏幕")
        elif is_video:
            self.lb_view.setText("选一个视频文件，点「开始」")
        else:
            self.lb_view.setText("选一个窗口，点「开始」")

    def _on_conf_changed(self, value: int) -> None:
        self.lb_conf.setText(f"{value / 100:.2f}")

    def refresh_windows(self, preset: str = "") -> None:
        from . import win as winmod

        try:
            items = winmod.enum_windows()
        except Exception as exc:  # noqa: BLE001
            self.lb_status.setText(f"列窗口失败：{exc}")
            return

        if not items:
            self.lb_status.setText("没找到可用窗口（是不是都最小化了）")
            return

        self._windows = items
        self.cb_window.clear()
        for it in items:
            self.cb_window.addItem(_fmt_window(it), it["hwnd"])

        if preset:
            lowered = preset.lower()
            for i, it in enumerate(items):
                if lowered in it["title"].lower() or lowered in (it["proc"] or "").lower():
                    self.cb_window.setCurrentIndex(i)
                    break
        self.lb_status.setText(f"共 {len(items)} 个窗口可选")

    def _pick_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", str(ROOT), "视频 (*.mp4 *.avi *.mkv *.mov);;所有文件 (*.*)")
        if path:
            self.ed_video.setText(path)

    def _pick_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择权重", str(WEIGHTS), "模型 (*.pt *.onnx);;所有文件 (*.*)")
        if path:
            self.cb_weights.addItem(Path(path).name, path)
            self.cb_weights.setCurrentIndex(self.cb_weights.count() - 1)

    # ------------------------------------------------------------ 运行
    def _current_weights(self) -> str:
        data = self.cb_weights.currentData()
        if data:
            return str(data)
        for name in ("yanyun-warn-best.pt", "demo-best.pt"):
            p = WEIGHTS / name
            if p.exists():
                return str(p)
        return "yolo26n.pt"

    def start_watch(self) -> None:
        if self.worker is not None:
            return
        kind = {
            "窗口（进程）": "window",
            "全屏": "screen",
            "摄像头": "camera",
            "视频文件": "video",
        }[self.cb_kind.currentText()]
        cfg = {
            "kind": kind,
            "weights": self._current_weights(),
            "conf": self.sl_conf.value() / 100.0,
            "imgsz": self.cb_imgsz.currentData(),
            "device": self.cb_device.currentData(),
            "target_fps": self.cb_fps.currentData(),
            "engine": self.cb_engine.currentData(),
            "roi": self._current_roi(),
            "collect": self.ck_collect.isChecked(),
        }
        if kind == "window":
            hwnd = self.cb_window.currentData()
            if hwnd is None:
                self.lb_status.setText("还没有可选的窗口，先点「刷新窗口」")
                return
            cfg["hwnd"] = int(hwnd)
        elif kind == "video":
            path = self.ed_video.text().strip()
            if not path or not Path(path).exists():
                self.lb_status.setText("先选一个存在的视频文件")
                return
            cfg["path"] = path

        self.worker = Worker(cfg)
        self.worker.ready.connect(self._on_frame)
        self.worker.details.connect(self._on_details)
        self.worker.failed.connect(self._on_failed)
        self.worker.info.connect(self.lb_status.setText)
        self.worker.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.lb_status.setText("启动中…")
        self._save_cfg()

    def stop_watch(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
            self.worker = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lb_status.setText("已停止")

    def _on_frame(
        self, img: QImage, fps: float, boxes: int, grab_ms: float, infer_ms: float
    ) -> None:
        self.last_image = img
        self.btn_shot.setEnabled(True)
        pix = QPixmap.fromImage(img)
        self.lb_view.setPixmap(
            pix.scaled(
                self.lb_view.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        target = self.cb_fps.currentData() or 0
        head = f"实际 {fps:.1f} fps" if not target else f"实际 {fps:.1f} / 目标 {target} fps"
        self.lb_status.setText(
            f"{img.width()}x{img.height()} ｜ {head} ｜ 抓屏 {grab_ms:.1f} ms ｜ "
            f"推理 {infer_ms:.1f} ms ｜ 检测框 {boxes} 个"
        )

    def _on_failed(self, msg: str) -> None:
        self.lb_status.setText(msg)
        self.stop_watch()

    def save_shot(self) -> None:
        if self.last_image is None:
            return
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        name = time.strftime("gui_%Y%m%d_%H%M%S.png")
        path = OUTPUTS / name
        if self.last_image.save(str(path)):
            self.lb_status.setText(f"截图已存 → {path}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_cfg()
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(1500)
            self.worker = None
        super().closeEvent(event)


def run(
    preset_window: str = "",
    autoclose: float = 0.0,
    weights: str = "",
    autostart: bool = False,
    fps: int = 0,
) -> int:
    import gc
    import os

    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    app = QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 10))
    win = MainWindow(
        preset_window=preset_window, default_weights=weights, autostart=autostart, fps=fps
    )
    win.show()
    if autostart:
        QTimer.singleShot(600, win.start_watch)
    if autoclose > 0:
        QTimer.singleShot(int(autoclose * 1000), app.quit)
    code = app.exec()
    # dxcam 的 DXGI 对象在解释器退出析构时常触发 0xC0000005（窗口已关，用户看不到，
    # 但会弹出"程序已停止工作"）。先释放再硬退，跳过 atexit 与对象析构。
    try:
        import dxcam  # noqa: F401

        for ref in list(gc.get_objects()):
            if type(ref).__name__ == "DXCamera":
                try:
                    ref.release()
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    sys.stdout.flush()
    os._exit(code if isinstance(code, int) else 0)


if __name__ == "__main__":
    raise SystemExit(run())

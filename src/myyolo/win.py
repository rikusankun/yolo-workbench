"""Windows 窗口枚举与定位（纯 ctypes，不引入 psutil 等额外依赖）。

只做两件事：列出当前可见窗口；取某个窗口在屏幕上的矩形，供抓屏使用。
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

IS_WIN = sys.platform == "win32"

if IS_WIN:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    _user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _GWL_EXSTYLE = -20
    _WS_EX_TOOLWINDOW = 0x00000080
    _WS_EX_NOACTIVATE = 0x08000000


def _process_name(pid: int) -> str:
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(512)
        buf = ctypes.create_unicode_buffer(512)
        if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return Path(buf.value).stem
        return ""
    finally:
        _kernel32.CloseHandle(handle)


def enum_windows(min_size: int = 120) -> list[dict]:
    """列出当前可见、有标题、够大的顶层窗口。"""
    if not IS_WIN:
        raise RuntimeError("窗口枚举只在 Windows 上可用")

    items: list[dict] = []

    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd, _lparam):
        if not _user32.IsWindowVisible(hwnd):
            return True
        ex_style = _user32.GetWindowLongPtrW(hwnd, _GWL_EXSTYLE)
        if ex_style & _WS_EX_TOOLWINDOW or ex_style & _WS_EX_NOACTIVATE:
            return True
        length = _user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        _user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True

        rect = wintypes.RECT()
        if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width < min_size or height < min_size:
            return True

        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        items.append(
            {
                "hwnd": int(hwnd),
                "title": title,
                "proc": _process_name(pid.value),
                "left": rect.left,
                "top": rect.top,
                "width": width,
                "height": height,
            }
        )
        return True

    _user32.EnumWindows(proto(_callback), 0)
    return items


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    rect = wintypes.RECT()
    _user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def pick(items: list[dict], key: str) -> dict:
    """按序号（从 1 开始）或关键词挑一个窗口。"""
    key = key.strip()
    if key.isdigit():
        idx = int(key)
        if 1 <= idx <= len(items):
            return items[idx - 1]
        raise SystemExit(f"序号 {idx} 超出范围（1~{len(items)}）")

    lowered = key.lower()
    hits = [it for it in items if lowered in it["title"].lower() or lowered in it["proc"].lower()]
    if not hits:
        raise SystemExit(f"没有标题或进程名包含「{key}」的窗口")
    if len(hits) > 1:
        lines = "\n".join(f"  {i + 1}. [{it['proc']}] {it['title']}" for i, it in enumerate(hits))
        raise SystemExit(f"「{key}」匹配到多个窗口，改用序号指定：\n{lines}")
    return hits[0]

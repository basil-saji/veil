"""Native Win32 helpers for the overlay window.

A layered, transparent, click-through, tool window that is excluded from the
taskbar and Alt-Tab.  Qt creates the window; these functions apply/remove the
native styles and manage capture exclusion and DPI awareness.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

user32 = ctypes.windll.user32
dwmapi = ctypes.windll.dwmapi

WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008
GWL_EXSTYLE = -20

WDA_NONE = 0x00000000
WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def make_click_through(hwnd: int) -> None:
    """Apply layered + transparent + no-activate + tool-window styles."""
    style = user32.GetWindowLongW(wintypes.HWND(hwnd), GWL_EXSTYLE)
    style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST
    user32.SetWindowLongW(wintypes.HWND(hwnd), GWL_EXSTYLE, style)


def set_capture_exclusion(hwnd: int, exclude: bool) -> bool:
    """Toggle WDA_EXCLUDEFROMCAPTURE so screen capture never sees the overlay.

    Uses SetWindowDisplayAffinity, the documented API for this mode (Windows
    10 2004+).  Returns False when the OS rejects the request.
    """
    mode = WDA_EXCLUDEFROMCAPTURE if exclude else WDA_NONE
    try:
        return bool(user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), mode))
    except Exception:
        return False


def get_capture_exclusion(hwnd: int) -> int:
    """Current display affinity of the window (0 when not excluded)."""
    affinity = wintypes.DWORD(0)
    try:
        if user32.GetWindowDisplayAffinity(wintypes.HWND(hwnd), ctypes.byref(affinity)):
            return int(affinity.value)
    except Exception:
        pass
    return 0


def hide_from_taskbar(hwnd: int) -> None:
    """Ensure tool-window + no-activate ex-styles (hides from taskbar and Alt-Tab)."""
    style = user32.GetWindowLongW(wintypes.HWND(hwnd), GWL_EXSTYLE)
    style |= WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    user32.SetWindowLongW(wintypes.HWND(hwnd), GWL_EXSTYLE, style)


def enable_per_monitor_dpi_awareness() -> None:
    """Opt into per-monitor DPI v2 so Qt geometry matches physical pixels."""
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass


def monitor_rect_for_point(x: int, y: int) -> tuple[int, int, int, int]:
    MONITOR_DEFAULTTONEAREST = 2
    hmon = user32.MonitorFromPoint(wintypes.POINT(x, y), MONITOR_DEFAULTTONEAREST)
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    user32.GetMonitorInfoW(hmon, ctypes.byref(info))
    r = info.rcMonitor
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def primary_monitor() -> tuple[int, int, int, int]:
    return monitor_rect_for_point(0, 0)


def monitor_dpi(hwnd: int) -> float:
    try:
        dpi = user32.GetDpiForWindow(wintypes.HWND(hwnd))
        return float(dpi) if dpi else 96.0
    except Exception:
        return 96.0


def foreground_hwnd() -> int:
    return int(user32.GetForegroundWindow())


class MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


def register_hotkey(hwnd: int, hotkey_id: int, modifiers: int, vk: int) -> bool:
    return bool(user32.RegisterHotKey(wintypes.HWND(hwnd), hotkey_id, modifiers, vk))


def unregister_hotkey(hwnd: int, hotkey_id: int) -> None:
    user32.UnregisterHotKey(wintypes.HWND(hwnd), hotkey_id)


MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
WM_HOTKEY = 0x0312


def parse_hotkey(text: str) -> tuple[int, int]:
    """Parse 'ctrl+alt+p' into (modifiers, virtual-key)."""
    parts = [p.strip().lower() for p in text.split("+") if p.strip()]
    mods = 0
    key = 0
    for part in parts:
        if part in ("ctrl", "control"):
            mods |= MOD_CONTROL
        elif part == "alt":
            mods |= MOD_ALT
        elif part == "shift":
            mods |= MOD_SHIFT
        elif part in ("win", "windows", "meta"):
            mods |= MOD_WIN
        elif len(part) == 1:
            key = ord(part.upper())
        elif part.startswith("f") and part[1:].isdigit():
            key = 0x70 + int(part[1:]) - 1  # VK_F1 = 0x70
        elif part == "space":
            key = 0x20
        elif part == "escape" or part == "esc":
            key = 0x1B
        elif part == "pause":
            key = 0x13
        else:
            raise ValueError(f"Unknown hotkey part: {part}")
    if not key:
        raise ValueError("Hotkey needs a key, e.g. ctrl+alt+p")
    return mods, key

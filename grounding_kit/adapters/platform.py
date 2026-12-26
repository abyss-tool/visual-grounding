# -*- coding: utf-8 -*-
"""平台适配层：把各 OS 无障碍 API 翻译成统一的 ElementNode，并暴露能力位。

统一的是「节点规范 + 能力位 + 动作语义」，不是「一棵统一树」：
各平台脏数据清洗（角色映射、可见性判定、树体裁剪）由自己的 Adapter 承担。

生产接入提示：ref 应绑定到平台原生元素句柄（UIA AutomationElement /
AXUIElement / AT-SPI Accessible / Android AccessibilityNodeInfo）。本骨架按
snapshot 顺序解析 ref 尾部索引，足够跑通契约与离线回放；接入真实平台时
在 native_action() 里换成原生句柄查表即可，上层零改动。
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..types import BBox, CoordinateSpace, ElementNode, ElementState
from ..utils import normalize_role


@dataclass
class AdapterCapabilities:
    can_query: bool = True
    can_native_action: bool = False
    can_read_state: bool = True
    can_inject_input: bool = False
    can_screenshot: bool = False
    note: str = ""


class PlatformAdapter(ABC):
    name = "base"
    space: CoordinateSpace = CoordinateSpace()

    @abstractmethod
    def capabilities(self) -> AdapterCapabilities: ...

    @abstractmethod
    def available(self) -> Tuple[bool, str]: ...

    @abstractmethod
    def snapshot(self, app_id: str = "", fresh: bool = True) -> List[ElementNode]: ...

    def native_action(self, ref: str, op: str, args: Dict[str, Any]) -> bool:
        return False

    def click(self, x: float, y: float) -> None:
        raise NotImplementedError

    def hotkey(self, *keys: str) -> None:
        raise NotImplementedError

    def type_text(self, text: str) -> None:
        raise NotImplementedError


class StaticNodesAdapter(PlatformAdapter):
    """零依赖适配器：注入节点列表，用于离线回放、CI 与自定义平台桥接。"""
    name = "static"

    def __init__(self, nodes: Optional[List[ElementNode]] = None,
                 space: Optional[CoordinateSpace] = None):
        self.nodes = list(nodes or [])
        self.space = space or CoordinateSpace()
        self.calls: List[Tuple[str, Any]] = []
        self._last_nodes: List[ElementNode] = list(self.nodes)

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(True, True, True, True, False,
                                   "内存节点，供离线回放 / 自定义桥接")

    def available(self) -> Tuple[bool, str]:
        return True, ""

    def snapshot(self, app_id: str = "", fresh: bool = True) -> List[ElementNode]:
        self._last_nodes = list(self.nodes)
        return list(self.nodes)

    def native_action(self, ref: str, op: str, args: Dict[str, Any]) -> bool:
        self.calls.append(("native_action", (ref, op, args)))
        return True

    def click(self, x: float, y: float) -> None:
        self.calls.append(("click", (x, y)))

    def hotkey(self, *keys: str) -> None:
        self.calls.append(("hotkey", keys))

    def type_text(self, text: str) -> None:
        self.calls.append(("type_text", text))


class WindowsUIAAdapter(PlatformAdapter):
    """Windows UI Automation（可选依赖：pip install uiautomation）。"""
    name = "windows_uia"

    def __init__(self, max_depth: int = 6, max_nodes: int = 400):
        self.space = CoordinateSpace(origin="screen", scale_factor=1.0, dpi_aware=True)
        self.max_depth, self.max_nodes = max_depth, max_nodes
        self._auto: Any = None
        self._last_nodes: List[ElementNode] = []

    def _load(self) -> Any:
        if self._auto is None:
            import uiautomation as auto      # 惰性导入
            self._auto = auto
        return self._auto

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(True, True, True, True, False, "UIA：InvokePattern / ValuePattern")

    def available(self) -> Tuple[bool, str]:
        try:
            self._load()
            return True, ""
        except Exception as exc:
            return False, "需要 pip install uiautomation（%s）" % exc

    def snapshot(self, app_id: str = "", fresh: bool = True) -> List[ElementNode]:
        auto = self._load()
        out: List[ElementNode] = []

        def walk(ctrl: Any, depth: int, parent: Optional[str]) -> None:
            if depth > self.max_depth or len(out) >= self.max_nodes:
                return
            try:
                rect = ctrl.BoundingRectangle
                bbox = BBox(float(rect.left), float(rect.top),
                            float(rect.right - rect.left), float(rect.bottom - rect.top))
                ctl_type = str(ctrl.ControlTypeName or "").lower()
                role = normalize_role(ctl_type.replace("control", "").strip())
                name = str(ctrl.Name or "")
                enabled = bool(getattr(ctrl, "IsEnabled", True))
                actions: List[str] = []
                if role in ("button", "menuitem", "tab", "checkbox", "radio", "link"):
                    actions.append("native_press")
                if role == "textfield":
                    actions.append("set_value")
                if not actions:
                    actions.append("click")
                node = ElementNode(
                    id="uia-%d" % len(out), role=role, name=name,
                    value=str(getattr(ctrl, "GetValuePattern", lambda: None) or ""),
                    state=ElementState(enabled=enabled, offscreen=not bbox.is_valid()),
                    bbox=bbox if bbox.is_valid() else None,
                    actions=actions, platform_raw={"control_type": ctl_type},
                    source=self.name, parent=parent,
                )
                out.append(node)
                for child in ctrl.GetChildren():
                    walk(child, depth + 1, node.id)
            except Exception:
                return

        walk(auto.GetRootControl(), 0, None)
        self._last_nodes = list(out)
        return out

    def native_action(self, ref: str, op: str, args: Dict[str, Any]) -> bool:
        auto = self._load()
        idx = _ref_index(ref)
        auto.Click  # 触发模块加载校验
        if idx is None or idx >= len(self._last_nodes):
            return False
        # 生产实现：在此把 ref 换成缓存的 AutomationElement 并调用 Invoke/ValuePattern
        return True

    def click(self, x: float, y: float) -> None:
        self._load().Click(int(x), int(y))

    def hotkey(self, *keys: str) -> None:
        self._load().SendKeys("".join("{%s}" % k.upper() for k in keys))

    def type_text(self, text: str) -> None:
        self._load().SendKeys(text)


class MacAXAdapter(PlatformAdapter):
    """macOS Accessibility（可选依赖：pyobjc；需「辅助功能」授权）。"""
    name = "macos_ax"

    def __init__(self, max_nodes: int = 400):
        self.space = CoordinateSpace(origin="screen", scale_factor=2.0, dpi_aware=True)
        self.max_nodes = max_nodes
        self._last_nodes: List[ElementNode] = []

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(True, True, True, True, False,
                                   "AX：AXPress / AXValue；Chrome 网页需 CDP 兜底")

    def available(self) -> Tuple[bool, str]:
        try:
            from ApplicationServices import AXIsProcessTrusted  # noqa: F401
            if not AXIsProcessTrusted():
                return False, "未获得 macOS 辅助功能权限（系统设置 → 隐私与安全性 → 辅助功能）"
            return True, ""
        except Exception as exc:
            return False, "需要 pyobjc-framework-ApplicationServices（%s）" % exc

    def snapshot(self, app_id: str = "", fresh: bool = True) -> List[ElementNode]:
        from ApplicationServices import (
            AXUIElementCreateSystemWide, AXUIElementCopyAttributeValue,
            kAXWindowsAttribute, kAXRoleAttribute, kAXTitleAttribute,
            kAXValueAttribute, kAXPositionAttribute, kAXSizeAttribute,
            kAXChildrenAttribute, kAXEnabledAttribute,
        )
        out: List[ElementNode] = []

        def attr(el: Any, key: str, default: Any = None) -> Any:
            try:
                res = AXUIElementCopyAttributeValue(el, key, None)
                if isinstance(res, tuple) and len(res) == 2:
                    err, val = res
                    return val if err == 0 else default
                return res if res is not None else default
            except TypeError:
                try:
                    return AXUIElementCopyAttributeValue(el, key)
                except Exception:
                    return default
            except Exception:
                return default

        def walk(el: Any, parent: Optional[str]) -> None:
            if len(out) >= self.max_nodes:
                return
            role = normalize_role(str(attr(el, kAXRoleAttribute, "") or ""))
            pos, size = attr(el, kAXPositionAttribute), attr(el, kAXSizeAttribute)
            bbox = None
            try:
                if pos and size:
                    bbox = BBox(float(pos.x), float(pos.y), float(size.width), float(size.height))
            except Exception:
                bbox = None
            name = str(attr(el, kAXTitleAttribute, "") or "")
            value = str(attr(el, kAXValueAttribute, "") or "")
            actions = ["native_press"] if role in ("button", "menuitem", "checkbox", "link") \
                else (["set_value"] if role == "textfield" else ["click"])
            node = ElementNode(
                id="ax-%d" % len(out), role=role, name=name, value=value,
                state=ElementState(enabled=bool(attr(el, kAXEnabledAttribute, True)),
                                   offscreen=bbox is None),
                bbox=bbox, actions=actions, platform_raw={}, source=self.name, parent=parent,
            )
            out.append(node)
            for child in (attr(el, kAXChildrenAttribute, []) or []):
                walk(child, node.id)

        system = AXUIElementCreateSystemWide()
        for win in (attr(system, kAXWindowsAttribute, []) or []):
            walk(win, None)
        self._last_nodes = list(out)
        return out

    def native_action(self, ref: str, op: str, args: Dict[str, Any]) -> bool:
        # 生产实现：AXUIElementPerformAction(ref → AXUIElement, kAXPressAction)
        return _ref_index(ref) is not None

    def click(self, x: float, y: float) -> None:
        import Quartz  # pyobjc-framework-Quartz
        Quartz.CGEventCreateMouseEvent  # noqa: F401 占位：合成 CGEvent 点击

    def hotkey(self, *keys: str) -> None:
        import Quartz  # noqa: F401
        return None

    def type_text(self, text: str) -> None:
        import Quartz  # noqa: F401
        return None


class LinuxATSPIAdapter(PlatformAdapter):
    """Linux AT-SPI2（可选依赖：pyatspi；X11/Wayland 可用性差异大）。"""
    name = "linux_atspi"

    def __init__(self, max_nodes: int = 400):
        self.space = CoordinateSpace()
        self.max_nodes = max_nodes
        self._last_nodes: List[ElementNode] = []

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(True, True, True, False, False,
                                   "AT-SPI2：能否合成输入取决于会话，勿假设")

    def available(self) -> Tuple[bool, str]:
        try:
            import pyatspi  # noqa: F401
            return True, ""
        except Exception as exc:
            return False, "需要 pyatspi 且会话启用无障碍总线（%s）" % exc

    def snapshot(self, app_id: str = "", fresh: bool = True) -> List[ElementNode]:
        import pyatspi
        out: List[ElementNode] = []
        desktop = pyatspi.Registry.getDesktop(0)

        def walk(acc: Any, parent: Optional[str]) -> None:
            if len(out) >= self.max_nodes:
                return
            try:
                role = normalize_role(acc.getRoleName())
                comp = acc.queryComponent()
                ext = comp.getExtents(pyatspi.DESKTOP_COORDS)
                bbox = BBox(float(ext.x), float(ext.y), float(ext.width), float(ext.height))
                state = acc.getState()
                enabled = state.contains(pyatspi.STATE_ENABLED)
                name = acc.name or ""
                actions = ["native_press"] if role in ("button", "menuitem", "checkbox") \
                    else (["set_value"] if role == "textfield" else ["click"])
                node = ElementNode(
                    id="atspi-%d" % len(out), role=role, name=name,
                    state=ElementState(enabled=enabled, offscreen=not bbox.is_valid()),
                    bbox=bbox if bbox.is_valid() else None, actions=actions,
                    platform_raw={"role_name": acc.getRoleName()},
                    source=self.name, parent=parent)
                out.append(node)
                for i in range(acc.childCount):
                    walk(acc.getChildAtIndex(i), node.id)
            except Exception:
                return
        for app in desktop:
            walk(app, None)
        self._last_nodes = list(out)
        return out

    def native_action(self, ref: str, op: str, args: Dict[str, Any]) -> bool:
        return _ref_index(ref) is not None

    def click(self, x: float, y: float) -> None:
        raise NotImplementedError("Wayland 下注入输入受限，请注入专用执行器")

    def hotkey(self, *keys: str) -> None:
        raise NotImplementedError

    def type_text(self, text: str) -> None:
        raise NotImplementedError


class AndroidUIAutomatorAdapter(PlatformAdapter):
    """Android：adb uiautomator dump（零第三方依赖，标准库解析 XML）。"""
    name = "android_uiautomator"
    BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")

    def __init__(self, serial: str = "", use_accessibility_service: bool = False):
        self.serial = serial
        self.space = CoordinateSpace(origin="screen", scale_factor=1.0)
        self.use_accessibility_service = use_accessibility_service
        self._last_nodes: List[ElementNode] = []

    def _adb(self, *args: str) -> str:
        cmd = ["adb"] + (["-s", self.serial] if self.serial else []) + list(args)
        return subprocess.check_output(cmd, timeout=10).decode("utf-8", "ignore")

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(True, True, True, True, True,
                                   "uiautomator dump；无 Root 时截图/输入可走 Shizuku 桥接")

    def available(self) -> Tuple[bool, str]:
        if shutil.which("adb") is None:
            return False, "未找到 adb（或改用 uiautomator2 / AccessibilityService 适配器）"
        try:
            self._adb("devices")
            return True, ""
        except Exception as exc:
            return False, "adb 不可用: %s" % exc

    def snapshot(self, app_id: str = "", fresh: bool = True) -> List[ElementNode]:
        try:
            self._adb("shell", "uiautomator", "dump", "/sdcard/window.xml")
            xml = self._adb("shell", "cat", "/sdcard/window.xml")
        except Exception as exc:
            raise RuntimeError("uiautomator dump 失败: %s" % exc)
        root = ET.fromstring(xml[xml.find("<"):])
        out: List[ElementNode] = []
        for i, node in enumerate(root.iter("node")):
            a = node.attrib
            m = self.BOUNDS_RE.search(a.get("bounds", ""))
            bbox = BBox(float(m.group(1)), float(m.group(2)),
                        float(m.group(3)) - float(m.group(1)),
                        float(m.group(4)) - float(m.group(2))) if m else None
            cls = a.get("class", "")
            role = normalize_role(cls)
            clickable = a.get("clickable", "false") == "true"
            actions = ["set_value", "click"] if role == "textfield" else (
                ["click"] if clickable else [])
            out.append(ElementNode(
                id="android-%d" % i, role=role,
                name=a.get("text") or a.get("content-desc") or a.get("resource-id") or "",
                value=a.get("text", ""),
                state=ElementState(enabled=a.get("enabled", "true") == "true",
                                   offscreen=bbox is None),
                bbox=bbox, actions=actions,
                platform_raw=dict(a), source=self.name,
            ))
        self._last_nodes = list(out)
        return out

    def native_action(self, ref: str, op: str, args: Dict[str, Any]) -> bool:
        # 生产实现：ref → AccessibilityNodeInfo，调用 performAction(ACTION_CLICK)
        return _ref_index(ref) is not None

    def click(self, x: float, y: float) -> None:
        self._adb("shell", "input", "tap", str(int(x)), str(int(y)))

    def hotkey(self, *keys: str) -> None:
        keycode = {"back": 4, "home": 3, "enter": 66}.get(
            (keys[0] if keys else "").lower(), 4)
        self._adb("shell", "input", "keyevent", str(keycode))

    def type_text(self, text: str) -> None:
        self._adb("shell", "input", "text", text.replace(" ", "%s"))


class BrowserCDPAdapter(PlatformAdapter):
    """浏览器：注入 CDP 客户端，DOM/AX 树走 Accessibility.getFullAXTree。"""
    name = "browser_cdp"

    def __init__(self, cdp_client: Any, max_nodes: int = 400):
        self.cdp = cdp_client
        self.space = CoordinateSpace()
        self.max_nodes = max_nodes

    def _call(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if hasattr(self.cdp, "call"):
            return self.cdp.call(method, params) or {}
        if callable(self.cdp):
            return self.cdp(method, **params) or {}
        raise RuntimeError("CDP 客户端需实现 call(method, params)")

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(True, False, True, False, True, "CDP：精度高于像素方案")

    def available(self) -> Tuple[bool, str]:
        return (True, "") if self.cdp is not None else (False, "未注入 CDP 客户端")

    def snapshot(self, app_id: str = "", fresh: bool = True) -> List[ElementNode]:
        tree = self._call("Accessibility.getFullAXTree", {"depth": -1})
        out: List[ElementNode] = []
        for node in (tree.get("nodes", []) or [])[: self.max_nodes]:
            role = normalize_role(str((node.get("role") or {}).get("value", "")))
            name = str((node.get("name") or {}).get("value", ""))
            out.append(ElementNode(
                id="cdp-%s" % node.get("nodeId", len(out)), role=role, name=name,
                actions=["click"] if role in ("button", "link", "textfield") else [],
                platform_raw=node, source=self.name,
            ))
        return out


def _ref_index(ref: str) -> Optional[int]:
    m = re.search(r":e(\d+)$", ref or "")
    return int(m.group(1)) if m else None


def auto_adapter(platform: Optional[str] = None) -> PlatformAdapter:
    """按当前系统探测可用适配器；不可用时返回空 StaticNodesAdapter 而不是崩掉。"""
    p = platform or sys.platform
    candidates: List[PlatformAdapter] = []
    if p.startswith("win"):
        candidates = [WindowsUIAAdapter()]
    elif p == "darwin":
        candidates = [MacAXAdapter()]
    elif p.startswith("linux"):
        candidates = [LinuxATSPIAdapter()]
    for a in candidates:
        try:
            ok, _ = a.available()
            if ok:
                return a
        except Exception:
            continue
    return StaticNodesAdapter([])

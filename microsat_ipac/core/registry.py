"""泛型组件注册表 `Registry[T]` 与控制器多态工厂（Layer 0 零循环依赖）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from microsat_ipac.core.config import MicroSatConfig
from microsat_ipac.core.protocols import Controller

type ControllerFactory = Callable[[MicroSatConfig, Mapping[str, Any]], Controller]


def _normalize_key(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("注册名称必须为非空字符串。")
    return name.strip().lower()


class Registry[T]:
    """轻量级泛型命名注册表，支持直接注册与装饰器注册。"""

    def __init__(self, kind: str = "item") -> None:
        self._kind = kind
        self._entries: dict[str, Callable[..., T]] = {}

    def register(
        self,
        name: str,
        factory: Callable[..., T] | None = None,
        *,
        override: bool = False,
    ) -> Callable[[Callable[..., T]], Callable[..., T]] | Callable[..., T]:
        """注册工厂函数或类；当 ``factory is None`` 时作为装饰器使用。"""
        key = _normalize_key(name)

        def _register_fn(fn: Callable[..., T]) -> Callable[..., T]:
            if key in self._entries and not override:
                raise ValueError(f"{self._kind} '{key}' 已注册，如需覆盖请显式设置 override=True。")
            self._entries[key] = fn
            return fn

        if factory is not None:
            return _register_fn(factory)
        return _register_fn

    def get(self, name: str) -> Callable[..., T]:
        """按名称获取已注册工厂。"""
        key = _normalize_key(name)
        if key not in self._entries:
            available = sorted(self._entries)
            raise KeyError(f"未知的 {self._kind} '{key}'。已注册项：{available}")
        return self._entries[key]

    def build(self, name: str, *args: Any, **kwargs: Any) -> T:
        """按名称调用已注册工厂构建实例。"""
        return self.get(name)(*args, **kwargs)

    def unregister(self, name: str) -> None:
        """移除指定已注册名称（常用于单元测试清理）。"""
        key = _normalize_key(name)
        if key not in self._entries:
            raise KeyError(f"无法移除未注册的 {self._kind} '{key}'。")
        del self._entries[key]

    def list_names(self) -> list[str]:
        """返回按字典序排列的全部已注册名称。"""
        return sorted(self._entries)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str) or not name.strip():
            return False
        return name.strip().lower() in self._entries

    def __len__(self) -> int:
        return len(self._entries)


_CONTROLLERS: dict[str, ControllerFactory] = {}


def register_controller[C: Controller](
    name: str,
    *,
    override: bool = False,
) -> Callable[[type[C]], type[C]]:
    """控制器类注册装饰器，统一约定构造签名 ``cls(sat_cfg=sat_cfg, **params)``。"""
    key = _normalize_key(name)

    def _decorator(cls: type[C]) -> type[C]:
        if key in _CONTROLLERS and not override:
            raise ValueError(f"控制器 '{key}' 已注册，如需覆盖请显式设置 override=True。")

        def _factory(sat_cfg: MicroSatConfig, params: Mapping[str, Any]) -> Controller:
            return cls(sat_cfg=sat_cfg, **params)  # type: ignore[call-arg]

        _CONTROLLERS[key] = _factory
        return cls

    return _decorator


def build_controller(
    name: str,
    sat_cfg: MicroSatConfig,
    params: Mapping[str, Any] | None = None,
) -> Controller:
    """按注册名与标称物理配置构造任意经典或神经网络控制器。"""
    key = _normalize_key(name)
    if key not in _CONTROLLERS:
        raise KeyError(f"未知控制器 '{key}'。当前已注册：{sorted(_CONTROLLERS)}")
    return _CONTROLLERS[key](sat_cfg, params if params is not None else {})


def list_controllers() -> list[str]:
    """返回已注册控制器名称列表（按字典序升序）。"""
    return sorted(_CONTROLLERS)


def unregister_controller(name: str) -> None:
    """注销指定名称的控制器（主要用于单元测试隔离）。"""
    key = _normalize_key(name)
    if key not in _CONTROLLERS:
        raise KeyError(f"无法注销未注册控制器 '{key}'。")
    del _CONTROLLERS[key]


__all__ = [
    "ControllerFactory",
    "Registry",
    "build_controller",
    "list_controllers",
    "register_controller",
    "unregister_controller",
]

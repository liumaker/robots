"""红外热成像窗户开关检测插件。

vision_manager 的注册表按包名 import，所以必须在此导出插件类。
"""
from .plugin import DoorWindowPlugin

__all__ = ["DoorWindowPlugin"]

"""窗户检测 + 开关状态分类插件。

vision_manager 的注册表按包名 import，所以必须在此导出插件类。
"""
from .plugin import WindowStatusPlugin

__all__ = ["WindowStatusPlugin"]

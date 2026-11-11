"""视觉检测插件统一接口。

所有视觉算法插件继承 :class:`BaseVisionPlugin`，由 ``vision_manager.VisionManager``
统一拉流、调度、按需加载/卸载。插件只负责算法本身：

    infer(frame) -> (result_text, annotated_img, anomaly_list)

其中 ``anomaly_list`` 为空表示正常，非空表示检测到异常，框架据此决定抓拍/上传/报警。
"""
from abc import ABC, abstractmethod


class BaseVisionPlugin(ABC):
    """视觉插件抽象基类，定义插件必须实现的最小接口。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """插件名，必须与 vision_manager 注册表中的 key 一致。"""

    @abstractmethod
    def infer(self, frame):
        """对一帧 BGR 图像推理。

        :param frame: OpenCV BGR 图像 (np.ndarray)
        :return: (result_text, annotated_img, anomaly_list)
            result_text: 日志/语音播报文本
            annotated_img: 标注后的 BGR 图像，可为 None
            anomaly_list: 异常类型列表，空列表表示正常
        """

    @abstractmethod
    def capture_frame(self):
        """获取当前帧。返回 BGR 图像或 None。"""

    @abstractmethod
    def save_photo(self, frame, suffix="inspect") -> str:
        """保存抓拍图片，返回文件路径。"""

    # ==================== 可选能力 ====================
    # 不需要自动抓拍/预览的插件可以不覆盖这些方法。

    def start_auto_capture(self):
        """启动自动抓拍（可选）。"""

    def stop_auto_capture(self):
        """停止自动抓拍（可选）。"""

    def start_preview(self):
        """启动实时预览（可选）。"""

    def stop_preview(self):
        """停止实时预览（可选）。"""

    def close(self):
        """释放模型、视频流等资源（可选）。"""

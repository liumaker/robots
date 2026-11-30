"""视觉算法插件基类与统一接口"""
from abc import ABC, abstractmethod


class BaseVisionPlugin(ABC):
    """所有视觉/抓拍算法必须实现的统一接口"""

    def __init__(self):
        # 由 VisionManager 注入：一个返回"最新共享帧"的可调用对象。
        # 实现"一路视频流喂多个模型"的核心——所有插件共用 Manager 唯一打开的 RTSP。
        # 为 None 时插件自行打开视频流（独立运行 / 调试场景）。
        self.frame_source = None

    @property
    @abstractmethod
    def name(self) -> str:
        """算法名称，如 'smoke_detector', 'intrusion_detector'"""
        pass

    @abstractmethod
    def infer(self, frame):
        """
        对单帧图像进行推理
        :param frame: OpenCV BGR 图像
        :return: (result_text, annotated_img, anomaly_list)
            result_text: str 语音播报文本
            annotated_img: np.ndarray 标注后的图像（可为 None）
            anomaly_list: List[str] 违规类型列表，如 ['抽烟', '人员入侵']
        """
        pass

    @abstractmethod
    def capture_frame(self):
        """获取当前最新帧（如果插件自己管理视频流）"""
        pass

    @abstractmethod
    def save_photo(self, frame, suffix="inspect") -> str:
        """保存照片，返回文件路径"""
        pass

    def get_frame(self):
        """
        统一取帧入口（推荐新插件使用）：
        - 若 Manager 注入了 frame_source，则直接取共享帧（一路流喂多模型）；
        - 否则回退到本插件自带 VideoCapture。
        返回 (ret, frame)，ret 为 False 时 frame 为 None。
        """
        fs = getattr(self, "frame_source", None)
        if fs is not None:
            f = fs()
            return (True, f) if f is not None else (False, None)
        cap = getattr(self, "cap", None)
        if cap is not None and cap.isOpened():
            return cap.read()
        return (False, None)

    def start_auto_capture(self):
        """启动自动抓拍循环（可选实现）"""
        pass

    def stop_auto_capture(self):
        """停止自动抓拍循环（可选实现）"""
        pass

    def close(self):
        """释放资源"""
        pass

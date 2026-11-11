"""门检测 + 门状态分类插件。

算法逻辑与 ``doors_det_cls/infer_door_state.py`` 完全一致，未做任何改动：
    1. YOLO 检测模型推理，只保留 door 类别的框
    2. 裁剪 door 区域（四周 5% padding），送入 YOLO 分类模型预测 Open/Closed
    3. 绘制检测框和状态文本
"""
from __future__ import annotations

import logging
import platform
import time
from pathlib import Path

import cv2

from vision_plugins import BaseVisionPlugin

try:
    from common.logger import get_logger
    log = get_logger("vision")
except Exception:  # 独立运行且没有 common/ 时回退到标准 logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("vision")

MODEL_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_DET = MODEL_DIR / "door_det.pt"
DEFAULT_CLS = MODEL_DIR / "door_cls.pt"
IMAGES_DIR = Path("./images")

DET_CLASSES = ["door", "handle", "cabinet door", "refrigerator door"]
DOOR_ID = DET_CLASSES.index("door")
STATE_CLASSES = ["Closed", "Open"]

# 状态显示颜色 (BGR)
STATE_COLORS = {
    "Closed": (0, 200, 0),
    "Open": (0, 100, 255),
}

# 推理参数（与独立推理脚本保持一致：检测 640、分类 224）
INFER_IMGSZ = 640
CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.5
CLS_IMGSZ = 224
JPEG_QUALITY = 100


def _configure_runtime() -> None:
    """Jetson Orin NX: 禁用 cuDNN，统一使用 FP32 推理。"""
    import torch

    arch = platform.machine().lower()
    if arch in {"aarch64", "arm64"}:
        torch.backends.cudnn.enabled = False
        log.info("运行环境: %s, cuDNN 已禁用, FP32 推理", arch)
    else:
        log.info("运行环境: %s (非 Jetson/ARM), 保持默认 cuDNN, FP32 推理", arch)


class DoorStatusPlugin(BaseVisionPlugin):
    """门检测 + 门状态分类插件。"""

    def __init__(self, frame_source=None, enable_auto_capture=False,
                 det_weights=None, cls_weights=None, device=None,
                 imgsz=INFER_IMGSZ, conf=CONF_THRESHOLD,
                 iou=IOU_THRESHOLD, cls_imgsz=CLS_IMGSZ, **kwargs):
        _configure_runtime()

        from ultralytics import YOLO

        self._name = "door_status"
        self.frame_source = frame_source
        self.enable_auto_capture = enable_auto_capture
        self.device = device
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.cls_imgsz = int(cls_imgsz)

        self.det_weights = str(det_weights or DEFAULT_DET)
        self.cls_weights = str(cls_weights or DEFAULT_CLS)
        for label, path in (("门检测权重", self.det_weights),
                            ("门状态分类权重", self.cls_weights)):
            if not Path(path).is_file():
                raise FileNotFoundError(f"{label}不存在: {path}")

        # 模型只在插件加载时加载一次，不要每帧重复创建
        self.det_model = YOLO(self.det_weights)
        self.cls_model = YOLO(self.cls_weights)
        log.info("DoorStatusPlugin 初始化完成: det=%s, cls=%s",
                 self.det_weights, self.cls_weights)

    @property
    def name(self) -> str:
        return self._name

    def capture_frame(self):
        if callable(self.frame_source):
            return self.frame_source()
        return None

    def _process_image(self, img):
        """与独立推理脚本 process_image 完全一致的检测+分类流程。"""
        det = self.det_model.predict(
            img, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            classes=[DOOR_ID], device=self.device, half=False, verbose=False,
        )[0]

        doors = []
        for b in det.boxes:
            x1, y1, x2, y2 = map(float, b.xyxy[0])
            # 分类裁剪时留少量上下文边距
            h, w = img.shape[:2]
            pad_x = 0.05 * (x2 - x1)
            pad_y = 0.05 * (y2 - y1)
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            crop = img[int(cy1):int(cy2), int(cx1):int(cx2)]
            if crop.size == 0:
                continue
            cls_res = self.cls_model.predict(
                crop, imgsz=self.cls_imgsz, device=self.device,
                half=False, verbose=False,
            )[0]
            det_conf = float(b.conf)
            idx = int(cls_res.probs.top1)
            doors.append((b.xyxy[0].tolist(), det_conf,
                          STATE_CLASSES[idx], float(cls_res.probs.top1conf)))
        return doors

    @staticmethod
    def _draw(img, box, det_conf, state, state_conf):
        """与独立推理脚本 draw 完全一致的绘制逻辑。"""
        x1, y1, x2, y2 = map(int, box)
        color = STATE_COLORS.get(state, (255, 0, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"door {det_conf:.2f} {state} {state_conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        # 文字背景条紧贴文字, 高度 = 文字高 + 基线 + 2px 余量
        y_text = max(y1 - 2, th)  # 框顶太靠上时文字画在框内
        bg_top = y_text - th - base - 1
        cv2.rectangle(img, (x1, bg_top), (x1 + tw + 2, y_text + 1), color, -1)
        cv2.putText(img, label, (x1 + 1, y_text), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def infer(self, frame):
        """返回 (result_text, annotated_img, anomaly_list)。"""
        if frame is None:
            return "无图像", None, []

        doors = self._process_image(frame)

        annotated = frame.copy()
        for box, det_conf, state, state_conf in doors:
            self._draw(annotated, box, det_conf, state, state_conf)

        if not doors:
            return "未检测到门", annotated, []

        detail = ", ".join(
            f"{state}(det={det_conf:.2f}, cls={state_conf:.2f})"
            for _, det_conf, state, state_conf in doors
        )
        open_doors = [d for d in doors if d[2] == "Open"]

        if open_doors:
            return (f"检测到{len(doors)}扇门，其中{len(open_doors)}扇未关闭"
                    f"（{detail}）", annotated, ["门未关闭"])
        return f"检测到{len(doors)}扇门，均关闭（{detail}）", annotated, []

    def save_photo(self, frame, suffix="door"):
        if frame is None:
            return ""
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = IMAGES_DIR / f"door_status_{suffix}_{timestamp}.jpg"
        cv2.imwrite(str(path), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return str(path)

    def close(self):
        self.det_model = None
        self.cls_model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        log.info("DoorStatusPlugin 已关闭")

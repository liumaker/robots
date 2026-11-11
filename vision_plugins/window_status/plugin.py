"""窗户检测 + 开关状态分类插件。

算法逻辑与 ``windows_det_cls/infer_test.py`` 完全一致，未做任何改动：
    1. YOLO 检测窗户，按置信度从高到低排序
    2. 合并互相重叠的框
    3. 逐个窗口裁剪后送入分类模型
    4. 只比较 fully_open 与 fully_closed 两类概率，谁大判谁
    5. 图片级判定：所有窗口的 open 概率之和 vs closed 概率之和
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
DEFAULT_DET = MODEL_DIR / "window_det.pt"
DEFAULT_CLS = MODEL_DIR / "window_cls.pt"
IMAGES_DIR = Path("./images")

# 判定规则: 只比较 fully_open 与 fully_closed 两类的概率, 谁大就是谁
# (兼容旧的二分类/三分类命名: closed 也当作 fully_closed, open 当作 fully_open)
FULLY_OPEN_ALIASES = ("fully_open", "open")
FULLY_CLOSED_ALIASES = ("fully_closed", "closed")

# 推理参数（与独立推理脚本保持一致：检测 640、conf 0.4、iou 0.4）
INFER_IMGSZ = 640
CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.4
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


def _pick(prob_map: dict, aliases: tuple) -> float:
    """按别名顺序取第一个存在的类别概率, 都没有则返回 0。"""
    for name in aliases:
        if name in prob_map:
            return float(prob_map[name])
    return 0.0


def crop_box(box, img_w, img_h, margin=0.0):
    """把检测框按 margin 比例向四周扩一圈, 作为分类用的 crop 区域 (margin=0 即不扩边)。"""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return [max(0, round(x1 - dx)), max(0, round(y1 - dy)),
            min(img_w, round(x2 + dx)), min(img_h, round(y2 + dy))]


def merge_overlapping(boxes: list) -> list:
    """互相有重叠的框迭代合并成一个并集大框。"""
    groups = [tuple(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        out = []
        while groups:
            a = groups.pop()
            hit = None
            for i, b in enumerate(out):
                if a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]:
                    hit = i
                    break
            if hit is not None:
                b = out.pop(hit)
                out.append((min(a[0], b[0]), min(a[1], b[1]),
                            max(a[2], b[2]), max(a[3], b[3])))
                merged = True
            else:
                out.append(a)
        groups = out
    return groups


class WindowStatusPlugin(BaseVisionPlugin):
    """窗户检测 + 开关状态分类插件。"""

    def __init__(self, frame_source=None, enable_auto_capture=False,
                 det_weights=None, cls_weights=None, device=None,
                 imgsz=INFER_IMGSZ, conf=CONF_THRESHOLD,
                 iou=IOU_THRESHOLD, **kwargs):
        _configure_runtime()

        from ultralytics import YOLO

        self._name = "window_status"
        self.frame_source = frame_source
        self.enable_auto_capture = enable_auto_capture
        self.device = device
        self.det_args = {
            "imgsz": int(imgsz),
            "conf": float(conf),
            "iou": float(iou),
            "device": device,
            "half": False,
        }

        self.det_weights = str(det_weights or DEFAULT_DET)
        self.cls_weights = str(cls_weights or DEFAULT_CLS)
        for label, path in (("窗户检测权重", self.det_weights),
                            ("窗户状态分类权重", self.cls_weights)):
            if not Path(path).is_file():
                raise FileNotFoundError(f"{label}不存在: {path}")

        # 模型只在插件加载时加载一次，不要每帧重复创建
        self.det_model = YOLO(self.det_weights, task="detect")
        self.cls_model = YOLO(self.cls_weights, task="classify")
        log.info("WindowStatusPlugin 初始化完成: det=%s, cls=%s",
                 self.det_weights, self.cls_weights)

    @property
    def name(self) -> str:
        return self._name

    def capture_frame(self):
        if callable(self.frame_source):
            return self.frame_source()
        return None

    def _infer_frame(self, img) -> dict:
        """与独立推理脚本 infer_one 完全一致的检测+分类流程（去掉文件读取）。"""
        h, w = img.shape[:2]

        res = self.det_model.predict(img, verbose=False, **self.det_args)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        order = confs.argsort()[::-1]
        boxes, confs = boxes[order], confs[order]

        merged_boxes = merge_overlapping([b.tolist() for b in boxes]) if len(boxes) else []
        max_conf = float(confs.max()) if len(confs) else 0.0

        windows = []
        for i, box in enumerate(merged_boxes, 1):
            x1, y1, x2, y2 = (int(v) for v in box)
            cb = crop_box(box, w, h)
            crop = img[cb[1]:cb[3], cb[0]:cb[2]]
            cres = self.cls_model.predict(crop, half=False, verbose=False)[0]
            probs = cres.probs.data.cpu().numpy()
            cls_names = list(self.cls_model.names.values())
            prob_map = {n: float(p) for n, p in zip(cls_names, probs)}
            p_open = _pick(prob_map, FULLY_OPEN_ALIASES)
            p_closed = _pick(prob_map, FULLY_CLOSED_ALIASES)
            top_cls = cls_names[int(probs.argmax())]
            # 唯一规则: fully_open 与 fully_closed 谁概率大判谁
            state = "open" if p_open > p_closed else "closed"
            windows.append({
                "id": i,
                "box": [x1, y1, x2, y2],
                "crop_box": cb,
                "conf": max_conf,
                "p_fully_open": p_open,
                "p_fully_closed": p_closed,
                "p_open": p_open,
                "p_closed": p_closed,
                "cls_top": top_cls,
                "cls_probs": prob_map,
                "state": state,
            })

        # 图片级判定: 所有窗的 fully_open 概率之和 vs fully_closed 概率之和
        sum_open = sum(x["p_fully_open"] for x in windows)
        sum_closed = sum(x["p_fully_closed"] for x in windows)
        agg_p_open = (sum_open / len(windows)) if windows else 0.0
        verdict = "open" if windows and sum_open > sum_closed else "closed"
        return {
            "image": None,
            "n_windows": len(windows),
            "agg_p_open": agg_p_open,
            "sum_p_fully_open": sum_open,
            "sum_p_fully_closed": sum_closed,
            "verdict": verdict,
            "detection": {
                "detector": "yolo",
                "imgsz": self.det_args.get("imgsz"),
                "conf": self.det_args.get("conf"),
                "iou": self.det_args.get("iou"),
            },
            "windows": windows,
        }

    @staticmethod
    def _draw(img, result: dict) -> None:
        """与独立推理脚本 draw 完全一致的绘制逻辑（去掉文件读写）。"""
        for win in result["windows"]:
            x1, y1, x2, y2 = win["box"]
            color = (0, 0, 255) if win["state"] == "open" else (0, 180, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            probs_txt = "  ".join(f"{n}={p:.2f}" for n, p in win["cls_probs"].items())
            text = (f"{win['state']}  {probs_txt}  "
                    f"det_conf={win['conf']:.2f}")
            ty = max(28, y1 - 8)
            cv2.putText(img, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 0), 5)
            cv2.putText(img, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, color, 2)

    def infer(self, frame):
        """返回 (result_text, annotated_img, anomaly_list)。"""
        if frame is None:
            return "无图像", None, []

        result = self._infer_frame(frame)

        annotated = frame.copy()
        self._draw(annotated, result)

        n_windows = result["n_windows"]
        if n_windows == 0:
            return "未检测到窗户", annotated, []

        if result["verdict"] == "open":
            open_count = sum(1 for w in result["windows"] if w["state"] == "open")
            return (f"检测到{n_windows}扇窗，判定为打开"
                    f"（{open_count}扇单窗打开）", annotated, ["窗户打开"])

        return f"检测到{n_windows}扇窗，判定为关闭", annotated, []

    def save_photo(self, frame, suffix="window"):
        if frame is None:
            return ""
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = IMAGES_DIR / f"window_status_{suffix}_{timestamp}.jpg"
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
        log.info("WindowStatusPlugin 已关闭")

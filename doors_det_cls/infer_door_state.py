"""
门检测 + 门状态分类 推理脚本

流程:
    1. YOLO 检测模型推理, 只保留 door 类别的框
    2. 裁剪 door 区域, 送入 YOLO 分类模型预测门状态 (Open/Closed)
    3. 结果绘制并保存

结果保存:
    默认保存到根目录 result/infer_door_state_<时间戳>/, 输出图片名带
    infer_door_state_ 前缀, 便于和其它脚本的结果区分。

用法:
    python infer_door_state.py --source 图片/目录/视频 --det runs/door_det/weights/best.pt --cls runs/door_cls/weights/best.pt

统一约定 (见 README.md):
    - 检测推理: imgsz=640, conf=0.4
    - 分类推理: imgsz=224 (保持训练分辨率, 不改变分类预处理)
    - 保存图片: JPEG 质量 100
    - Jetson Orin NX: 禁用 cuDNN, 使用 FP32 推理
"""

import argparse
import logging
import platform
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from common.logger import get_logger
    log = get_logger("vision")
except Exception:  # 独立运行且没有 common/ 时回退到标准 logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("vision")

DET_CLASSES = ["door", "handle", "cabinet door", "refrigerator door"]
DOOR_ID = DET_CLASSES.index("door")
STATE_CLASSES = ["Closed", "Open"]

# 状态显示颜色 (BGR)
STATE_COLORS = {
    "Closed": (0, 200, 0),
    "Open": (0, 100, 255),
}

# ============ README.md 统一推理参数 ============
INFER_IMGSZ = 640        # 检测推理分辨率(按你的配置)
CONF_THRESHOLD = 0.4     # 检测置信度阈值
CLS_IMGSZ = 224          # 分类推理分辨率(保持训练分辨率)
JPEG_QUALITY = 100       # 保存 JPEG 的质量
# =================================================

ROOT = Path(__file__).resolve().parent

# ============ 在这里修改默认配置 ============
DEFAULT_DET = ROOT / "runs" / "door_det" / "weights" / "best.pt"
DEFAULT_CLS = ROOT / "runs" / "door_cls" / "weights" / "best.pt"
DEFAULT_SOURCE = ROOT / "test" 
RESULT_DIR = ROOT / "result"
SCRIPT_NAME = "infer_door_state"
# ==========================================


def configure_runtime() -> None:
    """Jetson Orin NX: 禁用 cuDNN, 统一使用 FP32 推理。"""
    import torch

    arch = platform.machine().lower()
    if arch in {"aarch64", "arm64"}:
        torch.backends.cudnn.enabled = False
        log.info("运行环境: %s, cuDNN 已禁用, FP32 推理", arch)
    else:
        log.info("运行环境: %s (非 Jetson/ARM), 保持默认 cuDNN, FP32 推理", arch)


def write_image(path: Path, img) -> None:
    """按 README 约定保存图片, JPEG 质量 100。"""
    params = []
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    cv2.imwrite(str(path), img, params)


def unique_dir(path: Path) -> Path:
    """目录已存在时追加序号, 避免覆盖上一次推理结果。"""
    if not path.exists():
        return path
    i = 2
    while (path.parent / f"{path.name}_{i}").exists():
        i += 1
    return path.parent / f"{path.name}_{i}"


def parse_args():
    p = argparse.ArgumentParser(description="门检测+状态分类推理")
    p.add_argument("--det", default=str(DEFAULT_DET), help="检测模型权重 (door)")
    p.add_argument("--cls", default=str(DEFAULT_CLS), help="分类模型权重 (门状态)")
    p.add_argument("--source", default=str(DEFAULT_SOURCE), help="图片/目录/视频路径")
    p.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="检测置信度阈值")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU 阈值")
    p.add_argument("--imgsz", type=int, default=INFER_IMGSZ, help="检测输入尺寸")
    p.add_argument("--cls-imgsz", type=int, default=CLS_IMGSZ, help="分类输入尺寸")
    p.add_argument("--device", default=None, help='如 "0" 或 "cpu"')
    p.add_argument("--out", "--save-dir", dest="out", default=None,
                   help="结果保存目录, 默认 result/infer_door_state_<时间戳>")
    return p.parse_args()


def draw(img, box, det_conf, state, state_conf):
    x1, y1, x2, y2 = map(int, box)
    color = STATE_COLORS.get(state, (255, 0, 0))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    label = f"door {det_conf:.2f} {state} {state_conf:.2f}"
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    # 文字背景条紧贴文字, 高度 = 文字高 + 基线 + 2px 余量
    y_text = max(y1 - 2, th)  # 框顶太靠上时文字画在框内
    bg_top = y_text - th - base - 1
    cv2.rectangle(img, (x1, bg_top), (x1 + tw + 2, y_text + 1), color, -1)
    cv2.putText(img, label, (x1 + 1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def process_image(img, det_model, cls_model, args):
    det = det_model.predict(
        img, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
        classes=[DOOR_ID], device=args.device, half=False, verbose=False,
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
        cls_res = cls_model.predict(
            crop, imgsz=args.cls_imgsz, device=args.device, half=False, verbose=False,
        )[0]
        det_conf = float(b.conf)
        idx = int(cls_res.probs.top1)
        doors.append((b.xyxy[0].tolist(), det_conf, STATE_CLASSES[idx], float(cls_res.probs.top1conf)))
    return doors


def main():
    args = parse_args()
    configure_runtime()

    for label, w in (("检测权重", args.det), ("分类权重", args.cls)):
        if not Path(w).is_file():
            log.error("%s不存在: %s", label, w)
            raise SystemExit(1)

    det_model = YOLO(args.det)
    cls_model = YOLO(args.cls)

    src = Path(args.source)
    if src.is_dir():
        files = sorted(
            p for p in src.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
    else:
        files = [src]

    save_dir = unique_dir(Path(args.out)) if args.out else unique_dir(
        RESULT_DIR / f"{SCRIPT_NAME}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    save_dir.mkdir(parents=True, exist_ok=False)

    for f in files:
        if f.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
            raise NotImplementedError("视频推理暂未实现, 请提供图片输入")
        img = cv2.imread(str(f))
        if img is None:
            log.warning("跳过无法读取的文件: %s", f)
            continue

        doors = process_image(img, det_model, cls_model, args)
        for box, det_conf, state, conf in doors:
            draw(img, box, det_conf, state, conf)

        out = save_dir / f"{SCRIPT_NAME}_{f.stem}{f.suffix.lower()}"
        write_image(out, img)
        if doors:
            log.info("%s: 检测到 %d 扇门  %s", f.name, len(doors),
                     ", ".join(f"{s}(det={d:.2f}, cls={c:.2f})"
                              for _, d, s, c in doors))
        else:
            log.info("%s: 未检测到门", f.name)
        log.info("  已保存: %s", out)


if __name__ == "__main__":
    main()

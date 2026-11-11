"""
推理 test/ 下的图片: 先用 YOLO 检测窗户, 再用状态分类模型判断每扇窗 open/closed。

用法:
    python infer_test.py                                   # 默认推理 test/
    python infer_test.py --src test --name test_thr09
    python infer_test.py --det-weights yolo11n.pt --conf 0.4

统一约定 (见 README.md):
    - 检测推理: imgsz=640, conf=0.4
    - 保存图片: JPEG 质量 100
    - Jetson Orin NX: 禁用 cuDNN, 使用 FP32 推理
"""

import json
import logging
import platform
from datetime import datetime
from pathlib import Path

import cv2

try:
    from common.logger import get_logger
    log = get_logger("vision")
except Exception:  # 独立运行且没有 common/ 时回退到标准 logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("vision")

ROOT = Path(__file__).resolve().parent
DEFAULT_SRC = ROOT / "test"
DEFAULT_DET = ROOT / "window_det" / "weights" / "best.pt"  # 1 类 window 检测器
DEFAULT_CLS = ROOT / "window_cls" / "weights" / "best.pt"
DEFAULT_PROJECT = ROOT / "results" / "infer_test"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ============ README.md 统一推理参数 ============
INFER_IMGSZ = 640        # 检测推理分辨率(按你的配置)
CONF_THRESHOLD = 0.4     # 检测置信度阈值
JPEG_QUALITY = 100       # 保存 JPEG 的质量
# =================================================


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


# 判定规则: 只比较 fully_open 与 fully_closed 两类的概率, 谁大就是谁
# (兼容旧的二分类/三分类命名: closed 也当作 fully_closed, open 当作 fully_open)
FULLY_OPEN_ALIASES = ("fully_open", "open")
FULLY_CLOSED_ALIASES = ("fully_closed", "closed")


def _pick(prob_map: dict, aliases: tuple) -> float:
    """按别名顺序取第一个存在的类别概率, 都没有则返回 0。"""
    for name in aliases:
        if name in prob_map:
            return float(prob_map[name])
    return 0.0


def list_images(src: Path) -> list[Path]:
    files = [p for p in src.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return sorted(files, key=lambda p: p.name)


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
                out.append((min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])))
                merged = True
            else:
                out.append(a)
        groups = out
    return groups


def infer_one(path: Path, det_model, cls_model, det_args) -> dict:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]

    res = det_model.predict(str(path), verbose=False, **det_args)[0]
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
        cres = cls_model.predict(crop, half=False, verbose=False)[0]
        probs = cres.probs.data.cpu().numpy()
        cls_names = list(cls_model.names.values())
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
        "image": str(path),
        "n_windows": len(windows),
        "agg_p_open": agg_p_open,
        "sum_p_fully_open": sum_open,
        "sum_p_fully_closed": sum_closed,
        "verdict": verdict,
        "detection": {"detector": "yolo", "imgsz": det_args.get("imgsz"),
                      "conf": det_args.get("conf"), "iou": det_args.get("iou")},
        "windows": windows,
    }

def draw(out_path: Path, path: Path, result: dict) -> None:
    img = cv2.imread(str(path))
    for win in result["windows"]:
        x1, y1, x2, y2 = win["box"]
        color = (0, 0, 255) if win["state"] == "open" else (0, 180, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        probs_txt = "  ".join(f"{n}={p:.2f}" for n, p in win["cls_probs"].items())
        text = (f"{win['state']}  {probs_txt}  "
                f"det_conf={win['conf']:.2f}")
        ty = max(28, y1 - 8)
        cv2.putText(img, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(img, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    write_image(out_path, img)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="test/ 窗户检测 + 状态推理")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="待推理图片目录")
    ap.add_argument("--det-weights", default=str(DEFAULT_DET), help="检测模型权重")
    ap.add_argument("--cls-weights", default=str(DEFAULT_CLS), help="状态分类模型权重")
    ap.add_argument("--imgsz", type=int, default=INFER_IMGSZ, help="检测推理尺寸")
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="检测置信度阈值")
    ap.add_argument("--iou", type=float, default=0.4, help="检测 NMS IoU")
    ap.add_argument("--margin", type=float, default=0.0, help="crop 扩边比例 (暂时禁用, 固定 0)")
    ap.add_argument("--device", default="", help="0 / cpu, 空为自动")
    ap.add_argument("--project", default=str(DEFAULT_PROJECT))
    ap.add_argument("--name", default=None, help="输出目录名, 默认带时间戳")
    args = ap.parse_args()

    from ultralytics import YOLO

    configure_runtime()

    src = Path(args.src).expanduser().resolve()
    files = list_images(src)
    if not files:
        log.error("%s 下没有图片", src)
        raise SystemExit(1)
    det_args = {"imgsz": args.imgsz, "conf": args.conf, "iou": args.iou,
                "device": args.device or None, "half": False}
    log.info("判定规则: 逐个窗口比较 p(fully_open) 与 p(fully_closed), 谁大判谁")

    out_dir = Path(args.project) / (args.name or f"{src.name}_{datetime.now():%Y%m%d_%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("图片: %d 张 (%s)", len(files), src)
    log.info("检测权重: %s  分类权重: %s", args.det_weights, args.cls_weights)
    log.info("参数: imgsz=%d conf=%.2f iou=%.2f margin=%.2f",
             args.imgsz, args.conf, args.iou, args.margin)
    log.info("输出: %s", out_dir)

    for label, w in (("检测权重", args.det_weights), ("分类权重", args.cls_weights)):
        if not Path(w).is_file():
            log.error("%s不存在: %s", label, w)
            raise SystemExit(1)

    det_model = YOLO(args.det_weights, task="detect")
    cls_model = YOLO(args.cls_weights, task="classify")

    results = []
    for i, path in enumerate(files, 1):
        result = infer_one(path, det_model, cls_model, det_args)
        results.append(result)
        draw(out_dir / f"{path.stem}_pred{path.suffix}", path, result)
        states = " ".join(
            f"w{w['id']}:{w['state']}(open={w['p_fully_open']:.2f},closed={w['p_fully_closed']:.2f})"
            for w in result["windows"])
        log.info("  [%d/%d] %s: %d 窗 -> %s  %s",
                 i, len(files), path.name, result["n_windows"], result["verdict"], states)

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info("完成: %s/results.json + 标注图 %s/", out_dir, out_dir)


if __name__ == "__main__":
    main()

"""
窗户开关状态检测插件
====================

基于红外热成像伪彩图的「多判据融合」开闭判定（算法移植自 door_window_demo.py）。

核心思路：
    关闭窗口 → 玻璃/门板把室内热量挡住，整个开口呈均匀暖色
    打开窗户 → 室内外直接贯通，开口处出现与室外同温的冷区（冷缝）

三判据融合（工业级，对窄冷缝/小开度敏感）：
    A' 主体暖度   roi_mean - env_cold        （关门 ROI 接近室外温 → 低）
    B' 冷缝深度   roi_mean - min(col_p10)    （关门整体均匀 → 低）
    C' 冷连通区细长度                       （关门只有散点冷噪 → 低）

ROI 不依赖人工标注：用列 10% 分位数投影自动定位开缝冷带（auto_find_seam）。

config 开关: ENABLE_DOOR_WINDOW
前端 inspect_type: "door_window"
异常标签: "窗户打开"

注意：本算法必须吃红外热成像帧，而 VisionManager 共享帧是可见光，
      所以本插件始终自开一路红外 RTSP（C12PRO_INFRARED_URL）。
"""
import os
import time
import threading

import cv2
import numpy as np

from vision_plugins import BaseVisionPlugin

IMAGES_DIR = "./images"

# 伪彩热力值归一化（LUMA 备用模式的亮度权重，BGR 顺序）
LUMA_WEIGHTS = (0.299, 0.587, 0.114)

# ============================================================
# 冷缝自动定位参数（不依赖手动 ROI）
# ============================================================
AUTO_SEAM_SMOOTH_KERNEL = 3          # 列投影平滑窗口（像素）
AUTO_SEAM_COLD_SIGMA = 1.0           # 冷列阈值：global_mean - sigma * global_std
AUTO_SEAM_MIN_WIDTH_RATIO = 0.005    # 冷缝最小宽度（占图像宽度比例），过滤单像素噪点
AUTO_SEAM_MAX_WIDTH_RATIO = 0.08     # 冷缝最大宽度，超过视为整体冷区（关门）
AUTO_SEAM_EDGE_MARGIN = 0.10         # 排除图像左/右 10% 边缘（避免黑边/低温边效应）
AUTO_SEAM_ROI_WIDTH_RATIO = 0.30     # 自动 ROI 宽度（占图像宽度比例）
AUTO_SEAM_ROI_HEIGHT_RATIO = 0.80    # 自动 ROI 高度（占图像高度比例）

# ============================================================
# 工业级判据参数（多判据融合）
# ============================================================
# 环境冷参考：取全图低温分位数作为"室外温"代理，避免几何外扩环被局部热源污染
INDUSTRIAL_ENV_COLD_PERCENTILE = 10     # 全图最低 N% 像素的均值作环境冷参考

# 判据 A'：ROI 主体暖度（roi_mean - env_cold）
INDUSTRIAL_WARM_DIST_HIGH = 0.25        # distance ≥ 此值 → score=1.0（开门特征）
INDUSTRIAL_WARM_DIST_LOW = 0.15         # distance ≤ 此值 → score=0.0（关门特征）

# 判据 B'：冷缝深度（roi_mean - min(col_p10)，冷缝列显著低于 ROI 均值）
INDUSTRIAL_SEAM_DEPTH_STD_SCALE = 2.0   # depth ≥ 此值×roi_std → score=1.0

# 判据 C'：冷连通区细长度（区分细长冷缝 vs 散点冷噪，辅助判据）
INDUSTRIAL_COLD_REGION_RATIO = 3.0      # 冷连通区长宽比阈值
INDUSTRIAL_COLD_THRESHOLD_OFFSET = 0.06  # 冷区阈值 = roi_mean - offset
INDUSTRIAL_COLD_REGION_MIN_AREA = 30    # 冷连通区最小有效面积

# 融合判定
INDUSTRIAL_OPEN_SCORE_THRESHOLD = 0.5   # 融合分数开门阈值
INDUSTRIAL_WEIGHTS = (0.40, 0.40, 0.20)  # A', B', C' 三判据权重

# ============================================================
# 时序稳定判定（防单帧热噪误报）
# ============================================================
# 巡检点每个点只调一次 infer()，所以不是跨调用累计帧数，
# 而是在一次 infer() 内连续采样 STABLE_FRAMES 帧（相邻间隔 STABLE_SECONDS/(N-1) 秒），
# 全部判"打开"才确认 → 单次调用即可出结论，同时保留抗抖动能力。
STABLE_FRAMES = 2       # 采样帧数
STABLE_SECONDS = 0.6    # 采样总时长（秒）


# ============================================================
# 基础算法（移植自 door_window_demo.py，纯函数无 IO）
# ============================================================
def to_heat(img, mode="rb"):
    """
    BGR 伪彩图 → 0~1 单通道热度图（暖=1，冷=0）

    默认 "rb"：伪彩调色板里暖色(黄橙红) R高B低、冷色(蓝紫) R低B高，
    这个差值区分度远高于亮度。"luma" 仅在色标特殊时备用。
    """
    b, g, r = cv2.split(img.astype(np.float32))
    if mode == "luma":
        v = LUMA_WEIGHTS[0] * b + LUMA_WEIGHTS[1] * g + LUMA_WEIGHTS[2] * r
        return np.clip(v / 255.0, 0.0, 1.0)
    # R-B 归一化到 0~1（-255~255 → 0~1）
    return np.clip((r - b) / 255.0 * 0.5 + 0.5, 0.0, 1.0)


def auto_find_seam(thermal_img):
    """
    自动定位窗户开缝冷带，返回 (roi, seam_info)。

    算法：
      1) 整图转热度图，用列 10% 分位数做列方向温度投影
         （不用列均值：窄冷缝在列均值里会被暖区稀释；不用列最小值：易受单像素噪点影响）
      2) 轻度平滑后找"显著冷列"（低于 global_mean - sigma*std）
      3) 连续冷区间中取"窄而深"的作为冷缝候选（排除整体冷区：关门时冷区间过宽）
      4) 以冷缝为中心自动设 ROI（冷缝落在 ROI 左 30% 处）
      5) 若无显著冷缝（关门），取最低谷列设 ROI，交给判据判定

    返回：
      roi: (x1, y1, x2, y2)
      seam_info: dict，含 seam_center / seam_width / found 等
    """
    heat = to_heat(thermal_img)
    h, w = heat.shape[:2]

    col_proj = np.percentile(heat, 10, axis=0).astype(np.float32)
    kernel = np.ones(AUTO_SEAM_SMOOTH_KERNEL, dtype=np.float32) / AUTO_SEAM_SMOOTH_KERNEL
    col_smooth = np.convolve(col_proj, kernel, mode="same")

    # 排除图像左/右边缘（避免黑边/低温边效应）
    edge = int(w * AUTO_SEAM_EDGE_MARGIN)
    search_start = edge
    search_end = w - edge

    global_mean = float(np.mean(col_smooth[search_start:search_end]))
    global_std = float(np.std(col_smooth[search_start:search_end]))
    cold_thr = global_mean - AUTO_SEAM_COLD_SIGMA * global_std
    cold_mask = np.zeros(w, dtype=bool)
    cold_mask[search_start:search_end] = col_smooth[search_start:search_end] < cold_thr

    # 找连续冷区间
    regions = []
    start = None
    for i in range(search_start, search_end):
        if cold_mask[i]:
            if start is None:
                start = i
        else:
            if start is not None:
                regions.append((start, i - 1))
                start = None
    if start is not None:
        regions.append((start, search_end - 1))

    min_w_px = max(2, int(w * AUTO_SEAM_MIN_WIDTH_RATIO))
    max_w_px = int(w * AUTO_SEAM_MAX_WIDTH_RATIO)

    candidates = []
    for s, e in regions:
        rw = e - s + 1
        if rw < min_w_px:
            continue
        region_min = float(np.min(col_smooth[s:e + 1]))
        candidates.append((s, e, rw, region_min))

    found = False
    if candidates:
        narrow = [c for c in candidates if c[2] <= max_w_px]
        if narrow:
            best = min(narrow, key=lambda c: c[3])
            seam_s, seam_e = best[0], best[1]
            found = True
        else:
            # 所有冷区间都过宽（整体冷区），取最深的
            best = min(candidates, key=lambda c: c[3])
            seam_s, seam_e = best[0], best[1]
            found = False   # 标记为非冷缝（整体冷）

    if not candidates or not found:
        seam_center = search_start + int(np.argmin(col_smooth[search_start:search_end]))
        seam_s = seam_e = seam_center
        found = False

    seam_center = (seam_s + seam_e) // 2
    seam_width = seam_e - seam_s + 1
    col_min_val = float(col_smooth[seam_center])

    # 以冷缝为中心设置 ROI：冷缝落在 ROI 左 30% 处（冷缝常贴门框，右侧是室外/暖区）
    roi_w = int(w * AUTO_SEAM_ROI_WIDTH_RATIO)
    roi_h = int(h * AUTO_SEAM_ROI_HEIGHT_RATIO)
    offset = int(roi_w * 0.30)
    x1 = max(0, seam_center - offset)
    x2 = min(w, x1 + roi_w)
    if x2 - x1 < roi_w:
        x1 = max(0, x2 - roi_w)
    y1 = max(0, int(h * (1 - AUTO_SEAM_ROI_HEIGHT_RATIO) / 2))
    y2 = min(h, y1 + roi_h)

    seam_info = {
        "found": found,
        "seam_center": seam_center,
        "seam_center_ratio": seam_center / w,
        "seam_width": seam_width,
        "seam_width_ratio": seam_width / w,
        "col_min_val": col_min_val,
        "global_mean": global_mean,
        "global_std": global_std,
        "cold_thr": cold_thr,
        "n_candidates": len(candidates),
    }
    return (x1, y1, x2, y2), seam_info


def _denoise_heat(patch):
    """双边滤波（保留冷缝锐边）+ 形态学开运算（去椒盐热噪）"""
    patch_u8 = np.clip(patch * 255.0, 0, 255).astype(np.uint8)
    bilat = cv2.bilateralFilter(patch_u8, d=5, sigmaColor=25, sigmaSpace=25)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(bilat, cv2.MORPH_OPEN, kernel)
    return opened.astype(np.float32) / 255.0


def _warmth_distance_score(roi_mean, env_cold,
                           high=INDUSTRIAL_WARM_DIST_HIGH,
                           low=INDUSTRIAL_WARM_DIST_LOW):
    """
    判据 A'：ROI 主体暖度
      关门 → 玻璃挡住室内热辐射，ROI 接近室外温 → distance 小 → score 低
      开缝 → 室内热辐射主导 ROI，主体暖 → distance 大 → score 高
    """
    distance = roi_mean - env_cold
    if high <= low:
        return 0.0, {"distance": distance, "note": "参数 high/low 异常"}
    raw = (distance - low) / (high - low)
    return float(np.clip(raw, 0.0, 1.0)), {"distance": distance}


def _cold_seam_depth_score(roi_denoised, roi_mean, roi_std,
                           std_scale=INDUSTRIAL_SEAM_DEPTH_STD_SCALE):
    """
    判据 B'：冷缝深度
      seam_depth = roi_mean - min(col_p10)
      用列 10% 分位数代替列均值，避免窄冷缝被暖区稀释。
      关门 → ROI 整体均匀冷 → depth 小 → score 低
      开缝 → 主体暖+窄冷缝 → depth 大 → score 高
    同时检测垂直（列）与水平（行）方向，取较深者。
    """
    col_p10 = np.percentile(roi_denoised, 10, axis=0)   # 列 10% 分位数 → 垂直冷缝
    row_p10 = np.percentile(roi_denoised, 10, axis=1)   # 行 10% 分位数 → 水平冷缝
    col_seam = roi_mean - float(np.min(col_p10))
    row_seam = roi_mean - float(np.min(row_p10))
    seam_depth = max(col_seam, row_seam)
    seam_orient = "vertical" if col_seam >= row_seam else "horizontal"
    seam_idx = int(np.argmin(col_p10)) if col_seam >= row_seam else int(np.argmin(row_p10))
    scale = std_scale * roi_std if roi_std > 1e-6 else 1e-6
    raw = seam_depth / scale
    return float(np.clip(raw, 0.0, 1.0)), {"seam_depth": seam_depth, "seam_orient": seam_orient,
                                            "seam_idx": seam_idx,
                                            "col_seam": col_seam, "row_seam": row_seam}


def _cold_region_score(roi_denoised, roi_mean,
                       ratio_thr=INDUSTRIAL_COLD_REGION_RATIO,
                       offset=INDUSTRIAL_COLD_THRESHOLD_OFFSET,
                       min_area=INDUSTRIAL_COLD_REGION_MIN_AREA):
    """
    判据 C：冷连通区细长度
      区分"细长冷缝"（开门）vs "散点冷噪"（关门）。
    """
    cold_thr = roi_mean - offset
    cold_mask = (roi_denoised < cold_thr).astype(np.uint8)
    if cold_mask.sum() < min_area:
        return 0.0, {"cold_thr": cold_thr, "cold_pixels": int(cold_mask.sum()),
                     "note": "冷像素过少"}
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cold_mask, connectivity=8)
    if num_labels <= 1:
        return 0.0, {"cold_thr": cold_thr, "cold_pixels": int(cold_mask.sum()),
                     "note": "无冷连通区"}
    best_ratio = 0.0
    best_w = best_h = 0
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < min_area or w <= 0 or h <= 0:
            continue
        ratio = max(w, h) / max(min(w, h), 1)
        if ratio > best_ratio:
            best_ratio = ratio
            best_w, best_h = w, h
    if best_ratio < ratio_thr:
        return 0.0, {"cold_thr": cold_thr, "best_ratio": best_ratio,
                     "best_wh": (best_w, best_h), "note": "无细长冷连通区"}
    # 按 ratio_thr 起点、ratio_thr*2 满 1.0 线性映射
    raw = (best_ratio - ratio_thr) / ratio_thr if ratio_thr > 0 else 0.0
    return float(np.clip(raw, 0.0, 1.0)), {"cold_thr": cold_thr, "best_ratio": best_ratio,
                                            "best_wh": (best_w, best_h)}


def analyze_thermal_industrial(thermal_img, roi,
                              env_pctl=INDUSTRIAL_ENV_COLD_PERCENTILE,
                              open_thr=INDUSTRIAL_OPEN_SCORE_THRESHOLD,
                              weights=INDUSTRIAL_WEIGHTS):
    """
    工业级判据：多判据融合（主体暖度 / 冷缝深度 / 冷连通区细长度）。

    失败安全：任一判据异常 → 默认判 OPEN 并标记 "检测异常"，
    工业现场宁可误报不可漏报。

    返回 (是否打开, 详情dict)
    """
    x1, y1, x2, y2 = roi
    heat = to_heat(thermal_img)

    # --- ROI 区域（内缩 10%，避开门框线条本身） ---
    pad_x = int((x2 - x1) * 0.10)
    pad_y = int((y2 - y1) * 0.10)
    ix1, iy1 = x1 + pad_x, y1 + pad_y
    ix2, iy2 = x2 - pad_x, y2 - pad_y
    if ix2 <= ix1 or iy2 <= iy1:
        ix1, iy1, ix2, iy2 = x1, y1, x2, y2
    roi_patch = heat[iy1:iy2, ix1:ix2]
    if roi_patch.size == 0 or roi_patch.shape[0] < 5 or roi_patch.shape[1] < 5:
        return True, {"mode": "industrial", "abnormal": True,
                      "note": "ROI 过小，默认判 OPEN（失败安全）",
                      "confidence": "异常"}
    roi_mean = float(np.mean(roi_patch))
    roi_std = float(np.std(roi_patch))

    # --- 环境冷参考：全图低温分位数 ---
    env_cold = float(np.mean(np.percentile(heat, env_pctl)))

    # --- 预处理去噪 ---
    roi_denoised = _denoise_heat(roi_patch)

    # --- 三判据计算 ---
    abnormal = False
    try:
        score_a, d_a = _warmth_distance_score(roi_mean, env_cold)
    except Exception as e:
        score_a, d_a, abnormal = 0.0, {"error": str(e)}, True
    try:
        score_b, d_b = _cold_seam_depth_score(roi_denoised, roi_mean, roi_std)
    except Exception as e:
        score_b, d_b, abnormal = True, {"error": str(e)}, True
    try:
        score_c, d_c = _cold_region_score(roi_denoised, roi_mean)
    except Exception as e:
        score_c, d_c, abnormal = 0.0, {"error": str(e)}, True

    # --- 融合判定 ---
    final_score = (weights[0] * score_a + weights[1] * score_b + weights[2] * score_c)
    is_open = bool(final_score > open_thr) or abnormal

    # 三判据一致性 → 置信度
    agree = sum([score_a > 0.5, score_b > 0.5, score_c > 0.5])
    if abnormal:
        confidence = "异常"
    elif is_open:
        confidence = "高" if agree >= 2 else ("中" if agree == 1 else "偏低")
    else:
        # 关闭判定：离阈值越远越自信
        margin = open_thr - final_score
        confidence = "高" if margin > 0.3 else ("中" if margin > 0.15 else "偏低")

    detail = {
        "mode": "industrial",
        "abnormal": abnormal,
        "roi_mean": roi_mean,
        "roi_std": roi_std,
        "env_cold": env_cold,
        "score_a": float(score_a),
        "score_b": float(score_b),
        "score_c": float(score_c),
        "final_score": float(final_score),
        "open_threshold": open_thr,
        "weights": weights,
        "detail_a": d_a,
        "detail_b": d_b,
        "detail_c": d_c,
        "confidence": confidence,
        "roi_area": (ix2 - ix1) * (iy2 - iy1),
    }
    return is_open, detail


def detect_open_state(thermal_img):
    """
    一站式判定：自动定位冷缝 ROI → 工业级多判据融合。

    返回 (is_open, detail)，detail 内含 roi / seam_info / 三判据分数。
    """
    roi, seam_info = auto_find_seam(thermal_img)
    is_open, detail = analyze_thermal_industrial(thermal_img, roi)
    detail["roi"] = roi
    detail["seam_info"] = seam_info
    return is_open, detail


def annotate_frame(frame, is_open, detail):
    """在红外帧上画 ROI 框 + 冷缝竖线 + 顶部判定横幅，返回标注图"""
    annotated = frame.copy()
    roi = detail.get("roi")
    score = detail.get("final_score", 0.0)
    thr = detail.get("open_threshold", INDUSTRIAL_OPEN_SCORE_THRESHOLD)
    color = (0, 0, 255) if is_open else (0, 220, 0)

    if roi:
        x1, y1, x2, y2 = roi
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(annotated, "OPEN" if is_open else "CLOSED", (x1, max(y1 - 10, 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        cv2.putText(annotated, f"score={score:.3f} thr={thr:.3f}",
                    (x1, min(y2 + 30, annotated.shape[0] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 冷缝位置竖线（cyan），现场一眼能看出算法把缝定位在哪
        seam = detail.get("seam_info") or {}
        if seam.get("seam_center") is not None:
            sc = int(seam["seam_center"])
            cv2.line(annotated, (sc, y1), (sc, y2), (255, 255, 0), 1)
            cv2.putText(annotated, f"seam {seam.get('seam_center_ratio', 0):.0%}",
                        (sc + 3, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # 顶部横幅
    banner_h = 44
    banner = np.full((banner_h, annotated.shape[1], 3), 30, dtype=np.uint8)
    text = f"{'OPEN 窗户打开' if is_open else 'CLOSED 窗户关闭'}"
    text += f"   score={score:.3f}  thr={thr:.3f}"
    if detail.get("abnormal"):
        text += "  [ABNORMAL]"
    cv2.putText(banner, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 255) if is_open else (0, 220, 0), 2)
    return np.vstack([banner, annotated])


# ============================================================
# 插件主体
# ============================================================
class DoorWindowPlugin(BaseVisionPlugin):
    """窗户开关状态检测：红外伪彩多判据融合 → 窗户打开/关闭"""

    def __init__(self, enable_auto_capture=False, frame_source=None,
                 capture_url=None, **kwargs):
        self._name = "door_window"
        self.frame_source = frame_source
        self.enable_auto_capture = enable_auto_capture

        # 红外 RTSP 地址：本算法吃红外帧，共享可见光帧不能替代，
        # 所以这里始终自开一路红外流（frame_source 仅在红外流未就绪时兜底）。
        self.capture_url = capture_url or self._default_infrared_url()

        self.cap = None
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.running = False
        self.capture_thread = None

        # 自动抓拍 / 报警
        self.auto_capture_running = False
        self.auto_capture_thread = None
        self.last_capture_time = 0
        try:
            from config import AUTO_CAPTURE_COOLDOWN as _cd
            self.auto_capture_interval = _cd
            self.alarm_cooldown = _cd
        except Exception:
            self.auto_capture_interval = 30
            self.alarm_cooldown = 30
        self.last_alarm_time = 0

        # 实时预览
        self.preview_running = False
        self.preview_thread = None

        self._start_capture_thread()

        if self.enable_auto_capture:
            self.start_auto_capture()

        print(f"✅ DoorWindowPlugin 初始化完成（窗户开关检测，红外流: {self.capture_url}）")

    # ==================== 工具方法 ====================

    @staticmethod
    def _default_infrared_url():
        """默认红外 RTSP：云卓 C12PRO 双光模式用红外流，其余回退可见光子码流"""
        try:
            from config import CAMERA_MODE, C12PRO_INFRARED_URL
            if CAMERA_MODE == "c12pro_dual" and C12PRO_INFRARED_URL:
                return C12PRO_INFRARED_URL
        except Exception:
            pass
        try:
            from config import PTZ_RTSP_SUB
            return PTZ_RTSP_SUB
        except Exception:
            return ""

    @property
    def name(self):
        return self._name

    # ==================== 红外拉流 ====================

    def _start_capture_thread(self):
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

    def _capture_loop(self):
        if not self.capture_url:
            print("⚠️ 未配置红外 RTSP 地址，窗户开关检测将只能使用传入帧")
            self.running = False
            return
        try:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            self.cap = cv2.VideoCapture(self.capture_url, cv2.CAP_FFMPEG)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.cap.isOpened():
                print(f"❌ 无法打开红外视频流: {self.capture_url}")
                self.cap = None
                self.running = False
                return
            print(f"📡 红外流已接入: {self.capture_url}")
        except Exception as e:
            print(f"⚠️ 红外视频流打开异常: {e}")
            self.cap = None
            self.running = False
            return

        while self.running:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue
            with self.frame_lock:
                self.latest_frame = frame.copy()
            time.sleep(0.02)

        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass

    def _infrared_frame(self):
        """取最新红外帧；没有则返回 None"""
        if self.latest_frame is not None:
            with self.frame_lock:
                return self.latest_frame.copy()
        return None

    def capture_frame(self):
        """获取当前帧：优先红外流，其次共享帧（离线/调试兜底）"""
        f = self._infrared_frame()
        if f is not None:
            return f
        if self.frame_source is not None:
            return self.frame_source()
        return None

    # ==================== 时序稳定判定 ====================

    def _sample_frames(self, frame):
        """
        采集用于时序确认的样本帧。

        巡检点执行器每个巡检点只调一次 infer()，靠跨帧累计永远攒不够帧数，
        所以改成在一次 infer() 内部连续采样 STABLE_FRAMES 帧红外图（按时间间隔取），
        要求全部判"打开"才确认——既保留抗单帧热噪，又能在单次调用内出结论。
        红外流未就绪时退回传入的单帧（离线/图片调试场景）。
        """
        if self._infrared_frame() is None:
            return [frame] if frame is not None else []

        interval = STABLE_SECONDS / (STABLE_FRAMES - 1) if STABLE_FRAMES > 1 else 0.0
        samples = []
        for i in range(STABLE_FRAMES):
            if i > 0 and interval > 0:
                time.sleep(interval)
            f = self._infrared_frame()
            if f is None:
                break
            samples.append(f)
        return samples

    # ==================== 核心推理 ====================

    def infer(self, frame):
        """
        窗户开关状态判断。

        在一次调用内连续采样 STABLE_FRAMES 帧红外图（红外流未就绪时用传入帧），
        全部判"打开"才确认——巡检点每个点只调一次 infer()，跨帧累计攒不够帧数。

        返回: (result_text, annotated_img, anomaly_list)
        """
        if frame is None:
            return "无图像", None, []

        t0 = time.time()

        samples = self._sample_frames(frame)
        if not samples:
            return "无图像", None, []

        results = []
        for s in samples:
            try:
                results.append(detect_open_state(s))
            except Exception as e:
                total_ms = (time.time() - t0) * 1000
                print(f"⚡ 窗户开关检测 耗时: {total_ms:.0f}ms | 推理异常: {e}")
                return f"窗户开关检测异常: {e}", frame, []

        # 全部样本都判"打开"才确认（任一帧判关闭即视为关闭，避免抖动误报）
        is_open = all(r[0] for r in results)
        detail = results[-1][1]   # 标注/文本用最后一帧的详情
        thermal = samples[-1]
        confirmed = is_open and len(results) >= STABLE_FRAMES

        annotated = annotate_frame(thermal, is_open, detail)

        anomaly_list = ["窗户打开"] if confirmed else []
        score = detail.get("final_score", 0.0)
        confidence = detail.get("confidence", "-")
        seam = detail.get("seam_info") or {}

        if confirmed:
            result_text = f"窗户打开（{len(results)}帧一致，融合分数{score:.3f}，置信度{confidence}）"
        elif is_open:
            result_text = (f"疑似窗户打开（采样{len(results)}/{STABLE_FRAMES}帧，融合分数{score:.3f}）")
        else:
            result_text = f"窗户关闭（融合分数{score:.3f}，置信度{confidence}）"
        result_text += f"，冷缝{'已定位' if seam.get('found') else '未检出'}"

        total_ms = (time.time() - t0) * 1000
        print(f"⚡ 窗户开关检测 耗时: {total_ms:.0f}ms | {result_text}")

        # infer() 只做纯推理，pass/fail 音频由调用方（自主抓拍循环 / 巡检点执行器）各自控制
        return result_text, annotated, anomaly_list

    # ==================== 工具方法 ====================

    def save_photo(self, frame, suffix="window_open"):
        if not os.path.exists(IMAGES_DIR):
            os.makedirs(IMAGES_DIR)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"door_window_{suffix}_{timestamp}.jpg"
        filepath = os.path.join(IMAGES_DIR, filename)

        # 等比缩放只缩不放（对齐 config.SNAPSHOT_QUALITY，4:3 相机缩到宽 720 即 720×540）
        try:
            from config import SNAPSHOT_QUALITY as _sq
        except Exception:
            _sq = {}
        jpeg_quality = int(_sq.get("jpeg_quality", 100))
        if _sq.get("enabled", False) and frame is not None:
            target_w = int(_sq.get("width", 720))
            h, w = frame.shape[:2]
            if 0 < target_w < w:
                scale = target_w / w
                frame = cv2.resize(frame, (target_w, max(1, int(h * scale))),
                                   interpolation=cv2.INTER_AREA)

        cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        print(f"📸 照片已保存: {filepath} ({frame.shape[1]}x{frame.shape[0]}, 质量{jpeg_quality})")
        return filepath

    # ==================== 实时预览 ====================

    def start_preview(self):
        if self.preview_running:
            return
        self.preview_running = True
        self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self.preview_thread.start()
        print("✅ 窗户开关检测预览已启动")

    def stop_preview(self):
        self.preview_running = False

    def _preview_loop(self):
        try:
            cv2.namedWindow("窗户开关检测实时画面", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("窗户开关检测实时画面", 960, 540)
        except Exception as e:
            print(f"⚠️ 无法创建预览窗口: {e}")
            self.preview_running = False
            return

        while self.running and self.preview_running:
            try:
                frame = self.capture_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                result_text, annotated_img, anomaly_list = self.infer(frame)
                if annotated_img is not None:
                    cv2.imshow("窗户开关检测实时画面", annotated_img)

                    if anomaly_list:
                        now = time.time()
                        if now - self.last_alarm_time >= self.alarm_cooldown:
                            self.save_photo(frame, "preview_window_open")
                            self.last_alarm_time = now

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.preview_running = False
                    break
            except Exception as e:
                print(f"⚠️ 预览线程异常: {e}")
                time.sleep(0.5)

        cv2.destroyWindow("窗户开关检测实时画面")
        cv2.waitKey(1)
        print("🛑 窗户开关检测预览已停止")

    # ==================== 自动抓拍 ====================

    def start_auto_capture(self):
        self.enable_auto_capture = True
        if self.auto_capture_running:
            return
        self.auto_capture_running = True
        self.auto_capture_thread = threading.Thread(target=self._auto_capture_loop, daemon=True)
        self.auto_capture_thread.start()
        print("✅ 自动抓拍已启动（窗户开关检测）")

    def stop_auto_capture(self):
        self.enable_auto_capture = False
        self.auto_capture_running = False
        print("🛑 自动抓拍已停止")

    def _auto_capture_loop(self):
        while self.auto_capture_running:
            try:
                now = time.time()
                if now - self.last_capture_time < self.auto_capture_interval:
                    time.sleep(1)
                    continue

                frame = self.capture_frame()
                if frame is None:
                    time.sleep(1)
                    continue

                result_text, annotated, anomaly_list = self.infer(frame)

                # 自主抓拍 fail 音频由 auto_capture_executor 统一播报（检测到异常时播，正常不播）
                if anomaly_list:
                    original_path = self.save_photo(frame, "window_open")
                    annotated_path = (self.save_photo(annotated, "window_open_anno")
                                      if annotated is not None else None)
                    from task.auto_capture_executor import upload_capture
                    upload_capture(self._name, result_text, anomaly_list,
                                   original_path, annotated_path)
                    self.last_capture_time = now

            except Exception as e:
                print(f"⚠️ 自动抓拍异常: {e}")
                time.sleep(1)

    def close(self):
        self.running = False
        self.preview_running = False
        self.auto_capture_running = False

        if self.capture_thread:
            self.capture_thread.join(timeout=3)
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        print("✅ DoorWindowPlugin 已关闭")
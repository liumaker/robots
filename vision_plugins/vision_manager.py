"""视觉算法管理器 - 统一管理所有视觉插件，多算法并行运行

最近修改：2026-10-14
  - 移除视觉插件所有报警器（BJQController/YX02S_Alarm）调用，_trigger_alarm 方法整体删除
  - PATROL_MODE 即"自主抓拍模式总开关"，控制所有视觉插件的抓拍+上传
  - 单个插件开关受总开关约束：总开关关闭时，即便插件 enabled=True 也不抓拍
  - 新增 CAMERA_MODE 支持，自动切换海康/云卓视频源
"""
import cv2
import threading
import time
import os

import config as _cfg

def _get_cfg(name, default):
    return getattr(_cfg, name, default)

CAMERA_MODE = _get_cfg("CAMERA_MODE", "hikvision_front")
C12PRO_VISIBLE_URL = _get_cfg("C12PRO_VISIBLE_URL", "")
PTZ_RTSP_SUB = _get_cfg("PTZ_RTSP_SUB", "")
PTZ_RTSP_MAIN = _get_cfg("PTZ_RTSP_MAIN", "")
VISION_SAVE_PATH = _get_cfg("VISION_SAVE_PATH", "./snapshots")
PATROL_MODE = _get_cfg("PATROL_MODE", False)
ENABLE_PEDESTRIAN_ZONE = _get_cfg("ENABLE_PEDESTRIAN_ZONE", False)
ENABLE_FALL_DETECTION = _get_cfg("ENABLE_FALL_DETECTION", False)
ENABLE_LICENSE_PLATE = _get_cfg("ENABLE_LICENSE_PLATE", False)
ENABLE_METER_READING = _get_cfg("ENABLE_METER_READING", True)
ENABLE_HANDWRITING_OCR = _get_cfg("ENABLE_HANDWRITING_OCR", False)
ENABLE_POINTER_METER_READING = _get_cfg("ENABLE_POINTER_METER_READING", False)
ENABLE_ANALOG_CLOCK_READING = _get_cfg("ENABLE_ANALOG_CLOCK_READING", False)
ENABLE_DIGITAL_CLOCK_READING = _get_cfg("ENABLE_DIGITAL_CLOCK_READING", False)
READING_TASK_TYPES = _get_cfg("READING_TASK_TYPES", {
    "pointer_meter_reading": {"plugin": "pointer_meter_reading"},
    "analog_clock_reading": {"plugin": "analog_clock_reading"},
    "digital_clock_reading": {"plugin": "digital_clock_reading"},
})
ENABLE_FIRE_DOOR = _get_cfg("ENABLE_FIRE_DOOR", False)
ENABLE_DOOR_STATUS = _get_cfg("ENABLE_DOOR_STATUS", False)
ENABLE_WINDOW_STATUS = _get_cfg("ENABLE_WINDOW_STATUS", False)
ENABLE_TRASH_BIN = _get_cfg("ENABLE_TRASH_BIN", False)
ENABLE_NO_SMOKING = _get_cfg("ENABLE_NO_SMOKING", False)
ENABLE_SAFETY_HELMET = _get_cfg("ENABLE_SAFETY_HELMET", False)
ENABLE_EQUIPMENT_STATUS = _get_cfg("ENABLE_EQUIPMENT_STATUS", False)
ENABLE_FIRE_EXTINGUISHER = _get_cfg("ENABLE_FIRE_EXTINGUISHER", False)
ENABLE_SAFETY_CHECK = _get_cfg("ENABLE_SAFETY_CHECK", False)
ENABLE_FIRE_DETECTION = _get_cfg("ENABLE_FIRE_DETECTION", False)
ENABLE_SMOKE_PERSON = _get_cfg("ENABLE_SMOKE_PERSON", False)
SMOKE_PERSON_WEIGHTS = _get_cfg(
    "SMOKE_PERSON_WEIGHTS",
    "./vision_plugins/smoke_person/models/smoking_person_yolo26s.pt",
)
SMOKE_PERSON_CONFIDENCE = _get_cfg("SMOKE_PERSON_CONFIDENCE", 0.35)
SMOKE_PERSON_IOU = _get_cfg("SMOKE_PERSON_IOU", 0.45)
SMOKE_PERSON_DEVICE = _get_cfg("SMOKE_PERSON_DEVICE", "0")
SMOKE_PERSON_MAX_DIST = _get_cfg("SMOKE_PERSON_MAX_DIST", 0.2)
SMOKE_PERSON_EVIDENCE_CLASSES = _get_cfg(
    "SMOKE_PERSON_EVIDENCE_CLASSES", ("Cigarette",)
)
ENABLE_PUDDLE_DETECTION = _get_cfg("ENABLE_PUDDLE_DETECTION", False)
ENABLE_VEST = _get_cfg("ENABLE_VEST", False)
VEST_WEIGHTS = _get_cfg("VEST_WEIGHTS", "./vision_plugins/vest/models/best.pt")
VEST_CONFIDENCE = _get_cfg("VEST_CONFIDENCE", 0.35)
VEST_IOU = _get_cfg("VEST_IOU", 0.45)
VEST_DEVICE = _get_cfg("VEST_DEVICE", "0")
ENABLE_LIQUID_LEVEL = _get_cfg("ENABLE_LIQUID_LEVEL", False)
ENABLE_LEAKAGE = _get_cfg("ENABLE_LEAKAGE", False)
ENABLE_ILLEGAL_PARKING = _get_cfg("ENABLE_ILLEGAL_PARKING", False)
ENABLE_TRASH_DETECTION = _get_cfg("ENABLE_TRASH_DETECTION", False)
ENABLE_DOOR_WINDOW = _get_cfg("ENABLE_DOOR_WINDOW", False)
ENABLE_CORRIDOR_CLUTTER = _get_cfg("ENABLE_CORRIDOR_CLUTTER", False)
ENABLE_GENERAL_OBJECT_DETECTION = _get_cfg("ENABLE_GENERAL_OBJECT_DETECTION", False)
ENABLE_GENERIC_QR_CODE = _get_cfg("ENABLE_GENERIC_QR_CODE", False)
ENABLE_PARCEL_PLACEMENT = _get_cfg("ENABLE_PARCEL_PLACEMENT", False)
ENABLE_FENCE_GAP = _get_cfg("ENABLE_FENCE_GAP", False)
FALL_VERIFY_MIN_SCORE = _get_cfg("FALL_VERIFY_MIN_SCORE", 3.0)
METER_TASK_TYPES = _get_cfg("METER_TASK_TYPES", {"plate_recognition": {"cn": "车牌识别"}})


class VisionManager:
    """
    视觉算法管理器
    - 开机加载所有模型
    - 多算法并行运行，每个算法可独立开关
    - 预览画面融合所有已启用算法的检测结果
    """

    def __init__(self, rtsp_url=None):
        if rtsp_url is None:
            rtsp_url = C12PRO_VISIBLE_URL if CAMERA_MODE == "c12pro_dual" else PTZ_RTSP_SUB
        self.rtsp_url = rtsp_url
        self.plugins = {}
        self.plugin_enabled = {}
        self._on_demand_plugins = set()
        self.configured_capture_plugins = set()  # 按需加载的插件名（区别于启动时加载的）
        self.capture_workers = {}

        # 自主抓拍模式总开关（控制所有视觉插件的抓拍+上传），从config读取初始值
        try:
            from config import PATROL_MODE
            self.patrol_mode = PATROL_MODE
        except Exception:
            self.patrol_mode = False

        self.preview_running = False
        self.preview_thread = None

        self.cap = None
        self.latest_frame = None
        self.frame_lock = None
        self.capture_running = False
        self.capture_thread = None

        print("\n【视觉管理器】开始加载所有模型...")

        # 视觉抓拍算法注册表：每个算法一个独立包，是否启用由 config 统一开关控制
        # 与 PATROL_MODE（自主抓拍模式总开关：抓拍+上传）配合，两者皆 True 才真正工作
        import importlib
        self.plugin_registry = [
            {
                "key": "pedestrian_zone",
                "module": "vision_plugins.pedestrian_zone",
                "class": "ViolationDetectorPlugin",
                "enabled": ENABLE_PEDESTRIAN_ZONE,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "fall",
                "module": "vision_plugins.fall_detection",
                "class": "FallDetectionPlugin",
                "enabled": ENABLE_FALL_DETECTION,
                "kwargs": {"enable_auto_capture": False,
                           "verify_min_score": FALL_VERIFY_MIN_SCORE,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "license_plate",
                "module": "vision_plugins.license_plate",
                "class": "LicensePlatePlugin",
                "enabled": ENABLE_LICENSE_PLATE,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "meter_reading",
                "module": "vision_plugins.meter_reading",
                "class": "OcrPlugin",
                "enabled": ENABLE_METER_READING,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "handwriting_ocr",
                "module": "vision_plugins.handwriting_ocr",
                "class": "HandwritingOcrPlugin",
                "enabled": ENABLE_HANDWRITING_OCR,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "pointer_meter_reading",
                "module": "vision_plugins.pointer_meter_reading",
                "class": "PointerMeterReadingPlugin",
                "enabled": ENABLE_POINTER_METER_READING,
                "capture_mode": "worker",
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "analog_clock_reading",
                "module": "vision_plugins.analog_clock_reading",
                "class": "AnalogClockReadingPlugin",
                "enabled": ENABLE_ANALOG_CLOCK_READING,
                "capture_mode": "worker",
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "digital_clock_reading",
                "module": "vision_plugins.digital_clock_reading",
                "class": "DigitalClockReadingPlugin",
                "enabled": ENABLE_DIGITAL_CLOCK_READING,
                "capture_mode": "worker",
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "fire_door",
                "module": "vision_plugins.fire_door",
                "class": "DoorStatusPlugin",
                "enabled": ENABLE_FIRE_DOOR,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "door_status",
                "module": "vision_plugins.door_status",
                "class": "DoorStatusPlugin",
                "enabled": ENABLE_DOOR_STATUS,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "window_status",
                "module": "vision_plugins.window_status",
                "class": "WindowStatusPlugin",
                "enabled": ENABLE_WINDOW_STATUS,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "trash_bin",
                "module": "vision_plugins.trash_bin",
                "class": "TrashBinPlugin",
                "enabled": ENABLE_TRASH_BIN,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "no_smoking",
                "module": "vision_plugins.no_smoking",
                "class": "NoSmokingPlugin",
                "enabled": ENABLE_NO_SMOKING,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "safety_helmet",
                "module": "vision_plugins.safety_helmet",
                "class": "SafetyHelmetPlugin",
                "enabled": ENABLE_SAFETY_HELMET,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "equipment_status",
                "module": "vision_plugins.equipment_status",
                "class": "DeviceStatusPlugin",
                "enabled": ENABLE_EQUIPMENT_STATUS,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "fire_extinguisher",
                "module": "vision_plugins.fire_extinguisher",
                "class": "FireExtinguisherPlugin",
                "enabled": ENABLE_FIRE_EXTINGUISHER,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "safety_check",
                "module": "vision_plugins.safety_check",
                "class": "SafetyCheckPlugin",
                "enabled": ENABLE_SAFETY_CHECK,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "fire_detection",
                "module": "vision_plugins.fire_detection",
                "class": "FireDetectionPlugin",
                "enabled": ENABLE_FIRE_DETECTION,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "smoke_person",
                "module": "vision_plugins.smoke_person.plugin",
                "class": "SmokePersonPlugin",
                "enabled": ENABLE_SMOKE_PERSON,
                "kwargs": {
                    "frame_source": self.capture_frame,
                    "weights": SMOKE_PERSON_WEIGHTS,
                    "device": SMOKE_PERSON_DEVICE,
                    "conf": SMOKE_PERSON_CONFIDENCE,
                    "iou": SMOKE_PERSON_IOU,
                    "smoker_max_dist": SMOKE_PERSON_MAX_DIST,
                    "evidence_classes": SMOKE_PERSON_EVIDENCE_CLASSES,
                },
            },
            {
                "key": "vest",
                "module": "vision_plugins.vest",
                "class": "VestDetectionPlugin",
                "enabled": ENABLE_VEST,
                "kwargs": {
                    "weights": VEST_WEIGHTS,
                    "conf": VEST_CONFIDENCE,
                    "iou": VEST_IOU,
                    "device": VEST_DEVICE,
                    "frame_source": self.capture_frame,
                },
            },
            {
                "key": "puddle_detection",
                "module": "vision_plugins.puddle_detection",
                "class": "PuddleDetectionPlugin",
                "enabled": ENABLE_PUDDLE_DETECTION,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "liquid_level",
                "module": "vision_plugins.liquid_level",
                "class": "LiquidLevelPlugin",
                "enabled": ENABLE_LIQUID_LEVEL,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "leakage",
                "module": "vision_plugins.leakage",
                "class": "LeakagePlugin",
                "enabled": ENABLE_LEAKAGE,
                "kwargs": {"frame_source": self.capture_frame},
            },
            {
                "key": "illegal_parking",
                "module": "vision_plugins.illegal_parking",
                "class": "IllegalParkingPlugin",
                "enabled": ENABLE_ILLEGAL_PARKING,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "trash_detection",
                "module": "vision_plugins.trash_detection",
                "class": "TrashDetectionPlugin",
                "enabled": ENABLE_TRASH_DETECTION,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "parcel_placement",
                "module": "vision_plugins.parcel_placement",
                "class": "ParcelPlacementPlugin",
                "enabled": ENABLE_PARCEL_PLACEMENT,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "fence_gap",
                "module": "vision_plugins.fence_gap",
                "class": "FenceGapPlugin",
                "enabled": ENABLE_FENCE_GAP,
                "kwargs": {"enable_auto_capture": False,
                           "frame_source": self.capture_frame},
            },
            {
                "key": "door_window",
                "module": "vision_plugins.door_window",
                "class": "DoorWindowPlugin",
                "enabled": ENABLE_DOOR_WINDOW,
                # 本算法吃红外热成像帧，共享帧是可见光，所以不注入 frame_source，
                # 由插件自己开一路红外 RTSP
                "kwargs": {"enable_auto_capture": False},
            },
            {
                "key": "corridor_clutter",
                "module": "vision_plugins.corridor_clutter",
                "class": "CorridorClutterPlugin",
                "enabled": ENABLE_CORRIDOR_CLUTTER,
                "kwargs": {
                "enable_auto_capture": False,
                "frame_source": self.capture_frame },
            },
            {
                "key": "general_object_detection",
                "module": "vision_plugins.general_object_detection",
                "class": "GeneralObjectDetectionPlugin",
                "enabled": ENABLE_GENERAL_OBJECT_DETECTION,
                "capture_mode": "worker",
                "kwargs": {
                "enable_auto_capture": False,
                "frame_source": self.capture_frame },
            },
            {
                "key": "generic_qr",
                "module": "vision_plugins.generic_qr",
                "class": "GenericQrCodePlugin",
                "enabled": ENABLE_GENERIC_QR_CODE,
                "kwargs": {"frame_source": self.capture_frame},
            },
        ]

        for spec in self.plugin_registry:
            # config 里 ENABLE_xxx=False 的插件不在启动时加载，但仍注册在 registry 中
            # 巡检任务执行时可通过 load_plugin() 按需加载，用完 unload_plugin() 释放显存
            if not spec["enabled"]:
                print(f"  ⏸️ {spec['key']} 插件未启动时加载（config 开关为 False，巡检时按需加载）")
                continue
            try:
                self._load_plugin_from_spec(spec)
            except Exception as e:
                print(f"  ⚠️ {spec['key']} 插件加载失败: {e}")

        # 启动统一视频采集线程（共享一路RTSP）
        self._start_capture_thread()

        enabled_count = sum(1 for v in self.plugin_enabled.values() if v)
        print(f"\n【视觉管理器】加载完成，共 {len(self.plugins)} 个插件，已启用 {enabled_count} 个")

        # 根据config中的PATROL_MODE初始化自主抓拍模式
        if self.patrol_mode:
            print("📋 config.py PATROL_MODE=True，自动开启自主抓拍模式")
            self.set_patrol_mode(True)

    # 子码流连续无帧达到本次数，自动降级到主码流（部分海康相机子码流默认不开或分辨率极低）
    NO_FRAME_FALLBACK_THRESHOLD = 100

    def _start_capture_thread(self):
        self.frame_lock = threading.Lock()
        self.capture_running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

    def _try_open(self, url):
        """打开一路 RTSP。
        - 两种相机都优先 OpenCV VideoCapture（内嵌 ffmpeg 库，无 stdout 管道 IO，低 CPU）
        - 失败时云卓回退 FFmpeg 子进程解码（兼容 H.265 / OpenCV 不支持的码流）
        """
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(5):
                r, _ = cap.read()
                if r:
                    print(f"✅ OpenCV VideoCapture 已就绪: {url}")
                    return cap
                time.sleep(0.1)
        try:
            cap.release()
        except Exception:
            pass

        if CAMERA_MODE == "c12pro_dual":
            try:
                from streaming.c12pro_streamer import C12ProVideoStreamer
                cap = C12ProVideoStreamer(url, name="VisionManager")
                deadline = time.time() + 5
                while time.time() < deadline:
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        print(f"✅ FFmpeg 子进程解码已就绪（OpenCV 失败回退）: {url}")
                        return cap
                    time.sleep(0.1)
                cap.release()
            except Exception as e:
                print(f"⚠️ FFmpeg 子进程解码失败: {e}")
        return None

    def _capture_loop(self):
        """共享拉流：海康优先子码流、自动降级主码流；云卓走自身 URL；中途断流自动重连。"""
        url_order = [self.rtsp_url]
        if CAMERA_MODE == "hikvision_front":
            try:
                from config import PTZ_RTSP_MAIN
                if PTZ_RTSP_MAIN and PTZ_RTSP_MAIN not in url_order:
                    url_order.append(PTZ_RTSP_MAIN)
            except Exception:
                pass

        self.cap = None
        current_url_idx = 0
        no_frame_count = 0
        last_none_log = 0.0

        while self.capture_running:
            # ---- 还没开流 / 需要重连 ----
            if self.cap is None:
                url = url_order[current_url_idx % len(url_order)]
                self.cap = self._try_open(url)
                if self.cap is None:
                    t = time.time()
                    if t - last_none_log > 5:
                        last_none_log = t
                        next_url_hint = url_order[(current_url_idx + 1) % len(url_order)]
                        print(f"❌ 无法打开视频流: {url}（下次尝试: {next_url_hint}）")
                    current_url_idx += 1
                    for _ in range(10):
                        if not self.capture_running:
                            break
                        time.sleep(0.2)
                    continue
                else:
                    print(f"✅ 已接入视频流: {url}")
                    no_frame_count = 0

            # ---- 读帧 ----
            ret, frame = self.cap.read()
            if not ret:
                no_frame_count += 1
                time.sleep(0.05)
                # 子码流长时间没帧 → 降级主码流
                if no_frame_count >= self.NO_FRAME_FALLBACK_THRESHOLD and len(url_order) > 1 and current_url_idx % len(url_order) == 0:
                    print(f"⚠️ 子码流连续 {no_frame_count} 次读不到帧，自动降级到主码流: {url_order[1]}")
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    current_url_idx = 1
                    no_frame_count = 0
                    continue
                # 任何 URL 长时间无有效帧 → 全链路重连（切回子码流）
                if no_frame_count >= self.NO_FRAME_FALLBACK_THRESHOLD * 3:
                    print(f"⚠️ 长时间无有效帧，全链路重连...")
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    current_url_idx = 0
                    no_frame_count = 0
                    time.sleep(1)
                continue

            no_frame_count = 0
            with self.frame_lock:
                self.latest_frame = frame.copy()
                self.frame_ts = time.time()
            time.sleep(0.02)

        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass

    def capture_frame(self):
        if self.latest_frame is not None:
            with self.frame_lock:
                return self.latest_frame.copy()
        return None

    def get_latest_frame_info(self):
        """给外部模块看共享帧是否就绪、尺寸多大，不复制数据"""
        with self.frame_lock:
            f = self.latest_frame
            if f is None:
                return {"ok": False, "shape": None, "timestamp": self.frame_ts if hasattr(self, "frame_ts") else None}
            h, w = f.shape[:2]
            return {"ok": True, "width": w, "height": h, "shape": f.shape,
                    "timestamp": getattr(self, "frame_ts", None)}

    # ==================== 插件按需加载/卸载（巡检任务时用） ====================

    def _load_plugin_from_spec(self, spec, on_demand=False):
        """从 registry spec 加载插件（import + 实例化 + 加载模型）"""
        import importlib
        mod = importlib.import_module(spec["module"])
        PluginClass = getattr(mod, spec["class"])
        self.plugins[spec["key"]] = PluginClass(**spec["kwargs"])
        self.plugin_enabled[spec["key"]] = True
        if on_demand:
            self._on_demand_plugins.add(spec["key"])
        print(f"  ✅ {spec['key']} 插件已加载{'（按需）' if on_demand else ''}")

    def load_plugin(self, name):
        """按需加载插件（懒加载模型，释放显存时调 unload_plugin）

        :param name: 插件名 (str)，如 'violation' / 'meter_ocr'
        :return: True=加载成功/已加载, False=加载失败
        """
        if name in self.plugins:
            return True  # 已加载
        spec = next((s for s in self.plugin_registry if s["key"] == name), None)
        if not spec:
            print(f"⚠️ 插件 {name} 未在注册表中，无法加载")
            return False
        try:
            self._load_plugin_from_spec(spec, on_demand=True)
            return True
        except Exception as e:
            print(f"  ⚠️ {name} 插件按需加载失败: {e}")
            return False

    def _start_capture_worker(self, name):
        """为没有自带抓拍线程的按需插件启动统一推理 Worker。"""
        plugin = self.plugins.get(name)
        if plugin is None:
            return False
        worker = self.capture_workers.get(name)
        if worker is None or worker.closed:
            from task.auto_capture_executor import RecognitionCaptureWorker
            worker = RecognitionCaptureWorker(
                plugin,
                lambda frame, plugin_name=name: self.infer_with_plugin(
                    plugin_name, frame
                ),
            )
            self.capture_workers[name] = worker
        worker.start()
        return True

    def _stop_capture_worker(self, name):
        worker = self.capture_workers.get(name)
        if worker is not None:
            worker.stop()

    def unload_plugin(self, name):
        """卸载插件，释放显存/CPU

        :param name: 插件名 (str)
        """
        if name not in self.plugins:
            return
        worker = self.capture_workers.pop(name, None)
        if worker is not None:
            worker.close()
        try:
            self.plugins[name].close()
            del self.plugins[name]
            self.plugin_enabled[name] = False
            self._on_demand_plugins.discard(name)
            print(f"  🛑 {name} 插件已卸载（释放显存）")
        except Exception as e:
            print(f"  ⚠️ {name} 插件卸载失败: {e}")

    def list_plugins(self):
        return list(self.plugins.keys())

    def get_active_plugin(self):
        """返回当前已启用的第一个插件（兼容旧代码调用）"""
        for name, enabled in self.plugin_enabled.items():
            if enabled and name in self.plugins:
                return self.plugins[name]
        # 没有启用的插件就返回第一个
        if self.plugins:
            return next(iter(self.plugins.values()))
        return None

    def is_plugin_enabled(self, plugin_name):
        return self.plugin_enabled.get(plugin_name, False)

    def _uses_capture_worker(self, plugin_name):
        """返回插件是否使用统一抓拍/推理 Worker。"""
        spec = next(
            (item for item in self.plugin_registry
             if item["key"] == plugin_name),
            None,
        )
        return bool(spec and spec.get("capture_mode") == "worker")

    def set_plugin_enabled(self, plugin_name, enabled):
        if plugin_name in self.plugins:
            self.plugin_enabled[plugin_name] = enabled
            # 单个插件开关受总开关约束：
            #   - 关闭插件 → 停止该插件抓拍
            #   - 开启插件 → 仅当自主抓拍总开关(self.patrol_mode)为 True 时才启动抓拍，
            #                 总开关关闭时只标记 enabled，等总开关开启时再启动
            try:
                plugin = self.plugins[plugin_name]
                if enabled:
                    if (
                        self.patrol_mode
                        and (
                            plugin_name in self.configured_capture_plugins
                            or self._uses_capture_worker(plugin_name)
                        )
                    ):
                        if not self._start_capture_worker(plugin_name):
                            raise RuntimeError(
                                f"{plugin_name} 抓拍 Worker 启动失败"
                            )
                        print(f"【视觉管理器】{plugin_name} 开启（自动抓拍已同步开启）")
                    elif self.patrol_mode and hasattr(plugin, 'start_auto_capture'):
                        plugin.start_auto_capture()
                        print(f"【视觉管理器】{plugin_name} 开启（自动抓拍已同步开启）")
                    else:
                        print(f"【视觉管理器】{plugin_name} 开启（自主抓拍总开关关闭，抓拍暂不启动）")
                else:
                    if plugin_name in self.capture_workers:
                        self._stop_capture_worker(plugin_name)
                    elif hasattr(plugin, 'stop_auto_capture'):
                        plugin.stop_auto_capture()
                    print(f"【视觉管理器】{plugin_name} 关闭（自动抓拍已同步关闭）")
            except Exception as e:
                print(f"⚠️ 插件 {plugin_name} 同步启停抓拍失败: {e}")
                return False
            return True
        return False

    def infer(self, frame, exclude_on_demand=True):
        """
        对所有已启用插件进行推理，融合结果
        :param exclude_on_demand: True=排除按需加载的插件（只跑启动时加载的），
                                   False=跑全部已加载插件
        返回: (result_text, annotated_img, anomaly_list)
        """
        if frame is None:
            return "无图像", None, []

        # 按需加载的插件（巡检 handler 专用），infer() 默认不跑这些，
        # 避免 DefaultHandler 误触发其他 handler 的插件
        on_demand = self._on_demand_plugins if exclude_on_demand else set()

        # 单遍推理：每个插件只调用 1 次（之前有两遍，白白浪费一半算力）
        # 用 annotated 传递给下一个插件，实现多算法叠加绘制
        annotated = frame.copy()
        all_anomalies = []
        all_result_texts = []

        for name, plugin in self.plugins.items():
            if name in on_demand:
                continue  # 跳过按需加载的插件
            if not self.plugin_enabled.get(name, False):
                continue
            try:
                result_text, plugin_annotated, anomaly_list = plugin.infer(annotated)
                if plugin_annotated is not None:
                    annotated = plugin_annotated
                all_result_texts.append(result_text)
                all_anomalies.extend(anomaly_list)
            except Exception as e:
                print(f"⚠️ 插件 {name} 推理异常: {e}")

        result_text = "；".join(all_result_texts) if all_result_texts else "无启用的算法"
        return result_text, annotated, all_anomalies

    def infer_with_plugin(self, plugin_name, frame):
        """
        只运行指定插件的推理（巡检 handler 按需调用，不跑全部插件）
        插件未加载时自动按需加载。

        :param plugin_name: 插件名 (str)，如 'violation' / 'meter_ocr'
        :param frame: 摄像头帧 (np.ndarray, BGR)
        :return: (result_text, annotated_img, anomaly_list)
                 插件不可用时返回 (None, None, None)
        """
        if plugin_name in ("license_plate", "plate_recognition"):
            return self.infer_task(frame, "plate_recognition")
        # 插件未加载 → 自动按需加载
        if plugin_name not in self.plugins:
            if not self.load_plugin(plugin_name):
                return None, None, None
        plugin = self.plugins.get(plugin_name)
        if not plugin:
            return None, None, None
        try:
            return plugin.infer(frame)
        except Exception as e:
            print(f"⚠️ 插件 {plugin_name} 推理异常: {e}")
            return f'推理异常: {e}', frame, []

    def infer_task(self, frame, task_type):
        if task_type == "parcel_placement":
            if frame is None:
                return "无图像", None, ["组合识别失败"]

            annotated = frame.copy()
            texts, anomalies = [], []
            for plugin_name in ("parcel_placement",):
                try:
                    # 楼道识别始终读取原图，避免快递框和文字干扰 Qwen。
                    plugin_input = (
                        frame.copy()
                        if plugin_name == "corridor_clutter"
                        else annotated
                    )
                    text, plugin_annotated, plugin_anomalies = (
                        self.infer_with_plugin(plugin_name, plugin_input)
                    )
                except Exception as exc:
                    text, plugin_annotated, plugin_anomalies = (
                        f"识别失败：{exc}", annotated, []
                    )

                if plugin_name == task_type:
                    result_text = text or "快递放置识别失败，需人工复核"
                    texts.append(result_text)
                    if "未发现" not in result_text:
                        anomalies.append(result_text)

                # 楼道插件没有框，不能让它返回的原图覆盖快递标注图。
                if plugin_name == "parcel_placement" and plugin_annotated is not None:
                    annotated = plugin_annotated

            return "；".join(texts), annotated, anomalies

        from config import METER_TASK_TYPES
        # 优先派发三个独立读数插件，不能落入通用 OCR 的任务分支。
        reading_task = READING_TASK_TYPES.get(task_type)
        if reading_task is not None:
            # New reading tasks must never report model/load errors as pass.
            try:
                result = self.infer_with_plugin(reading_task["plugin"], frame)
                if (not isinstance(result, tuple) or len(result) != 3
                        or not isinstance(result[0], str) or not result[0].strip()
                        or not isinstance(result[2], list)):
                    raise RuntimeError("读数插件不可用或返回格式错误")
                if result[0].startswith("推理异常:") and not result[2]:
                    raise RuntimeError(result[0])
                return result
            except Exception as exc:
                return f"读数识别失败: {exc}", frame, ["读数识别失败"]
        if task_type in ("plate_recognition", "license_plate"):
            # 临时走OCR：license_plate独立插件缺CUDA EP，先用meter_reading车牌正则兜底
            task_type = "plate_recognition"
            if "meter_reading" not in self.plugins:
                if not self.load_plugin("meter_reading"):
                    return None, None, None
            plugin = self.plugins["meter_reading"]
            try:
                return plugin.infer(frame, task_type=task_type)
            except Exception as exc:
                # Never fall back to unfiltered full-image OCR for a plate task.
                return "车牌识别失败", frame, ["车牌识别失败"]
        if task_type == "handwriting_ocr":
            return self.infer_with_plugin("handwriting_ocr", frame)
        if task_type in METER_TASK_TYPES:
            if "meter_reading" not in self.plugins:
                if not self.load_plugin("meter_reading"):
                    return None, None, None
            plugin = self.plugins["meter_reading"]
            try:
                return plugin.infer(frame, task_type=task_type)
            except TypeError:
                return plugin.infer(frame)
        return self.infer_with_plugin(task_type, frame)

    def start_preview(self):
        """开启预览（融合所有已启用算法的结果）"""
        if self.preview_running:
            return
        self.preview_running = True
        self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self.preview_thread.start()
        print("✅ 视觉预览已启动（多算法融合）")

    def stop_preview(self):
        self.preview_running = False

    def _preview_loop(self):
        # 固定预览帧率（5 FPS），避免推理太快饿死其他线程
        PREVIEW_FPS = 5
        frame_interval = 1.0 / PREVIEW_FPS
        last_time = 0

        try:
            cv2.namedWindow("巡检AI实时画面", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("巡检AI实时画面", 960, 540)
        except Exception as e:
            print(f"⚠️ 无法创建预览窗口: {e}")
            self.preview_running = False
            return

        while self.capture_running and self.preview_running:
            try:
                now = time.time()
                # 帧率节流：跑太快就 sleep，给自动抓拍/推流等线程留时间片
                if now - last_time < frame_interval:
                    time.sleep(0.01)
                    continue
                last_time = now

                frame = self.capture_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                result_text, annotated_img, anomaly_list = self.infer(frame)

                if annotated_img is not None:
                    cv2.imshow("巡检AI实时画面", annotated_img)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.preview_running = False
                    break
            except Exception as e:
                print(f"⚠️ 预览线程异常: {e}")
                time.sleep(0.5)

        cv2.destroyWindow("巡检AI实时画面")
        cv2.waitKey(1)
        print("🛑 视觉预览已停止")

    def start_auto_capture(self):
        """对所有已启用插件开启自动抓拍"""
        failed_plugins = []
        for name, plugin in self.plugins.items():
            if self.plugin_enabled.get(name, False):
                try:
                    if (
                        name in self.configured_capture_plugins
                        or self._uses_capture_worker(name)
                    ):
                        if not self._start_capture_worker(name):
                            raise RuntimeError("抓拍 Worker 启动失败")
                    else:
                        plugin.start_auto_capture()
                except Exception as e:
                    print(f"⚠️ 插件 {name} 启动抓拍失败: {e}")
                    failed_plugins.append(name)
        if failed_plugins:
            print(f"❌ 自动抓拍启动失败: {', '.join(failed_plugins)}")
            return False
        print("✅ 自动抓拍已启动（所有已启用算法）")
        return True

    def stop_auto_capture(self):
        """停止所有插件的自动抓拍"""
        for name, plugin in self.plugins.items():
            try:
                if name in self.capture_workers:
                    self._stop_capture_worker(name)
                else:
                    plugin.stop_auto_capture()
            except Exception as e:
                print(f"⚠️ 停止抓拍异常: {e}")
        print("🛑 自动抓拍已停止")

    def set_patrol_mode(self, enabled: bool):
        """
        自主抓拍模式总开关（控制所有视觉插件的抓拍+上传）
        - True:  开启所有已启用插件的抓拍 + 上传
        - False: 关闭所有插件的抓拍 + 上传（即便单个插件 enabled=True 也不抓拍）
        """
        self.patrol_mode = enabled
        if enabled:
            # 开启自动抓拍
            if not self.start_auto_capture():
                return False
            print("✅ 自主抓拍模式已开启：抓拍、上传全部启用")
            return True
        else:
            # 关闭自动抓拍
            self.stop_auto_capture()
            print("🛑 自主抓拍模式已关闭：抓拍、上传全部停止")
            return True

    def close(self):
        """关闭所有插件"""
        self.stop_preview()
        self.stop_auto_capture()
        self.capture_running = False
        for name, worker in list(self.capture_workers.items()):
            try:
                worker.close()
            except Exception as e:
                print(f"  ⚠️ {name} 抓拍 Worker 关闭失败: {e}")
        self.capture_workers.clear()

        for name, plugin in self.plugins.items():
            try:
                plugin.close()
                print(f"  ✅ {name} 插件已关闭")
            except Exception as e:
                print(f"  ⚠️ {name} 插件关闭失败: {e}")

        print("【视觉管理器】已关闭")

"""YOLO 单阶段异常检测插件的公共实现。"""
from pathlib import Path
import threading
import time

import cv2
import config
from vision_plugins import BaseVisionPlugin


class YoloAnomalyPlugin(BaseVisionPlugin):
    """从模型类别名映射异常，供火情和水坑插件复用。"""
    def __init__(self, frame_source=None, weights=None, device=None,
                 imgsz=640, conf=0.4, iou=0.5, enable_auto_capture=False):
        super().__init__()
        self.frame_source = frame_source
        self.cap = None
        self.device, self.imgsz, self.conf, self.iou = device, int(imgsz), float(conf), float(iou)
        self.weights = Path(weights or self.default_weights)
        if not self.weights.is_file():
            raise FileNotFoundError(f"{self.name} 模型权重不存在: {self.weights}")
        from ultralytics import YOLO
        self.model = YOLO(str(self.weights))
        names = self.model.names
        items = names.items() if isinstance(names, dict) else enumerate(names)
        self.class_labels = {int(i): self.aliases[str(label).strip().lower()]
                             for i, label in items
                             if str(label).strip().lower() in self.aliases}
        if not self.class_labels:
            raise ValueError(f"{self.name} 模型类别不匹配: {names}；支持的类别: {list(self.aliases)}")
        self._stop = threading.Event()
        self._thread = None
        self._thread_lock = threading.Lock()
        self.interval = float(getattr(config, 'AUTO_CAPTURE_COOLDOWN', 30.0))
        if enable_auto_capture:
            self.start_auto_capture()

    @property
    def name(self):
        return self.plugin_name

    def capture_frame(self):
        ret, frame = self.get_frame()
        return frame if ret else None

    def infer(self, frame):
        if frame is None:
            return '无图像', None, []
        results = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf,
                                     iou=self.iou, device=self.device, verbose=False)
        annotated = frame.copy()
        counts = {}
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                label = self.class_labels.get(class_id)
                if label is None:
                    continue
                counts[label] = counts.get(label, 0) + 1
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                confidence = float(box.conf[0].item())
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(annotated, f'{self.display_names[label]} {confidence:.2f}',
                            (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 255), 2)
        anomalies = list(counts)
        text = '检测到' + '、'.join(f'{label}{count}处' for label, count in counts.items()) if counts else self.normal_text
        return text, annotated, anomalies

    def save_photo(self, frame, suffix='inspect'):
        if frame is None:
            return ''
        directory = Path(getattr(config, 'VISION_SAVE_PATH', './snapshots'))
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{self.name}_{suffix}_{time.strftime("%Y%m%d_%H%M%S")}_{time.time_ns() % 1000000000:09d}.jpg'
        quality = int(getattr(config, 'VISION_JPEG_QUALITY', 100))
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
            raise IOError(f'照片保存失败: {path}')
        return str(path)

    def start_auto_capture(self):
        with self._thread_lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._capture_loop, daemon=True,
                                            name=f'{self.name}_capture')
            self._thread.start()

    def stop_auto_capture(self):
        with self._thread_lock:
            self._stop.set()
            if self._thread and self._thread is not threading.current_thread():
                self._thread.join()

    def _capture_loop(self):
        while not self._stop.is_set():
            try:
                frame = self.capture_frame()
                if frame is not None:
                    text, annotated, anomalies = self.infer(frame)
                    if anomalies:
                        original = self.save_photo(frame, 'original')
                        marked = self.save_photo(annotated, 'annotated')
                        try:
                            from task.auto_capture_executor import upload_capture
                            upload_capture(self.name, text, anomalies, original, marked)
                        except Exception as exc:
                            print(f'⚠️ {self.name} 抓拍上传失败: {exc}')
            except Exception as exc:
                print(f'⚠️ {self.name} 自动抓拍异常: {exc}')
            self._stop.wait(max(1.0, self.interval))

    def close(self):
        self.stop_auto_capture()
        self.model = None

# vision_plugins / 视觉检测插件集

> 职责：YOLO / OCR 类视觉检测插件统一管理器 + 10 个具体插件。
> 设计：每个插件继承 `BaseVisionPlugin`，实现 `infer(frame) -> (result_text, annotated_img, anomaly_list)`；
> `VisionManager` 负责 RTSP 拉流、帧分发、插件按需加载/卸载、抓拍 JPEG、冷却防抖、上传报警。

---

## 前端工单 inspect_type 对应表（最重要）

**巡检平台下发工单时，每个巡检点的 `inspect_type` 字段填下面的小写字符串**，框架自动加载对应插件：

| `inspect_type` | 插件 | 检测内容 | config 开关 | 模型文件 |
|----------------|------|---------|------------|---------|
| `none` | （跳过） | 不做视觉检测 | — | — |
| `meter_reading` | OcrMeterPlugin | 抄表识别（PaddleOCR 子进程） | `ENABLE_METER_READING` | 无（PaddleOCR 内置） |
| `trash_bin` | TrashBinPlugin | 垃圾桶满溢 | `ENABLE_TRASH_BIN` | `trash_bin/models/trash_bin.pt` |
| `safety_check` | SafetyCheckPlugin | 安全检查（安全隐患） | `ENABLE_SAFETY_CHECK` | `safety_check/models/safety_check.pt` |
| `equipment_status` | DeviceStatusPlugin | 设备状态识别 | `ENABLE_EQUIPMENT_STATUS` | `equipment_status/models/device.pt` |
| `fire_door` | DoorStatusPlugin | 消防门状态 | `ENABLE_FIRE_DOOR` | `fire_door/models/door.pt` |
| `door_status` | DoorStatusPlugin | 门检测 + 开关状态（YOLO 两阶段） | `ENABLE_DOOR_STATUS` | `door_status/models/door_det.pt`、`door_cls.pt` |
| `window_status` | WindowStatusPlugin | 窗户检测 + 开关状态（YOLO 两阶段） | `ENABLE_WINDOW_STATUS` | `window_status/models/window_det.pt`、`window_cls.pt` |
| `fire_detection` | FireDetectionPlugin | 火情检测（明火/烟雾） | `ENABLE_FIRE_DETECTION` | `fire_detection/models/fire.pt` |
| `liquid_level` | LiquidLevelPlugin | 液位检测 | `ENABLE_LIQUID_LEVEL` | `liquid_level/models/liquid.pt` |
| `leakage` | LeakagePlugin | 跑冒滴漏检测 | `ENABLE_LEAKAGE` | `leakage/models/leakage.pt` |
| `pedestrian_zone` | ViolationDetectorPlugin | 禁区行人检测 | `ENABLE_PEDESTRIAN_ZONE` | `shared_models/yolo11n.pt` |
| `no_smoking` | NoSmokingPlugin | 禁区抽烟检测 | `ENABLE_NO_SMOKING` | `no_smoking/models/smoke.pt` |
| `safety_helmet` | SafetyHelmetPlugin | 安全帽佩戴检测 | `ENABLE_SAFETY_HELMET` | `safety_helmet/models/helmet.pt` |
| `fall` | FallDetectionPlugin | 人员跌倒 | `ENABLE_FALL_DETECTION` | `fall_detection/models/*.pt + *.pkl` |
| `license_plate` | LicensePlatePlugin | 车牌识别 | `ENABLE_LICENSE_PLATE` | 无 |
| `fire_extinguisher` | FireExtinguisherPlugin | 灭火器检测 | `ENABLE_FIRE_EXTINGUISHER` | `fire_extinguisher/models/fire_extinguisher.pt` |

### 工单 JSON 示例

```json
{
  "task_name": "13号楼摸底测试",
  "points": [
    {"x": 4.2, "y": -0.48, "yaw": 0, "name": "吸烟区", "inspect_type": "no_smoking"},
    {"x": 5.0, "y": -0.20, "yaw": 0, "name": "施工入口", "inspect_type": "safety_helmet"},
    {"x": 5.5, "y": -0.30, "yaw": 0, "name": "配电室", "inspect_type": "device_status"},
    {"x": 6.0, "y": -0.10, "yaw": 0, "name": "消防通道", "inspect_type": "fire_extinguisher"},
    {"x": 6.5, "y": 0.0, "yaw": 0, "name": "机房门", "inspect_type": "door_status"},
    {"x": 7.0, "y": 0.1, "yaw": 0, "name": "电表", "inspect_type": "meter_ocr"},
    {"x": 7.5, "y": 0.2, "yaw": 0, "name": "过道", "inspect_type": "none"}
  ]
}
```

---

## 目录结构

```
vision_plugins/
├── __init__.py               # BaseVisionPlugin 基类（统一接口）
├── vision_manager.py         # 入口：拉流 / 帧队列 / 插件调度 / 按需加载 / 上传报警
├── shared_models/            # 通用 YOLO 权重（yolo11n.pt，violation/license_plate 共用）
├── common/                   # OCR 子进程封装
│   ├── ocr_worker.py         #   PaddleOCR 子进程封装（license_plate / meter_ocr 共用）
│   └── ocr_worker_sub.py     #   子进程入口脚本（被 plugin.py 通过 subprocess 拉起）
│
├── violation_detection/      # [inspect_type=violation] 禁区行人检测（通用 YOLO 检测 person）
│   ├── plugin.py
│   └── models/.gitkeep       #   (已废弃 best_n.pt, 现用 shared_models/yolo11n.pt)
├── fall_detection/           # [inspect_type=fall] 跌倒检测（YOLOv8-pose + 随机森林）
│   ├── plugin.py
│   ├── core.py               #   算法核心（骨骼特征 + 随机森林）
│   └── models/.gitkeep       #   yolov8n-pose.pt / *.pkl 部署时放入
├── license_plate/            # [inspect_type=license_plate] 车牌识别（YOLO + PaddleOCR）
│   └── plugin.py
├── meter_ocr/                # [inspect_type=meter_ocr] 仪表 OCR 读数（指针/数显表）
│   └── plugin.py
├── door_status/              # [inspect_type=door_status] 门检测+状态分类
│   ├── plugin.py
│   └── models/.gitkeep       #   door_det.pt / door_cls.pt 部署时放入
├── window_status/            # [inspect_type=window_status] 窗户检测+状态分类
│   ├── plugin.py
│   └── models/.gitkeep       #   window_det.pt / window_cls.pt 部署时放入
├── trash_bin/                # [inspect_type=trash_bin] 垃圾桶满溢
│   ├── plugin.py
│   └── models/.gitkeep       #   trash_bin.pt 部署时放入
├── no_smoking/               # [inspect_type=no_smoking] 禁区吸烟
│   ├── plugin.py
│   └── models/.gitkeep       #   smoke.pt 部署时放入
├── safety_helmet/            # [inspect_type=safety_helmet] 安全帽佩戴
│   ├── plugin.py
│   └── models/.gitkeep       #   helmet.pt 部署时放入
├── device_status/            # [inspect_type=device_status] 设备状态（运行/停止/故障）
│   ├── plugin.py
│   └── models/.gitkeep       #   device.pt 部署时放入
└── fire_extinguisher/        # [inspect_type=fire_extinguisher] 灭火器（在位/缺失/倒地）
    ├── plugin.py
    └── models/.gitkeep       #   fire_extinguisher.pt 部署时放入
```

---

## 插件开关（config.py）

```python
# ===================== 视觉检测插件开关 =====================
# True = 启动时预加载（占用显存）；False = 启动不加载，工单触发时按需加载（推荐）
ENABLE_VIOLATION_DETECTION = False   # 抽烟/人员入侵/车辆违停
ENABLE_FALL_DETECTION      = False   # 跌倒检测
ENABLE_LICENSE_PLATE       = False   # 车牌识别
ENABLE_METER_OCR           = False   # 仪表 OCR 读数
ENABLE_DOOR_STATUS         = False   # 门状态
ENABLE_WINDOW_STATUS       = False   # 窗户状态
ENABLE_TRASH_BIN           = False   # 垃圾桶满溢
ENABLE_NO_SMOKING          = False   # 禁区吸烟
ENABLE_SAFETY_HELMET       = False   # 安全帽佩戴
ENABLE_DEVICE_STATUS       = False   # 设备状态
ENABLE_FIRE_EXTINGUISHER   = False   # 灭火器

AUTO_CAPTURE_COOLDOWN      = 30      # 秒，所有插件共用抓拍冷却
JPEG_QUALITY               = 100     # 抓拍图片质量
```

---

## 统一接口（BaseVisionPlugin）

每个插件必须实现以下方法（定义在 `vision_plugins/__init__.py`）：

```python
class BaseVisionPlugin(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...           # 插件名，如 "no_smoking"

    @abstractmethod
    def infer(self, frame): ...          # 核心：推理，返回 (result_text, annotated_img, anomaly_list)
    
    @abstractmethod
    def capture_frame(self): ...         # 获取当前帧
    
    @abstractmethod
    def save_photo(self, frame, suffix="inspect") -> str: ...  # 保存照片
    
    # 可选实现
    def start_auto_capture(self): ...    # 启动自动抓拍
    def stop_auto_capture(self): ...     # 停止自动抓拍
    def start_preview(self): ...         # 启动实时预览（cv2 弹窗）
    def stop_preview(self): ...          # 停止预览
    def close(self): ...                 # 释放资源
```

### infer() 返回值约定

```python
def infer(self, frame) -> tuple:
    """
    :param frame: OpenCV BGR 图像 (np.ndarray)
    :return: (result_text, annotated_img, anomaly_list)
        result_text: str — 语音播报 / 日志文本，如 "检测到2处吸烟违规"
        annotated_img: np.ndarray — 标注后的图像（违规目标画红框），可为 None
        anomaly_list: List[str] — 违规类型列表，如 ["吸烟违规"]，空列表表示正常
    """
```

---

## 模型部署时下发（不入库）

以下模型文件**部署时手动放入**对应目录，**不提交到 Git**（`.gitkeep` 占位）：

```
vision_plugins/shared_models/yolo11n.pt                              # 通用 YOLO（violation / license_plate 共用）
vision_plugins/violation_detection/models/best_n.pt                  # 抽烟专项检测
vision_plugins/fall_detection/models/yolov8n-pose.pt                 # 姿态检测
vision_plugins/fall_detection/models/fall_multi_person_model.pkl     # 跌倒分类器
vision_plugins/fall_detection/models/feature_scaler_multi.pkl         # 特征归一化
vision_plugins/fall_detection/models/model_info_multi.pkl             # 模型元信息
vision_plugins/door_status/models/door.pt                            # 门检测
vision_plugins/door_status/models/door_det.pt                        # 门检测（door_status 插件）
vision_plugins/door_status/models/door_cls.pt                        # 门状态分类（door_status 插件）
vision_plugins/window_status/models/window_det.pt                    # 窗户检测（window_status 插件）
vision_plugins/window_status/models/window_cls.pt                    # 窗户状态分类（window_status 插件）
vision_plugins/trash_bin/models/trash_bin.pt                         # 垃圾桶检测
vision_plugins/no_smoking/models/smoke.pt                            # 吸烟检测
vision_plugins/safety_helmet/models/helmet.pt                       # 安全帽检测
vision_plugins/device_status/models/device.pt                       # 设备状态检测
vision_plugins/fire_extinguisher/models/fire_extinguisher.pt         # 灭火器检测
```

---

## 新增插件的标准套路

1. 在 `vision_plugins/<your_plugin>/` 新建目录，包含：
   - `__init__.py`（空文件）
   - `plugin.py`（插件主类）
   - `models/.gitkeep`（模型占位）
2. `plugin.py` 里继承 `BaseVisionPlugin`，实现 `name / infer / capture_frame / save_photo`
3. 在 `config.py` 加 `ENABLE_YOUR_PLUGIN = False` 开关
4. 在 `vision_manager.py` 的 `plugin_registry` 列表里注册：
   ```python
   {
       "key": "your_plugin",                              # ← 前端 inspect_type 填这个
       "module": "vision_plugins.your_plugin",
       "class": "YourPluginClass",
       "enabled": ENABLE_YOUR_PLUGIN,
       "kwargs": {"frame_source": self.capture_frame},
   }
   ```
5. 部署时把训练好的 `.pt` 模型放到 `models/` 目录

### 推理参数约定

所有插件统一使用：
- `INFER_IMGSZ = 480`（推理分辨率）
- `CONF_THRESHOLD = 0.4`（置信度阈值）
- `JPEG_QUALITY = 100`（抓拍图片质量）
- `AUTO_CAPTURE_COOLDOWN = 30`（秒，抓拍冷却，从 config.py 读取）

### Jetson Orin NX 注意事项

- **cuDNN 必须禁用**（`torch.backends.cudnn.enabled = False`）——SM 8.7 卷积内核不完整
- **FP32 推理**（不要用 `.half()`）——FP16 会报 "GET was unable to find an engine"
- 使用系统 OpenCV 4.5.4（apt 安装），不用 pip 版本

---

## 统一日志

```python
from common.logger import get_logger
log = get_logger("vision")
```

---

## 负责人 / 分支

- 所有视觉算法相关改动统一走 `feature/vision_plugins`
- 新增插件后**务必更新本 README 的 inspect_type 对应表**

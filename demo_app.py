#!/usr/bin/env python3
"""Go2 控制应用主入口"""

# ⚠️ 必须最早导入 sklearn / joblib！
# 其自带的 libgomp 需要在 cv2 / torch 之前占用静态 TLS 槽位，
# 否则运行时会报 "cannot allocate memory in static TLS block"，
# 导致跌倒检测的随机森林模型加载失败（日志显示 模型加载: False）。
import os as _os
_os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
_os.environ["OMP_NUM_THREADS"] = "1"           # 限制 OpenMP 线程数，避免多库竞争 TLS
_os.environ["OPENBLAS_NUM_THREADS"] = "1"
_os.environ["MKL_NUM_THREADS"] = "1"
_os.environ["ORT_C_API_LOGGING_LEVEL"] = "3"
# 机器人离线运行时禁止 Ultralytics 在识别线程里自动执行 pip install。
# 缺少依赖时由插件预检直接报错，避免任务长时间卡在 AutoUpdate。
_os.environ["YOLO_AUTOINSTALL"] = "False"

# ---------------- 默认日志落盘 ----------------
# 把 stdout/stderr 同时 tee 到 logs/demo_app_YYYYMMDD_HHMMSS.log，
# 这样所有 print() 输出既能在控制台/ journalctl 看到，也能落文件排查。
import sys as _sys
import config as cfg
from datetime import datetime as _datetime

_LOG_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "logs")
_os.makedirs(_LOG_DIR, exist_ok=True)
_LOG_FILE = _os.path.join(_LOG_DIR, f"demo_app_{_datetime.now().strftime('%Y%m%d_%H%M%S')}.log")


class _Tee:
    def __init__(self, stream, filepath):
        self.terminal = stream
        self.file = open(filepath, "a", encoding="utf-8")
        self.filepath = filepath

    def write(self, data):
        self.terminal.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()
        try:
            # fsync 把数据刷到磁盘，异常掉电时已经写入的内容不会丢
            _os.fsync(self.file.fileno())
        except Exception:
            pass

    def isatty(self):
        return getattr(self.terminal, "isatty", lambda: False)()


_sys.stdout = _Tee(_sys.stdout, _LOG_FILE)
_sys.stderr = _Tee(_sys.stderr, _LOG_FILE)
print(f"📝 日志已同时输出到文件: {_LOG_FILE}", flush=True)
# ---------------------------------------------

# 固定插件运行依赖：优先使用 parcel_placement 内携带的 Ultralytics 版本，
# 仍使用机器狗原生、与 JetPack 匹配的 PyTorch/CUDA。
_PROJECT_ROOT = _os.path.dirname(_os.path.abspath(__file__))
for _PARCEL_RUNTIME_SITE in (
    _os.path.join(
        _PROJECT_ROOT,
        "vision_plugins",
        "parcel_placement",
        ".runtime",
        "site-packages",
    ),
    _os.path.join(
        _PROJECT_ROOT,
        "parcel_placement",
        ".runtime",
        "site-packages",
    ),
):
    if _os.path.isdir(_PARCEL_RUNTIME_SITE):
        if _PARCEL_RUNTIME_SITE not in _sys.path:
            _sys.path.insert(1, _PARCEL_RUNTIME_SITE)
        print(f"📦 插件运行环境: {_PARCEL_RUNTIME_SITE}", flush=True)
        break

# 静音 transformers 库的 "Disabling PyTorch..." 版本警告（在 import funasr/transformers 之前设置）
import os as _os_env
_os_env.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# ⚠️ funasr 必须在 sklearn / ultralytics / cv2 / cyclonedds 等库之前 import！
# 实测：单独 torch+DDS+funasr 顺序 OK，但 app.py 顶部一堆库 import 后再 import funasr 就段错误。
# 这些库会修改 torch 的 CUDA/cuDNN 全局状态，funasr 延迟 import 时触发库内冲突。
# 解决：在污染库之前先把 funasr 加载进来，后续 voice_plugins/asr/core.py 再 import 时
# 直接命中 sys.modules 缓存，不会重新触发初始化。
try:
    import torch as _torch
    if _torch.cuda.is_available():
        _ = _torch.zeros(1, device='cuda')
    # ⚠️ 禁用 cuDNN：Jetson Orin NX 的 cuDNN 8 编译内核缺少 SM 8.7 优化，
    # 启用时 conv2d 报 "unable to find an engine"。禁用后用原生 CUDA GEMM 跑，
    # 仍然在 GPU 上推理，只是卷积慢 30%-50% 但稳定不出错。
    try:
        _torch.backends.cudnn.enabled = False
    except Exception:
        pass
    from funasr import AutoModel as _funasr_automodel  # noqa: F401
except Exception as _e:
    print(f"⚠️ funasr 提前 import 失败（ASR 将回退 sherpa）: {_e}")

import sklearn  # noqa: F401  早期导入，抢占静态 TLS 槽位
import joblib   # noqa: F401

# ---- NumPy 2.x → 1.x 兼容垫片 ----
# 模型 .pkl 用 NumPy2 保存（引用 numpy._core），机器人 NumPy1 只有 numpy.core
import sys as _np_sys
import numpy as _np
import numpy.core as _np_core
if not hasattr(_np, '_core'):
    _np_sys.modules['numpy._core'] = _np_core
    _np_sys.modules['numpy._core.multiarray'] = _np_core.multiarray

import time
import threading
import sys

# ⚠️ 必须在 unitree_sdk2py 等 SDK 之前导入 ultralytics！
# 原因：unitree_sdk2py 等库在导入时会修改 torch 的全局状态，
# 导致 ultralytics 的 YOLO 模型推理结果异常（同一张图、同一套模型，
# 独立进程能检测到跌倒，app.py 进程里 YOLO 返回 no detections）。
# 提前导入 ultralytics 让它先完成 torch 的初始化，避免被 SDK 污染。
import ultralytics  # noqa: F401
import torch  # noqa: F401
# torch CUDA 预热已在文件顶部完成（funasr import 之前）

sys.path.insert(0, '/home/unitree/unitree_sdk2_python')

# 【关键】启动时清空 vision_plugins 缓存（防止 __pycache__ 导致插件加载失败）
import os as _os
import shutil as _shutil
for _p in [
    "vision_plugins/__pycache__",
    "vision_plugins/fire_extinguisher/__pycache__",
    "vision_plugins/pedestrian_zone/__pycache__",
    "vision_plugins/safety_helmet/__pycache__",
    "vision_plugins/no_smoking/__pycache__",
    "vision_plugins/violation/__pycache__",
    "vision_plugins/leakage/__pycache__",
    "vision_plugins/safety_check/__pycache__",
    "vision_plugins/trash_bin/__pycache__",
    "vision_plugins/fire_door/__pycache__",
    "vision_plugins/fire_detection/__pycache__",
    "vision_plugins/smoke_person/__pycache__",
    "vision_plugins/liquid_level/__pycache__",
    "vision_plugins/equipment_status/__pycache__",
    "vision_plugins/meter_reading/__pycache__",
    "vision_plugins/handwriting_ocr/__pycache__",
    "vision_plugins/license_plate/__pycache__",
    "vision_plugins/fall_detection/__pycache__",
    "vision_plugins/door_window/__pycache__",
]:
    if _os.path.exists(_p):
        _shutil.rmtree(_p, ignore_errors=True)

from config import *
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.sport.sport_client import SportClient

# 【诊断】启动时打印 sys.path 里所有 vision_plugins 位置（已按需求静音，排查插件问题时再恢复）
import os as _os_diag
# print("=" * 60)
# print("🔍 [诊断] sys.path 里所有 vision_plugins 路径：")
# for _p in sys.path:
#     _candidate = _os_diag.path.join(_p, "vision_plugins") if _p else "vision_plugins"
#     if _os_diag.path.exists(_candidate):
#         print(f"    ✅ {_candidate}")
#         # 特别看 fire_extinguisher
#         _fe = _os_diag.path.join(_candidate, "fire_extinguisher", "plugin.py")
#         if _os_diag.path.exists(_fe):
#             print(f"        └── fire_extinguisher/plugin.py 存在")
#         else:
#             print(f"        └── ❌ fire_extinguisher/plugin.py 不存在")
#     elif _p and _p.endswith(".zip"):
#         _candidate_zip = _p
#         if _os_diag.path.exists(_candidate_zip):
#             print(f"    📦 [zip] {_candidate_zip}")
# print("=" * 60)
from robot_core.unitree_robot import UnitreeGo2
from robot_core.robot_state import RobotState
from robot_core.battery_monitor import BatteryMonitor
from hardware.gps_nmea_monitor import NmeaMonitor
from network.robot_socket import robot_socket
from network.upload_client import upload_client
from voice_plugins.voice_manager import VoiceManager
from voice_plugins import GlobalState
from streaming.stream_pusher import *
from streaming.front_camera_pusher import *
from voice_plugins.vui import VuiController
from streaming.c12pro_client import c12pro_client
from streaming.ptz_client import ptz_client
from hardware.nav_manager import NavManager
from hardware.relay_control import RelayController
from vision_plugins.vision_manager import VisionManager
from hardware.lidar_controller import LidarController
from task import TaskExecutor, PositionReporter
from task.global_plan_subprocess import GlobalPlanSubprocess
from common.log_uploader import robot_log_uploader

# ===================== 全局标记：DDS 仅初始化一次（核心防断网） =====================
DDS_INITIALIZED = False

ACTION_NAME_MAP = {
    'stand': '站立',
    'sit': '坐下',
    'stand_down': '蹲下',
    'dance': '跳舞',
    'relax': '放松',
    'lie': '蹲下',
    'stop': '停止',
    'hello': '打招呼',
    'stretch': '伸展',
    'rise': '坐起',
    'balance': '平衡站立',
    'heart': '比心',
    'recovery': '恢复站立',
    'damp': '放松',
    'handshake': '握手',
}

# ===================== 语音运动控制指令（模糊匹配+转圈+握手+报警器） =====================
# 说明：匹配采用“关键词长度降序 + 子串包含”，长词优先命中，避免短词误吃长句。
#       除标准说法外，补充口语化说法、连读句式及 ASR 常见误识别词，提高触发率。
VOICE_MOTION_CMD = {
    # ---------- 前进 forward ----------
    "向前走一步": ("forward", "好的，向前走一步"),
    "往前走一步": ("forward", "好的，向前走一步"),
    "向前走": ("forward", "好的，向前走一步"),
    "往前走": ("forward", "好的，向前走一步"),
    "前进一点": ("forward", "好的，向前走一步"),
    "往前一点": ("forward", "好的，向前走一步"),
    "前进": ("forward", "好的，向前走一步"),
    "向前": ("forward", "好的，向前走一步"),
    "往前": ("forward", "好的，向前走一步"),
    "走一步": ("forward", "好的，向前走一步"),

    # ---------- 后退 backward ----------
    "向后退一步": ("backward", "好的，向后退一步"),
    "往后退一步": ("backward", "好的，向后退一步"),
    "退后一步": ("backward", "好的，向后退一步"),
    "退一步": ("backward", "好的，向后退一步"),
    "往后退": ("backward", "好的，向后退一步"),
    "向后退": ("backward", "好的，向后退一步"),
    "往后走": ("backward", "好的，向后退一步"),
    "倒退": ("backward", "好的，向后退一步"),
    "后退": ("backward", "好的，向后退一步"),
    "退后": ("backward", "好的，向后退一步"),
    "向后": ("backward", "好的，向后退一步"),
    "往后": ("backward", "好的，向后退一步"),

    # ---------- 左移 left ----------
    "向左走一步": ("left", "好的，向左走一步"),
    "往左走一步": ("left", "好的，向左走一步"),
    "左移一步": ("left", "好的，向左走一步"),
    "向左走": ("left", "好的，向左走一步"),
    "往左走": ("left", "好的，向左走一步"),
    "左移": ("left", "好的，向左走一步"),
    "向左": ("left", "好的，向左走一步"),
    "往左": ("left", "好的，向左走一步"),

    # ---------- 右移 right ----------
    "向右走一步": ("right", "好的，向右走一步"),
    "往右走一步": ("right", "好的，向右走一步"),
    "右移一步": ("right", "好的，向右走一步"),
    "向右走": ("right", "好的，向右走一步"),
    "往右走": ("right", "好的，向右走一步"),
    "右移": ("right", "好的，向右走一步"),
    "向右": ("right", "好的，向右走一步"),
    "往右": ("right", "好的，向右走一步"),
    # ASR 常见误识别：右 -> 又
    "向又走一步": ("right", "好的，向右走一步"),
    "向又走": ("right", "好的，向右走一步"),
    "向又": ("right", "好的，向右走一步"),

    # ---------- 旋转/转圈 turn_round / turn_left / turn_right ----------
    "转一圈": ("turn_round", "好的，转一圈"),
    "转个圈": ("turn_round", "好的，转一圈"),
    "转一下": ("turn_round", "好的，转一下"),
    "转个弯": ("turn_round", "好的，转一圈"),
    "掉头": ("turn_round", "好的，转一圈"),
    "向后转": ("turn_round", "好的，转一圈"),
    "转圈": ("turn_round", "好的，转一圈"),
    "向左转": ("turn_left", "好的，向左转"),
    "左转": ("turn_left", "好的，向左转"),
    "向右转": ("turn_right", "好的，向右转"),
    "右转": ("turn_right", "好的，向右转"),

    # ---------- 姿态控制 ----------
    "坐下": ("sit", "好的，坐下"),
    "站起来": ("stand", "好的，站起来"),
    "起立": ("stand", "好的，站起来"),
    "趴下": ("stand_down", "好的，趴下"),
    "蹲下": ("stand_down", "好的，蹲下"),

    # ---------- 停止 stop ----------
    "停止运动": ("stop", "已停止运动"),
    "站住": ("stop", "已停止运动"),
    "停止": ("stop", "已停止运动"),
    "别动": ("stop", "已停止运动"),
    "停下": ("stop", "已停止运动"),
    "停": ("stop", "已停止运动"),

    # ---------- 特效动作 ----------
    "跳舞": ("dance", "好嘞，给你跳一支舞"),
    "比心": ("heart", "好的，比心"),
    "打个招呼": ("hello", "你好呀！我是小柯，很高兴认识你！"),
    "打招呼": ("hello", "你好呀！我是小柯，很高兴认识你！"),
    "握个手": ("hello", "你好呀！我是小柯，很高兴认识你！"),
    "握手": ("hello", "你好呀！我是小柯，很高兴认识你！"),

    # ---------- 报警器 ----------
    "开启报警": ("alarm_on", "收到，启动声光报警"),
    "启动警报": ("alarm_on", "收到，启动声光报警"),
    "打开报警": ("alarm_on", "收到，启动声光报警"),
    "报警": ("alarm_on", "收到，启动声光报警"),
    "停止报警": ("alarm_off", "收到，关闭声光报警"),
    "关闭警报": ("alarm_off", "收到，关闭声光报警"),
    "取消报警": ("alarm_off", "收到，关闭声光报警"),

    # ---------- 雷达控制 ----------
    "关闭前置雷达": ("lidar_off", "收到，关闭前置激光雷达"),
    "打开前置雷达": ("lidar_on", "收到，开启前置激光雷达"),
    "关闭雷达": ("lidar_off", "收到，关闭前置激光雷达"),
    "打开雷达": ("lidar_on", "收到，开启前置激光雷达"),
}

# 关键词按长度降序后的有序列表，运行时只计算一次，避免每次匹配都重新排序
_VOICE_MOTION_CMD_SORTED = sorted(VOICE_MOTION_CMD.items(), key=lambda kv: len(kv[0]), reverse=True)


class RobotActionController:
    def __init__(self, robot):
        self.robot = robot
        self.is_executing = False

    def execute_action(self, action_name: str) -> bool:
        if self.is_executing:
            print("⚠️ 正在执行其他动作，忽略")
            return False

        action_name = ACTION_NAME_MAP.get(action_name, action_name)

        self.is_executing = True
        try:
            print(f"🎬 执行动作: {action_name}")
            self.robot.execute_action(action_name)
            return True
        except Exception as e:
            print(f"💥 动作执行失败: {e}")
            return False
        finally:
            self.is_executing = False

    def move_step(self, x: float, y: float, z: float) -> None:
        """点动一步（远程控制专用）"""
        STEP_SPEED = 0.6
        STEP_TIME = 0.8

        vx = STEP_SPEED if x > 0 else (-STEP_SPEED if x < 0 else 0)
        vy = STEP_SPEED if y > 0 else (-STEP_SPEED if y < 0 else 0)
        vyaw = -STEP_SPEED * 2 if z > 0 else (STEP_SPEED * 2 if z < 0 else 0)

        print(f"➡️  点动一步：前/后={vx} 左/右={vy} 旋转={vyaw}")

        def step_move():
            try:
                # 调用UnitreeGo2内部的sport
                self.robot.sport.BalanceStand()
                time.sleep(0.2)
                start = time.time()
                while time.time() - start < STEP_TIME:
                    self.robot.sport.Move(vx, vy, vyaw)
                    time.sleep(0.05)
            finally:
                self.robot.sport.StopMove()

        threading.Thread(target=step_move, daemon=True).start()


class WebUploadController:
    def __init__(self, state):
        self.state = state
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._upload_loop, daemon=True)
        self.thread.start()
        print("🚀 Web上传服务已启动")

    def stop(self):
        self.running = False

    def _upload_loop(self):
        while self.running:
            try:
                status = self.state.get_status()
                if status:
                    self.upload_status(status)
            except Exception as e:
                print(f"💥 上传异常: {e}")
            time.sleep(60)

    def upload_status(self, status):
        try:
            success = upload_client.upload_robot_status(status)
            if success:
                print(f"📤 状态上传 | 电压:{status.get('power_v', 0):.1f}V | 电量:{status.get('battery_soc', 0)}%")
        except Exception as e:
            print(f"💥 上传异常: {e}")


class RemoteController:
    def __init__(self, action_controller, nav_manager=None, task_executor=None, position_reporter=None, workorder_pub=None):
        self.action_controller = action_controller
        self.nav_manager = nav_manager
        self.task_executor = task_executor
        self.position_reporter = position_reporter
        self.workorder_pub = workorder_pub   # ✅ 新增：工单透传发布器引用
        self.robot_socket = robot_socket     # 保留引用，方便 on_completed 用
        robot_socket.set_command_handler(self._handle_command)
        robot_socket.set_config_handler(self._handle_config_change)
        robot_socket.set_intercom_handler(self._on_intercom_event)

    def _handle_config_change(self, device_type, config):
        """收到巡检平台下发配置后，即时重启相关模块让配置真正生效"""
        import config as cfg
        app = getattr(self, '_app_ref', None)
        print(f"\n{'='*50}")
        print(f"🔄 收到 {device_type} 配置变更，开始应用...")
        print(f"{'='*50}")

        if device_type == 'camera':
            self._apply_camera_config_live(config, cfg, app)
        elif device_type == 'alarm':
            self._apply_alarm_config_live(config, cfg, app)
        elif device_type == 'lighting':
            self._apply_lighting_config_live(config, cfg, app)
        elif device_type == 'microphone':
            self._apply_microphone_config_live(config, cfg, app)
        else:
            print(f"⚠️ 未知设备类型: {device_type}")

        print(f"{'='*50}")
        print(f"✅ {device_type} 配置应用完成")
        print(f"{'='*50}\n")

    def _apply_camera_config_live(self, config, cfg, app):
        """摄像头配置：重启推流、刷新视觉插件"""
        device = config.get('device', {})
        capture = config.get('capture', {})
        ai = config.get('ai', {})

        # 1. 流功能开关 → 重启/停止推流
        if 'enabled' in device:
            enabled = bool(device['enabled'])
            cfg.ENABLE_STREAM_PUSH = enabled
            globals()['ENABLE_STREAM_PUSH'] = enabled
            if app:
                if not enabled:
                    # 关闭推流
                    if getattr(app, 'stream_pusher', None):
                        try:
                            app.stream_pusher.stop()
                            app.stream_pusher = None
                            print("  ✅ 推流已停止（流功能开关=关）")
                        except Exception as e:
                            print(f"  ❌ 停止推流失败: {e}")
                    if getattr(app, 'front_camera_pusher', None):
                        try:
                            app.front_camera_pusher.stop()
                            app.front_camera_pusher = None
                            print("  ✅ 前置推流已停止")
                        except Exception as e:
                            print(f"  ❌ 停止前置推流失败: {e}")
                else:
                    # 开启推流（如果当前没有推流）
                    if not getattr(app, 'stream_pusher', None):
                        try:
                            app.stream_pusher = StreamPusher()
                            app.stream_pusher.push_url = TCP_PUSH_URL
                            vm = getattr(app, 'vision_manager', None)
                            if vm and callable(getattr(vm, 'capture_frame', None)):
                                app.stream_pusher.set_frame_source(vm.capture_frame)
                            app.stream_pusher.start()
                            print(f"  ✅ 推流已启动 → {TCP_PUSH_URL}")
                        except Exception as e:
                            print(f"  ❌ 启动推流失败: {e}")
                    if not getattr(app, 'front_camera_pusher', None):
                        try:
                            if cfg.CAMERA_MODE == "c12pro_dual":
                                app.front_camera_pusher = FrontCameraPusher()
                            else:
                                app.front_camera_pusher = FrontCameraPusher(cfg.ROBOT_NET_INTERFACE)
                            app.front_camera_pusher.push_url = THERMAL_PUSH_URL
                            app.front_camera_pusher.start()
                            print(f"  ✅ 第二路推流已启动 → {THERMAL_PUSH_URL}")
                        except Exception as e:
                            print(f"  ❌ 启动第二路推流失败: {e}")

        # 2. 分辨率/帧率 → 与当前生效值比对，真正变化才重启推流
        #    （幂等：平台重复下发相同配置时跳过，避免推流 ffmpeg 反复被杀导致平台端断流卡顿）
        need_restart_stream = False
        if app:
            _sq = cfg.STREAM_PUSH_QUALITY
            _cur_res = f"{_sq.get('width')}x{_sq.get('height')}"
            _cur_fps = int(_sq.get('fps', 15))
            if 'resolution' in capture:
                _new_res = str(capture['resolution'])
                if _new_res == _cur_res:
                    print(f"  ⏸️ 分辨率未变化（{_new_res}），跳过推流重启")
                else:
                    try:
                        _w, _h = _new_res.lower().split('x')
                        _sq['width'], _sq['height'] = int(_w), int(_h)
                        print(f"  🔄 分辨率变更 {_cur_res} → {_new_res}，重启推流...")
                        need_restart_stream = True
                    except Exception:
                        print(f"  ⚠️ 分辨率格式无法解析: {_new_res}，忽略")
            if 'fps' in capture:
                try:
                    _new_fps = int(capture['fps'])
                except (TypeError, ValueError):
                    _new_fps = None
                if _new_fps is None:
                    print(f"  ⚠️ 帧率无法解析: {capture['fps']}，忽略")
                elif _new_fps == _cur_fps:
                    print(f"  ⏸️ 帧率未变化（{_new_fps}fps），跳过推流重启")
                else:
                    _sq['fps'] = _new_fps
                    print(f"  🔄 帧率变更 {_cur_fps} → {_new_fps}fps，重启推流...")
                    need_restart_stream = True
        if need_restart_stream and app:
            # 停止旧推流
            if getattr(app, 'stream_pusher', None):
                try:
                    app.stream_pusher.stop()
                    app.stream_pusher = None
                    print("  ✅ 旧推流已停止")
                except Exception as e:
                    print(f"  ❌ 停止旧推流失败: {e}")
            # 重新启动推流
            try:
                app.stream_pusher = StreamPusher()
                app.stream_pusher.push_url = TCP_PUSH_URL
                vm = getattr(app, 'vision_manager', None)
                if vm and callable(getattr(vm, 'capture_frame', None)):
                    app.stream_pusher.set_frame_source(vm.capture_frame)
                app.stream_pusher.start()
                print(f"  ✅ 推流已重启（新分辨率/帧率生效）→ {TCP_PUSH_URL}")
            except Exception as e:
                print(f"  ❌ 重启推流失败: {e}")

        # 3. AI识别功能开关 → 即时控制视觉管理器
        if 'detection_enabled' in ai:
            patrol = bool(ai['detection_enabled'])
            cfg.PATROL_MODE = patrol
            globals()['PATROL_MODE'] = patrol
            # Stop immediately on disable; enable only after subtype selection.
            if not patrol and app and getattr(app, 'vision_manager', None):
                try:
                    app.vision_manager.set_patrol_mode(patrol)
                    print(f"  ✅ AI识别={'开启' if patrol else '关闭'}（视觉管理器已刷新）")
                except Exception as e:
                    print(f"  ❌ 视觉管理器刷新失败: {e}")
            elif not patrol:
                print(f"  ⚠️ 视觉管理器未初始化，PATROL_MODE 已更新但模块未刷新")

        # 4. 识别功能项 → 即时开关视觉插件
        if 'detection_items' in ai:
            items = ai['detection_items'] or []
            # 巡检类型 value → 机器人视觉插件 key 映射（与 vision_plugins.vision_manager.plugin_registry 一一对应）
            # 平台字段名 / 历史别名 → 插件 key，多个 value 可指向同一个插件
            type_to_plugin = {
                # ===== 平台字段（推荐）=====
                'pedestrian_zone':     'pedestrian_zone',     # 禁区行人
                'fall':                'fall',                # 跌倒
                'license_plate':       'meter_reading',       # 车牌由 OCR 实现
                'plate_recognition':   'meter_reading',       # 车牌（平台别名）
                'meter_reading':       'meter_reading',       # 抄表
                'handwriting_ocr':     'handwriting_ocr',     # 手写识别
                'trash_bin':           'trash_bin',           # 垃圾桶
                'no_smoking':          'no_smoking',          # 吸烟
                'safety_helmet':       'vest',                # 安全帽也由 vest 共用模型检测
                'equipment_status':    'equipment_status',    # 设备状态
                'fire_extinguisher':   'fire_extinguisher',   # 灭火器
                'safety_check':        'safety_check',        # 安全检查
                'fire_detection':      'fire_detection',      # 火情
                'smoke_person':        'smoke_person',        # 吸烟人员
                'puddle_detection':   'puddle_detection',   # 水坑
                'vest':                'vest',                # 反光衣
                'liquid_level':        'liquid_level',        # 液位
                'leakage':             'leakage',             # 跑冒滴漏
                'illegal_parking':     'illegal_parking',     # 违停
                'trash_detection':     'trash_detection',     # 垃圾材质/溢出
                'window_status':         'window_status',
                'pointer_meter_reading': 'pointer_meter_reading',  # 工业指针仪表
                'analog_clock_reading':  'analog_clock_reading',   # 指针钟表
                'digital_clock_reading': 'digital_clock_reading',  # 数字钟
                'parcel_placement':    'parcel_placement',
                'fence_gap':           'fence_gap',           # 围挡竖缝
                'general_object_detection': 'general_object_detection',  # 通用物体识别
                # ===== 历史别名（兼容老平台下发）=====
                'ocr_meter':           'meter_reading',
                'door_status':         'door_status',       # 消防门
                'violation':           'pedestrian_zone',
                # 老 violation 插件已并入 pedestrian_zone
            }
            # All OCR subtypes share one plugin, but only selected task types run.
            ocr_aliases = {'license_plate': 'plate_recognition', 'ocr_meter': 'meter_reading'}
            ocr_types = set(getattr(cfg, 'METER_TASK_TYPES', {}))
            ocr_types.add('plate_recognition')
            ocr_types.discard('handwriting_ocr')
            for ocr_type in ocr_types:
                type_to_plugin[ocr_type] = 'meter_reading'
            unsupported_items = [
                str(value) for value in items if value not in type_to_plugin
            ]
            if unsupported_items:
                raise ValueError(
                    f"不支持的识别功能项: {', '.join(unsupported_items)}"
                )
            selected_ocr_types = list(dict.fromkeys(
                ocr_aliases.get(value, value) for value in items
                if ocr_aliases.get(value, value) in ocr_types
            ))
            cfg.OCR_AUTO_TASK_TYPES = selected_ocr_types
            # 计算每个插件是否需要开启
            plugin_flags = {}
            for tval, pname in type_to_plugin.items():
                plugin_flags[pname] = plugin_flags.get(pname, False) or (tval in items)

            # 同步全局 ENABLE_* 开关（与 vision_manager.py 的 import 名一致）
            _ENABLE_KEYS = {
                'pedestrian_zone':     'ENABLE_PEDESTRIAN_ZONE',
                'fall':                'ENABLE_FALL_DETECTION',
                'license_plate':       'ENABLE_LICENSE_PLATE',
                'meter_reading':       'ENABLE_METER_READING',
                'handwriting_ocr':     'ENABLE_HANDWRITING_OCR',
                'door_status':          'ENABLE_DOOR_STATUS',
                'trash_bin':           'ENABLE_TRASH_BIN',
                'no_smoking':          'ENABLE_NO_SMOKING',
                'equipment_status':    'ENABLE_EQUIPMENT_STATUS',
                'fire_extinguisher':   'ENABLE_FIRE_EXTINGUISHER',
                'safety_check':        'ENABLE_SAFETY_CHECK',
                'fire_detection':      'ENABLE_FIRE_DETECTION',
                'smoke_person':        'ENABLE_SMOKE_PERSON',
                'puddle_detection':    'ENABLE_PUDDLE_DETECTION',
                'vest':                'ENABLE_VEST',
                'liquid_level':        'ENABLE_LIQUID_LEVEL',
                'leakage':             'ENABLE_LEAKAGE',
                'illegal_parking':     'ENABLE_ILLEGAL_PARKING',
                'trash_detection':     'ENABLE_TRASH_DETECTION',
                'window_status':        'ENABLE_WINDOW_STATUS',
                'pointer_meter_reading': 'ENABLE_POINTER_METER_READING',
                'analog_clock_reading':  'ENABLE_ANALOG_CLOCK_READING',
                'digital_clock_reading': 'ENABLE_DIGITAL_CLOCK_READING',
                'parcel_placement':     'ENABLE_PARCEL_PLACEMENT',
                'corridor_clutter':     'ENABLE_CORRIDOR_CLUTTER',
                'fence_gap':            'ENABLE_FENCE_GAP',
                'general_object_detection': 'ENABLE_GENERAL_OBJECT_DETECTION',

            }
            for pname, ename in _ENABLE_KEYS.items():
                globals()[ename] = plugin_flags.get(pname, False)

            print(f"  📋 识别功能项: {items}")

            failed_plugins = []
            if app and getattr(app, 'vision_manager', None):
                vm = app.vision_manager
                for pname, enabled in plugin_flags.items():
                    try:
                        # 按需加载类插件（config 默认关）要先 load 进内存，set 才生效
                        if enabled and pname not in vm.plugins:
                            loaded = vm.load_plugin(pname)
                            if not loaded:
                                print(f"  ⚠️ 插件 {pname} 按需加载失败，跳过启停")
                                failed_plugins.append(pname)
                                continue
                        if pname == 'meter_reading' and pname in vm.plugins:
                            vm.plugins[pname].set_task_types(selected_ocr_types)
                            print(f"  📋 OCR抓拍类型: {selected_ocr_types}")
                        if pname in (
                            'parcel_placement', 'fence_gap', 'corridor_clutter'
                        ):
                            vm.configured_capture_plugins.discard(pname)
                            if enabled:
                                vm.configured_capture_plugins.add(pname)
                        switched = vm.set_plugin_enabled(pname, enabled)
                        if enabled and not switched:
                            print(f"  ⚠️ 插件 {pname} 启用失败")
                            failed_plugins.append(pname)
                        else:
                            print(f"  ✅ 插件 {pname}: {'开启' if enabled else '关闭'}")
                    except Exception as e:
                        print(f"  ⚠️ 插件 {pname} 切换失败: {e}")
                        failed_plugins.append(pname)
            else:
                print(f"  ⚠️ 视觉管理器未初始化，全局开关已更新但插件未刷新")
                failed_plugins.extend(
                    pname for pname, enabled in plugin_flags.items() if enabled
                )

            if failed_plugins:
                failed = ', '.join(sorted(set(failed_plugins)))
                raise RuntimeError(f"识别插件应用失败: {failed}")

        if 'detection_enabled' in ai and bool(ai['detection_enabled']):
            if app and getattr(app, 'vision_manager', None):
                try:
                    if not app.vision_manager.set_patrol_mode(True):
                        raise RuntimeError("视觉管理器启用自动抓拍失败")
                    print("  ✅ AI识别=开启（视觉管理器已刷新）")
                except Exception as e:
                    print(f"  ❌ 视觉管理器刷新失败: {e}")
                    raise
            else:
                raise RuntimeError("视觉管理器未初始化，无法开启自动抓拍")

        # 5. 置信度阈值
        if 'confidence_threshold' in ai:
            cfg.CONFIDENCE_THRESHOLD = float(ai['confidence_threshold'])
            globals()['CONFIDENCE_THRESHOLD'] = float(ai['confidence_threshold'])
            print(f"  ✅ 置信度阈值={ai['confidence_threshold']}（已更新）")
        return True

    def _apply_alarm_config_live(self, config, cfg, app):
        """爆闪灯开关：平台 device_type=alarm 下发 → 继电器通道1。闪烁频率对继电器无效，忽略。"""
        self._apply_relay_switch(config, app, is_illumination=False, label='爆闪灯')

    def _apply_lighting_config_live(self, config, cfg, app):
        """照明灯开关：平台 device_type=lighting 下发 → 继电器通道2。"""
        self._apply_relay_switch(config, app, is_illumination=True, label='照明灯')

    def _apply_relay_switch(self, config, app, is_illumination, label):
        """按平台下发的 enabled 通断对应的继电器通道。"""
        import json
        print(f"  📦 平台下发完整 {label} 配置: {json.dumps(config, ensure_ascii=False)}")
        device = config.get('device', {})
        relay = getattr(app, 'alarm', None)
        if not relay:
            print("  ⚠️ 继电器未初始化，忽略本次下发")
            return

        device_id = device.get('device_id') or ''
        device_name = device.get('device_name') or ''
        print(f"  ℹ️ {label}（device_id={device_id!r}, device_name={device_name!r}）")

        if 'enabled' not in device:
            return

        raw = device['enabled']
        enabled = self._parse_bool(raw)
        try:
            if is_illumination:
                (relay.illumination_on if enabled else relay.illumination_off)()
            else:
                (relay.flash_on if enabled else relay.flash_off)()
            print(f"  ✅ {label}={'开' if enabled else '关'} (原始值: {raw!r})")
        except Exception as e:
            print(f"  ⚠️ {label}控制失败: {e}")

        if not is_illumination and 'flash_interval_ms' in config.get('alarm', {}):
            print("  ℹ️ 继电器不支持调频，已忽略 flash_interval_ms")

    def _parse_bool(self, val):
        """把平台下发的各种 true/false 形式统一转成布尔值"""
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("true", "1", "yes", "on")
        if isinstance(val, (int, float)):
            return bool(val)
        return bool(val)

    def _stop_voice_module_safely(self, app, goodbye_msg=None):
        """安全停止语音模块 + 交互循环（按信号→等待→清理的顺序）

        顺序：
        1) 全局标志 GlobalState.voice_loop_stop → VadRecorder 立即中止 arecord 子进程
        2) app._voice_loop_running=False → _voice_loop while 下一次迭代退出
        3) voice_module.stop() → VM 自己的 _stopped=True，listen() 内循环返回 ""
        4) 等最多 2s 让 _voice_loop_running 变 False（意味着线程已走到 finally 清理）
        5) 如传 goodbye_msg，则在旧 voice_module 上播报（不开启新循环）
        6) 最后 app.voice_module = None
        """
        if not getattr(app, 'voice_module', None):
            return

        try:
            # 1) 立全局中止标志 — VadRecorder.record() 会在下一帧读到并立即终止 arecord
            GlobalState.voice_loop_stop = True
            # 2) 标记循环不再继续
            app._voice_loop_running = False
            # 3) VM 自己的 stop()（双重保险）
            try:
                app.voice_module.stop()
            except Exception:
                pass

            # 4) 最多等 2s 让 _voice_loop 的 finally 把 _voice_loop_running 彻底清掉
            for _ in range(20):
                if not getattr(app, '_voice_loop_running', False):
                    break
                time.sleep(0.1)
            if getattr(app, '_voice_loop_running', False):
                print("  ⚠️ 等待语音循环退出超时，强制清理")
                app._voice_loop_running = False

            # 5) 播报告别语（使用旧 VM）
            if goodbye_msg:
                try:
                    # 先临时清掉"停止播报"的标志，让 speak 能走 TTS 流程
                    GlobalState.voice_loop_stop = False
                    app.voice_module.tts.mic_enabled = True  # 允许 TTS 内部执行
                    app.voice_module.speak(goodbye_msg, interruptible=False, timeout=10)
                    # 播完后再恢复停止标志
                    GlobalState.voice_loop_stop = True
                    # 再给点时间让最后那句 TTS 的回声消散（避免被重启后的循环抓到）
                    time.sleep(0.8)
                except Exception as e:
                    print(f"  ⚠️ 告别播报失败(忽略): {e}")
        except Exception as e:
            print(f"  ❌ 停止语音模块流程异常: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 6) 置空 → 彻底释放
            try:
                # 再杀一次 arecord/aplay 残留，避免下次启动报错
                if getattr(app.voice_module, 'tts', None):
                    try:
                        app.voice_module.tts.kill_audio_process()
                    except Exception:
                        pass
            except Exception:
                pass
            app.voice_module = None
            GlobalState.voice_loop_stop = False  # 重置标志（下次开启时可用）
            print("  ✅ 语音模块已安全停止，交互循环已退出")

    # ==================== 双向对讲（平台远端原声互传）====================
    def _get_intercom(self, app, create=True):
        """取（或懒创建）IntercomManager"""
        if app is None:
            return None
        im = getattr(app, 'intercom_module', None)
        if im is None and create:
            from voice_plugins.intercom import IntercomManager
            im = IntercomManager(sio=robot_socket.sio)
            app.intercom_module = im
        return im

    def _on_intercom_event(self, action, data):
        """socket 回调入口（固定注册，避免平台先发 intercom 事件被丢弃）"""
        app = getattr(self, '_app_ref', None)
        self._handle_intercom_event(app, action, data)

    def _start_intercom(self, app):
        """开启对讲：先停唤醒词语音循环释放声卡，再启动对讲"""
        # 顺序很重要：必须先让语音循环退出并杀掉它的 arecord/aplay，
        # 再创建 IntercomManager（构造函数里会 pkill 残留进程并占卡）
        if app is not None and getattr(app, 'voice_module', None) is not None:
            print("  🔇 暂停唤醒词语音循环，给对讲让出声卡")
            self._stop_voice_module_safely(app, goodbye_msg=None)

        im = self._get_intercom(app)
        if im is None:
            return False

        ok = im.start()
        if ok:
            print("  ✅ 双向对讲已就绪（等待平台下发 talking=true）")
        return ok

    def _stop_intercom(self, app):
        """关闭对讲"""
        im = getattr(app, 'intercom_module', None) if app is not None else None
        if im is None:
            return
        im.stop()
        print("  ✅ 双向对讲已关闭")

    def _handle_intercom_event(self, app, action, data):
        """平台对讲事件入口：start / stop / talking / audio"""
        im = self._get_intercom(app, create=False)

        if action == 'start':
            if im is not None and im.is_active():
                return
            self._start_intercom(app)
            return

        if im is None:
            return

        if action == 'stop':
            im.set_talking(False)
            im.stop()
        elif action == 'talking':
            im.set_talking(data.get('talking', False))
        elif action == 'audio':
            raw = data.get('data')
            if isinstance(raw, (bytes, bytearray)):
                im.feed_audio(bytes(raw))
            elif isinstance(raw, str):
                # 平台以 base64 文本帧下发
                try:
                    import base64
                    im.feed_audio(base64.b64decode(raw))
                except Exception as e:
                    print(f"⚠️ base64 音频帧解码失败: {e}")

    def _apply_microphone_config_live(self, config, cfg, app):
        """麦克风配置：加载/停止语音模块、更新音量、重启TTS"""
        device = config.get('device', {})
        audio = config.get('audio', {})
        voice = config.get('voice', {})
        intercom = config.get('intercom', {})

        if 'enabled' in device:
            print(f"  ℹ️ 麦克风={'开' if device['enabled'] else '关'}")

        # 双向对讲开关变更 → 立即启停对讲（开启时会先停掉唤醒词语音循环避让声卡）
        if 'enabled' in intercom:
            want = bool(intercom['enabled'])
            print(f"  🎙️ 双向对讲={'开' if want else '关'}")
            if want:
                self._start_intercom(app)
            else:
                self._stop_intercom(app)

        # 音量调节 → 即时更新 VUI
        if 'gain_db' in audio:
            vol = min(10, max(0, int(audio['gain_db']) // 3))
            cfg.VUI_CONFIG['default_volume'] = vol
            globals()['VUI_CONFIG']['default_volume'] = vol
            if app and getattr(app, 'vui_controller', None):
                try:
                    # VuiController 没有 set_volume，用 _set_volume；失败也不影响
                    if hasattr(app.vui_controller, '_set_volume'):
                        app.vui_controller._set_volume(vol)
                    elif hasattr(app.vui_controller, 'set_volume'):
                        app.vui_controller.set_volume(vol)
                    print(f"  ✅ 音量已设置为 {audio['gain_db']}dB (level={vol})")
                except Exception as e:
                    print(f"  ⚠️ VUI音量设置失败: {e}（全局变量已更新）")
            else:
                print(f"  ⚠️ VUI控制器未初始化，全局变量已更新")

        # TTS模式 → 更新全局变量 + 【安全】重启 VoiceManager 让新模式生效
        tts_mode_changed = False
        if 'tts_mode' in voice:
            mode = voice['tts_mode']
            if mode == '在线':
                cfg.VOICE_TTS_MODE = 'edge'
                globals()['VOICE_TTS_MODE'] = 'edge'
            elif mode == '离线':
                cfg.VOICE_TTS_MODE = 'piper'
                globals()['VOICE_TTS_MODE'] = 'piper'

            if app and getattr(app, 'voice_module', None):
                # 记录循环原来是否在跑，重启完要恢复
                loop_was_running = getattr(app, '_voice_loop_running', False)
                try:
                    print(f"  🔄 TTS模式变更为 {mode}，安全重启语音模块...")
                    # 先安全停旧的（不播报告别语，因为我们要在新 VM 上重启）
                    self._stop_voice_module_safely(app, goodbye_msg=None)
                    # 重置停止标志，让新 VM 能正常工作
                    GlobalState.voice_loop_stop = False
                    # 重新加载
                    from voice_plugins.voice_manager import VoiceManager
                    app.voice_module = VoiceManager()
                    print(f"  ✅ 语音模块已重启（TTS模式={mode}）")
                    # 如果循环之前在跑，就重新拉起一条新线程
                    if loop_was_running and getattr(app, 'voice_module', None):
                        t = threading.Thread(target=app._voice_loop, daemon=True)
                        t.start()
                        print("  ✅ 语音交互循环已随模块重启一并恢复")
                    tts_mode_changed = True
                except Exception as e:
                    print(f"  ❌ 重启语音模块失败: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"  ✅ TTS模式={mode}（已更新，语音模块未加载，下次加载时生效）")

        # 人声配置 → 更新全局变量
        if 'voice_type' in voice:
            vt = voice['voice_type']
            voice_map = {
                '女声-温柔': 'zh-CN-XiaoyiNeural',
                '女声-活泼': 'zh-CN-XiaomoNeural',
                '男声-稳重': 'zh-CN-YunjianNeural',
                '男声-浑厚': 'zh-CN-YunyangNeural',
            }
            for k, v in voice_map.items():
                if k in vt:
                    cfg.VOICE_EDGE_TTS_VOICE = v
                    globals()['VOICE_EDGE_TTS_VOICE'] = v
                    print(f"  ✅ 人声={k}（已更新）")
                    break

        # AI语音对讲功能开关 → 加载/停止语音模块 + 启动/停止交互循环
        if 'voice_enabled' in voice:
            voice_on = bool(voice['voice_enabled'])
            if app:
                if voice_on:
                    # 开启：加载语音模块（如果未加载）
                    if not getattr(app, 'voice_module', None):
                        try:
                            print("  🔄 正在加载语音模块（ASR+TTS+VAD）...")
                            GlobalState.voice_loop_stop = False  # 确保启动前标志是关的
                            from voice_plugins.voice_manager import VoiceManager
                            app.voice_module = VoiceManager()
                            print("  ✅ 语音模块加载成功")
                        except Exception as e:
                            print(f"  ❌ 语音模块加载失败: {e}")
                            import traceback
                            traceback.print_exc()
                    else:
                        # 已存在 VM，也确保停止标志复位
                        GlobalState.voice_loop_stop = False

                    # 播报
                    if getattr(app, 'voice_module', None):
                        try:
                            app.voice_module.speak("语音功能已开启", interruptible=False)
                            print("  ✅ 已播报：语音功能已开启")
                        except Exception as e:
                            print(f"  ⚠️ 播报失败: {e}")
                    # 启动语音交互循环（如未在运行）
                    if getattr(app, 'voice_module', None) and not getattr(app, '_voice_loop_running', False):
                        threading.Thread(target=app._voice_loop, daemon=True).start()
                        print("  ✅ 语音交互循环已启动（进入对讲模式）")
                else:
                    # 关闭：使用安全停止流程（先停循环再释放，避免 NoneType.listen 崩溃）
                    if getattr(app, 'voice_module', None):
                        self._stop_voice_module_safely(app, goodbye_msg="语音功能已关闭")
            else:
                print(f"  ⚠️ app 未初始化，无法加载语音模块")

    def _handle_command(self, cmd):
        cmd_type = cmd.get("type")
        cmd_data = cmd.get("data", {})

        # ==================== 巡检任务控制 ====================
        if cmd_type == "start_task":
            # ✅ 流程：TaskExecutor 接管 → 发工单给导航组 → 等回执 → 视觉检测 → 上报平台
            task_name = cmd_data.get('task_name') or cmd_data.get('name', '未命名')
            print(f"📋 [任务] 收到工单: {task_name}")

            self._current_task_id = cmd_data.get('task_id') or cmd_data.get('id')
            self._current_task_name = task_name

            points = (cmd_data.get('points')
                      or cmd_data.get('checkpoints')
                      or cmd_data.get('waypoints')
                      or cmd_data.get('targets')
                      or [])

            # 构造 TaskExecutor 期望的 task_data
            task_data = {
                'id': self._current_task_id,
                'task_id': self._current_task_id,
                'name': task_name,
                'points': points,
                # 平台下发的电量回充阈值（%）：不传则用 config.AUTO_CHARGE_CONFIG.default_threshold
                'charge_threshold': cmd_data.get('charge_threshold'),
            }

            # IMU/位姿上报进入任务模式
            if self.position_reporter:
                self.position_reporter.set_task_active(True, self._current_task_id)
                self.position_reporter.start_llio_odom_subscriber()

            # 启动 TaskExecutor（后台线程：发工单 → 等回执 → 视觉检测 → 上报）
            if self.task_executor:
                ok = self.task_executor.start_task(task_data)
                # TaskExecutor.start_task 内部会 emit task_status_update('started')，
                # 不需要再发单独的 task_received 回执。
                if not ok:
                    print("⚠️ [任务] TaskExecutor 启动失败（可能上一个任务未结束）")
            else:
                print("⚠️ [任务] TaskExecutor 未初始化")
            return True

        elif cmd_type == "stop_task":
            print("🛑 [任务] 收到停止任务指令")
            if self.task_executor:
                self.task_executor.stop_task()
            if self.position_reporter:
                self.position_reporter.set_task_active(False)
                self.position_reporter.stop_llio_odom_subscriber()
            return True

        elif cmd_type == "pause_task":
            print("⏸️ [任务] 收到暂停任务指令")
            if self.task_executor:
                self.task_executor.pause_task()
            return True

        elif cmd_type == "resume_task":
            print("▶️ [任务] 收到恢复任务指令")
            if self.task_executor:
                self.task_executor.resume_task()
            return True

        elif cmd_type == "arrive":
            print(f"🎮 [任务] 收到手动到达确认: {cmd_data}")
            if self.task_executor:
                self.task_executor.confirm_arrived()
            return True

        elif cmd_type == "reset_task":
            print(f"🔧 [任务] 收到强制重置任务指令: {cmd_data}")
            if self.task_executor:
                self.task_executor.force_reset()
            if self.position_reporter:
                self.position_reporter.set_task_active(False)
            return True

        # ==================== 原有控制指令 ====================
        elif cmd_type == "action":
            action_name = cmd_data.get("name")
            # 充电保护：充电等待期间屏蔽平台姿态/动作类指令。
            # 背景：平台"到点联动"会对充电点也下发 stand/stand_down（充电点到达上报 arrived 后触发），
            # 会打乱本地充电对接姿态（坐下充电），所以充电中一律拦掉（stop 除外）。
            if (self.task_executor and getattr(self.task_executor, 'is_charging', lambda: False)()
                    and action_name in ACTION_NAME_MAP and action_name != 'stop'):
                print(f"🔌 [充电保护] 充电中，忽略平台到点联动动作: {action_name}")
                return True
            self.action_controller.execute_action(action_name)

        elif cmd_type == "motion":
            x = cmd_data.get("x", 0)
            y = cmd_data.get("y", 0)
            z = cmd_data.get("z", 0)
            self.action_controller.move_step(x, y, z)

        elif cmd_type == "mode":
            mode = cmd_data.get("mode")
            self.action_controller.robot.set_motion_mode(mode)
            print(f"🔄 切换模式: {mode}")

        elif cmd_type == "stop":
            print("🛑 收到停止指令")
            self.action_controller.robot.stop()

        elif cmd_type == "ptz":
            direction = cmd_data.get("direction")
            speed = cmd_data.get("speed", 5)
            print(f"📷 云台控制: {direction} (速度: {speed}, 模式: {cfg.CAMERA_MODE})")

            ptz = c12pro_client if cfg.CAMERA_MODE == "c12pro_dual" else ptz_client

            if direction == "up":
                ptz.up()
            elif direction == "down":
                ptz.down()
            elif direction == "left":
                ptz.left()
            elif direction == "right":
                ptz.right()
            elif direction == "zoom_in":
                try:
                    ptz.zoom_in()
                except Exception as e:
                    print(f"⚠️ {e}")
            elif direction == "zoom_out":
                try:
                    ptz.zoom_out()
                except Exception as e:
                    print(f"⚠️ {e}")
            elif direction == "stop":
                pass
            else:
                print(f"⚠️ 未知方向: {direction}")

        elif cmd_type == "navigate_to":
            nav_x = cmd_data.get("x", 0)
            nav_y = cmd_data.get("y", 0)
            nav_yaw = cmd_data.get("yaw", 0)
            print(f"🧭 收到导航指令: x={nav_x}, y={nav_y}, yaw={nav_yaw}")
            try:
                self.action_controller.robot.navigate_to(nav_x, nav_y, nav_yaw)
                print(f"✅ 导航指令已下发到 UnitreeGo2")
            except Exception as e:
                print(f"❌ 导航指令下发失败: {e}")
                import traceback
                traceback.print_exc()

        elif cmd_type == "checkpoint":
            # 接收平台下发的巡检点命令：获取机器人当前点位，立即上报给平台
            # （平台"当前点位打点"/"发送给机器人"等功能据此拿到机器人实时位置，
            #   突破 position_reporter 仅任务中上报的限制）
            cp_name = cmd_data.get("checkpoint_name", "")
            print(f"📍 [点位] 收到平台 checkpoint 指令: name={cp_name}, data={cmd_data}")
            if self.position_reporter:
                # ✅ 按需启动 llio odom 订阅 (只为了拿当前 xy)
                self.position_reporter.start_llio_odom_subscriber()
                # 等待第一帧数据到达（最多 1 秒）
                waited = 0.0
                while self.position_reporter._llio_odom_pose is None and waited < 1.0:
                    time.sleep(0.05)
                    waited += 0.05
                pose = self.position_reporter.report_once()
                if pose is None:
                    # ⚠️ 话题还没拿到 (SLAM 同事可能还没做好), 回执 0,0 占位
                    pose = {
                        'x': 0.0,
                        'y': 0.0,
                        'z': 0.0,
                        'roll': 0.0,
                        'pitch': 0.0,
                        'yaw': 0.0,
                        'timestamp': time.time(),
                        'source': 'placeholder',
                    }
                    print(f"⚠️ [点位] llio 话题暂无数据, 回执占位 0,0")
                # ✅ 显式 emit robot_position_update 事件 (确保前端拿到 data)
                try:
                    if self.position_reporter.socket and self.position_reporter.socket.connected and self.position_reporter.socket.registered:
                        self.position_reporter.socket.emit('robot_position_update', {
                            'task_id': None,
                            'x': round(pose.get('x', 0), 3),
                            'y': round(pose.get('y', 0), 3),
                            'z': round(pose.get('z', 0), 3),
                            'roll': round(pose.get('roll', 0), 3),
                            'pitch': round(pose.get('pitch', 0), 3),
                            'yaw': round(pose.get('yaw', 0), 3),
                            'timestamp': pose.get('timestamp', time.time()),
                            'source': pose.get('source', 'llio_odom'),
                        })
                        print(f"📡 [点位] 已 emit robot_position_update 事件")
                except Exception as e:
                    print(f"⚠️ [点位] emit 失败: {e}")
                print(f"✅ [点位] 已将当前点位上报给平台: "
                      f"x={pose.get('x', 0)}, y={pose.get('y', 0)}, yaw={pose.get('yaw', 0)}")
                # 把位姿带回 command_result，让前端能精确对应到本次指令
                return {"type": "checkpoint", "data": pose}
            else:
                print("⚠️ [点位] position_reporter 未初始化，无法上报当前点位")
                return {"type": "checkpoint", "data": {
                    'x': 0.0, 'y': 0.0, 'z': 0.0,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'timestamp': time.time(),
                    'source': 'no_reporter',
                }}

        elif cmd_type == "stop_nav":
            print("⏹ 收到停止导航指令")
            try:
                self.action_controller.robot.stop_navigate()
            except Exception as e:
                print(f"❌ 停止导航失败: {e}")

        else:
            print(f"⚠️ 不支持的指令类型: {cmd_type}")


class Go2App:
    def __init__(self):
        print("=" * 60)
        print("🚀 初始化 Go2 控制应用【分段启动+全功能保留】")
        print("=" * 60)

        # ===================== 第一段：底层DDS通信（全局仅初始化一次，防网卡崩溃） =====================
        global DDS_INITIALIZED
        print("\n【阶段1/11】初始化DDS底层通信...")
        if not DDS_INITIALIZED:
            try:
                ChannelFactoryInitialize(0, ROBOT_NET_INTERFACE)
                DDS_INITIALIZED = True
                print("✅ DDS 通信初始化完成")
            except Exception as e:
                print(f"ℹ️ DDS 已存在，跳过初始化: {e}")
                DDS_INITIALIZED = True
        else:
            print("ℹ️ DDS 已初始化，跳过")
        time.sleep(0.5)

        # ===================== 第二段：机器人核心运动模块 =====================
        print("\n【阶段2/11】初始化机器人运动模块...")
        self.robot = UnitreeGo2(ROBOT_NET_INTERFACE, skip_dds_init=True)
        self.robot.set_motion_mode(ROBOT_MOTION_MODE)
        print("✅ 机器人运动模块就绪")
        time.sleep(1)

        # ===================== 第三段：机器人状态模块 =====================
        print("\n【阶段3/11】初始化状态模块...")
        self.state = RobotState(skip_dds_init=True)
        print("✅ 状态模块就绪")
        time.sleep(1)

        # ===================== 第四段：动作控制器 + 上传服务 =====================
        print("\n【阶段4/11】初始化动作与上传服务...")
        self.action_controller = RobotActionController(self.robot)
        self.upload_controller = WebUploadController(self.state)
        print("✅ 动作控制器、Web上传服务就绪")
        time.sleep(1)
        # 雷达控制器
        print("\n【阶段5/11】初始化雷达控制...")
        self.lidar_ctrl = None
        try:
            self.lidar_ctrl = LidarController()
            print("✅ 雷达控制器初始化完成")
        except Exception as e:
            print(f"⚠️ 雷达控制器初始化失败: {e}")
        # ===================== 第五段：语音 & VUI 模块 =====================
        self.voice_module = None
        if ENABLE_VOICE:
            from config import VOICE_ASR_MODE, VOICE_TTS_MODE
            print(f"   → ASR模式: {VOICE_ASR_MODE}  TTS模式: {VOICE_TTS_MODE}")
            self.voice_module = VoiceManager()
            print("✅ 语音模块就绪")
            if self.voice_module:
                self.voice_module.speak("语音功能已准备就绪", interruptible=False)
        else:
            print("⏸️ 语音模块已禁用")

        self.vui_controller = None
        if self.voice_module:
            try:
                self.vui_controller = VuiController(self.voice_module.speak)
                print("✅ VUI控制器就绪（音量/灯光）")
            except Exception as e:
                print(f"❌ VUI控制器初始化失败: {e}")
        time.sleep(1)

        # ===================== 视觉AI初始化 =====================
        print("\n【阶段6/11】初始化视觉AI模块...")
        self.vision_plugin = None
        try:
            self.vision_manager = VisionManager()
            self.vision_plugin = self.vision_manager.get_active_plugin()
            print("✅ 视觉AI就绪（所有模型已加载）")
        except Exception as e:
            print(f"⚠️ 视觉AI初始化失败: {e}")
        time.sleep(0.2)

        # ===================== 继电器灯光控制初始化 =====================
        print("\n【阶段7/11】初始化继电器灯光控制（通道1=爆闪灯 通道2=照明灯）...")
        self.alarm = None
        try:
            self.alarm = RelayController()
            self.alarm.flash_on()
            print("✅ 继电器已连接，爆闪灯已开启")
        except Exception as e:
            print(f"⚠️ 继电器初始化失败: {e}")
        time.sleep(0.2)

        self.nav_manager = None
        try:
            self.sport_client = SportClient()
            self.sport_client.SetTimeout(3.0)
            self.sport_client.Init()
            self.nav_manager = NavManager(sport_client=self.sport_client, unitree_robot=self.robot)
            self.nav_manager.set_callbacks(
                pointcloud_cb=lambda data: upload_client.upload_pointcloud(data),
                odom_cb=lambda topic, data: upload_client.upload_odom(topic, data),
                slam_info_cb=lambda topic, data: upload_client.upload_slam_info(topic, data)
            )
            print("✅ 运动客户端、导航管理器就绪")
        except Exception as e:
            print(f"❌ 导航管理器初始化失败: {e}")
        time.sleep(1)

        # ===================== 第六段半：巡检任务执行器 + 位姿上报 ====================
        print("\n【阶段8/11】初始化巡检任务执行器...")
        self.task_executor = None
        self.position_reporter = None
        self.global_plan_sub = None
        # SLAM 导航开关：当前 SLAM 未完成，设为 False，任务执行时跳过导航直接巡检
        SLAM_ENABLED = False
        try:
            # 启动全局规划路径子进程（rclpy 独立进程，避免 CUDA 冲突）
            try:
                self.global_plan_sub = GlobalPlanSubprocess()
                self.global_plan_sub.start()
                print("✅ 全局规划路径监听子进程已启动（/transformed_global_plan）")
            except Exception as e:
                print(f"⚠️ 全局规划路径监听子进程启动失败: {e}")
                self.global_plan_sub = None

            # 自动回充：常驻电量监听线程（低电窗口 + 充满判定）
            self.battery_monitor = BatteryMonitor(self.state)
            self.battery_monitor.start()
            print("✅ 电量监听线程已启动（自动回充）")

            # RTK/GPS 卫星状态：串口 NMEA 监听 + 周期上报巡检平台
            self.nmea_monitor = None
            rtk_cfg = globals().get('RTK_CONFIG', {})
            if rtk_cfg.get('enabled', True):
                try:
                    self.nmea_monitor = NmeaMonitor(
                        port=rtk_cfg.get('port', '/dev/ttyUSB1'),
                        baudrate=rtk_cfg.get('baudrate', 115200),
                        timeout=rtk_cfg.get('serial_timeout', 1),
                    )
                    if self.nmea_monitor.start():
                        if globals().get('ENABLE_RTK_REPORT', True):
                            upload_client.start_rtk_report_timer(self.nmea_monitor, rtk_cfg.get('report_interval'))
                            print("✅ RTK 卫星状态监听 + 周期上报已启动")
                        else:
                            print("✅ RTK 串口监听已启动（周期上报已禁用 ENABLE_RTK_REPORT=False）")
                    else:
                        print("⏸️ RTK 串口监听启动失败（周期上报跳过）")
                except Exception as e:
                    print(f"⚠️ RTK 监听启动异常: {e}")
                    self.nmea_monitor = None
            else:
                print("⏸️ RTK 监听已禁用（config.RTK_CONFIG.enabled=False）")

            self.task_executor = TaskExecutor(
                nav_manager=self.nav_manager,
                vision_manager=getattr(self, 'vision_manager', None),
                upload_client=upload_client,
                robot_socket=robot_socket if ENABLE_REMOTE_CONTROL else None,
                slam_enabled=SLAM_ENABLED,
                alarm=self.alarm,
                voice_manager=getattr(self, 'voice_module', None),
                global_plan_sub=self.global_plan_sub,
                battery_monitor=self.battery_monitor,
                unitree_robot=self.robot,
                # 云台：工单巡检点带 ptz 角度时，先转到预设角度再拍照，拍完归零
                ptz_client=c12pro_client if cfg.CAMERA_MODE == "c12pro_dual" else ptz_client,
            )
            print(f"✅ 巡检任务执行器就绪（SLAM导航={'开启' if SLAM_ENABLED else '关闭'}）")

            self.position_reporter = PositionReporter(
                nav_manager=self.nav_manager,
                robot_state=self.state,
                robot_socket=robot_socket if ENABLE_REMOTE_CONTROL else None,
                upload_client=upload_client,
                unitree_robot=self.robot  # 传入 UnitreeGo2，获取 SportModeState 世界坐标位置
            )
            self.position_reporter.start()
            # ✅ ROS2 话题 /llio_mls/mapping/odometry 订阅改为按需启动：
            #    平台下发 start_task 之后才订阅, stop_task 之后停止
            # self.position_reporter.start_llio_odom_subscriber()
            print("✅ 位姿上报服务已启动（按需订阅 /dds/llio/odometry）")

            # 设置任务结束回调：任务自然完成/停止/异常时，自动关闭位姿上报
            self.task_executor.set_task_end_callback(
                lambda reason: self.position_reporter.set_task_active(False)
            )
        except Exception as e:
            print(f"⚠️ 巡检任务执行器初始化失败: {e}")
        time.sleep(0.5)

        # ===================== 第七段：远程Socket控制 =====================
        print("\n【阶段9/11】初始化远程控制服务...")
        self.remote_controller = None
        if ENABLE_REMOTE_CONTROL:
            self.remote_controller = RemoteController(
                self.action_controller,
                self.nav_manager,
                task_executor=self.task_executor,
                position_reporter=self.position_reporter
            )
            self.remote_controller._app_ref = self  # 让 RemoteController 能访问推流等模块
            robot_socket.start()
            print("✅ 远程Socket服务已启动")
        else:
            print("⏸️ 远程控制已禁用")
        time.sleep(1)

        # ===================== 第八段：相机推流（可通过 config.ENABLE_STREAM_PUSH 彻底关闭） =====================
        print("\n【阶段10/11】初始化相机推流服务...")
        self.stream_pusher = None
        self.front_camera_pusher = None
        try:
            push_enabled = globals().get("ENABLE_STREAM_PUSH", True)
            if not push_enabled:
                print("⏸️ 相机推流已禁用（config ENABLE_STREAM_PUSH=False），仅做本地识别/抓拍")
            else:
                # 1) 可见光主码流推流
                self.stream_pusher = StreamPusher()
                self.stream_pusher.push_url = TCP_PUSH_URL
                # ✨ 关键：VisionManager 已统一拉可见光流并解码成 BGR，
                # 直接把 capture_frame 回调注入 StreamPusher，让 ffmpeg 只做编码/推流。
                vm = getattr(self, "vision_manager", None)
                if vm is not None and callable(getattr(vm, "capture_frame", None)):
                    self.stream_pusher.set_frame_source(vm.capture_frame)
                    info = vm.get_latest_frame_info()
                    cam_name = "云卓可见光" if cfg.CAMERA_MODE == "c12pro_dual" else "海康云台"
                    print(f"   ✅ 推流模式：共享 VisionManager 解码帧（{cam_name}）")
                    print(f"      共享帧状态: {info}")
                else:
                    mode_name = "云卓" if cfg.CAMERA_MODE == "c12pro_dual" else "海康"
                    print(f"   ⚠️  未拿到 VisionManager，回退到老模式（ffmpeg 自己拉 {mode_name} RTSP）")
                    print(f"   源地址: {c12pro_client.rtsp_url if cfg.CAMERA_MODE == 'c12pro_dual' else ptz_client.rtsp_url}")
                print(f"   推流目标(可见光): {self.stream_pusher.push_url}")
                self.stream_pusher.start()

                # 2) 第二路推流（云卓红外 / 机器狗前置相机）
                try:
                    if cfg.CAMERA_MODE == "c12pro_dual":
                        self.front_camera_pusher = FrontCameraPusher()
                    else:
                        self.front_camera_pusher = FrontCameraPusher(ROBOT_NET_INTERFACE)
                    self.front_camera_pusher._restart_delay = 10
                    self.front_camera_pusher._max_retries = 5
                    self.front_camera_pusher.push_url = THERMAL_PUSH_URL
                    second_name = "红外热成像" if cfg.CAMERA_MODE == "c12pro_dual" else "前置相机"
                    print(f"   推流目标({second_name}): {self.front_camera_pusher.push_url}")
                    self.front_camera_pusher.start()
                except Exception as e2:
                    print(f"   ⚠️ 第二路推流启动失败: {e2}")
                print(f"✅ 相机推流服务已启动")
        except Exception as e:
            print(f"⚠️ 推流启动警告: {e}")

        # 云卓模式下开启姿态回传
        if cfg.CAMERA_MODE == "c12pro_dual":
            try:
                c12pro_client.enable_attitude_push()
                print("✅ 云卓云台姿态回传已开启")
            except Exception as e:
                print(f"⚠️ 云卓云台姿态回传开启失败: {e}")

            # 识别到云卓云台：初始化时把可见光默认变焦上抬 N 档（后台执行，不阻塞启动）
            boost = int(cfg.C12PRO_CONFIG.get("default_zoom_boost", 0) or 0)
            if boost > 0:
                threading.Thread(
                    target=c12pro_client.apply_default_zoom, args=(boost,), daemon=True
                ).start()

        # 启动上传循环
        self.upload_controller.start()

        # 启动机器人日志实时上传（把当前 demo_app 日志文件推到平台）
        try:
            robot_log_uploader.log_path = _LOG_FILE
            robot_log_uploader.start()
        except Exception as e:
            print(f"⚠️ 日志上传服务启动失败: {e}")

        # 本地文件自动清理（抓拍+日志超期自动删，防存储写满）
        try:
            from common.file_cleaner import FileCleaner
            self.file_cleaner = FileCleaner(CLEANUP_CONFIG)
            self.file_cleaner.start()
        except Exception as e:
            print(f"⚠️ 文件自动清理启动失败: {e}")
            self.file_cleaner = None

        print("\n" + "=" * 60)
        print("🎉 所有模块分段初始化完成，全功能就绪！")
        print("=" * 60)

        # ===================== 阶段阶段11/11：工单透传发布器 + 完成回执订阅 =====================
        # 用于把平台下发的工单转发给导航组（订阅 rt/yk/workorder 的同事）
        # 同时订阅同一话题，等待同事回的"完成"信息，转发给平台
        # 初始化时不重复 init_dds（前面已 ChannelFactoryInitialize 过）
        self.workorder_pub = None
        self._current_task_id = None
        self._current_task_name = None
        try:
            from task.workorder_publisher import WorkorderPublisher
            self.workorder_pub = WorkorderPublisher(init_dds=False)

            # ✅ 只启动 /dds/result 订阅（TaskExecutor 通过 publish_and_wait_result 用 Event 机制等回执）
            #    不再设 on_completed 回调（TaskExecutor 自己 emit checkpoint_reached/task_completed）
            self.workorder_pub._start_dds_result_subscription()
            print("✅ [阶段11/11] 工单发布器 + /dds/result 订阅已就绪")

            # ✅ 关键：把 publisher 引用注入到已创建的 Remote Controller
            if self.remote_controller is not None:
                self.remote_controller.workorder_pub = self.workorder_pub
                print("   ↪️ 已将 workorder_pub 注入到 RemoteController")
            # ✅ 同步注入到 TaskExecutor（导航阶段用它发工单+等回执）
            if self.task_executor is not None:
                self.task_executor.workorder_pub = self.workorder_pub
                print("   ↪️ 已将 workorder_pub 注入到 TaskExecutor")
        except Exception as e:
            print(f"⚠️ [阶段11/11] 工单透传发布器初始化失败: {e}")
            import traceback
            traceback.print_exc()

    def _llm_chat_worker(self, text):
        reply, is_preset = self.voice_module.ask_ollama(text)
        if reply:
            # 预设问答不可被打断，其他可以
            self.voice_module.speak(reply, interruptible=not is_preset, is_preset_answer=is_preset)

    def run(self):
        # 视觉AI预览窗口和自主抓拍模式默认不启动，推理仅在到达巡检点时由 TaskExecutor 触发
        try:
            # 主循环：当有语音模块时跑 _voice_loop；无则空闲 sleep
            # 注意：_voice_loop 可能在运行中因"关闭语音对讲"配置而正常返回，
            # 此时不能走 finally: self.stop()（否则所有服务会被停掉），
            # 而是应该无缝切回空闲 sleep 循环，等待下一次通过配置重新开启。
            while True:
                if self.voice_module:
                    self._voice_loop()
                    # 走到这里：要么循环因 voice_enabled=False 退出（需继续保持进程）
                    # 要么异常（except 块里会打日志，但 finally 已把 _voice_loop_running=False 清了）
                    # 为避免立即又因 voice_module=None 时重新进循环，短暂 sleep 再判断
                    time.sleep(0.5)
                else:
                    # 空闲模式：周期性检查是否被配置回调重新赋予了 voice_module
                    time.sleep(1)
        except KeyboardInterrupt:
            print("\n👋 收到退出信号，准备停止服务")
        finally:
            self.stop()

    def _voice_loop(self):
        """语音交互循环，可由 run() 或配置变更时启动

        安全退出机制：
        - 每次 while 迭代开始都检查 self.voice_module 是否存在 + self._voice_loop_running 标志
        - 外部关闭对讲时先置 GlobalState.voice_loop_stop=True，listen() 会返回空字符串触发 break
        - 绝对禁止在语音模块已释放时仍调用 .listen() → 避免 'NoneType has no attribute listen'
        """
        if not self.voice_module:
            return
        if getattr(self, '_voice_loop_running', False):
            print("⚠️ 语音交互循环已在运行")
            return
        self._voice_loop_running = True

        print("\n🔊 语音交互已开启（唤醒词模式）")
        print("📝 唤醒词: 小柯小柯")
        print("📝 语音指令示例: 动作控制 | 模式切换 | 聊天对话 | 声光报警\n")

        try:
            while True:
                # ---------- 循环开始的安全检查（退出条件 1）----------
                if self.voice_module is None or not getattr(self, '_voice_loop_running', False):
                    print("🛑 _voice_loop: 语音模块已关闭或循环被标记停止，退出循环")
                    break

                # ---------- 调用 listen() 前二次检查（退出条件 2）----------
                if getattr(GlobalState, 'voice_loop_stop', False):
                    print("🛑 _voice_loop: 检测到全局停止标志 voice_loop_stop，退出循环")
                    break

                try:
                    text = self.voice_module.listen()
                except AttributeError as ae:
                    # 极端情况：listen 刚进入时 voice_module 被其他线程置 None → None.listen
                    print(f"❌ _voice_loop: voice_module 在 listen 期间被释放({ae})，退出循环")
                    break

                # ---------- listen 返回空 AND 全局停止标志 → 干净退出（退出条件 3）----------
                if not text and getattr(GlobalState, 'voice_loop_stop', False):
                    print("🛑 _voice_loop: listen 返回空且 voice_loop_stop=True，正常退出")
                    break

                # ---------- 回调后再检查，避免 voice_module 在 listen 期间被置空 ----------
                if self.voice_module is None or not getattr(self, '_voice_loop_running', False):
                    break

                try:
                    if self.voice_module._check_wake_timeout():
                        continue
                except AttributeError:
                    break

                if text:
                    try:
                        cmd_type, cmd_value = self.voice_module.parse_command(text)
                    except AttributeError:
                        break
                    print(f"🔍 解析命令: {cmd_type} -> {cmd_value}")

                    motion_triggered = False

                    # 语音动作控制（按关键词长度降序匹配，长词优先，避免短词误吃长句）
                    for keyword, (action, reply) in _VOICE_MOTION_CMD_SORTED:
                        if keyword in text:
                            if self.voice_module is None:
                                break
                            try:
                                self.voice_module.speak(reply, interruptible=False)
                            except AttributeError:
                                break
                            if action == "forward":
                                self.action_controller.move_step(1, 0, 0)
                            elif action == "backward":
                                self.action_controller.move_step(-1, 0, 0)
                            elif action == "left":
                                self.action_controller.move_step(0, 1, 0)
                            elif action == "right":
                                self.action_controller.move_step(0, -1, 0)
                            elif action == "stop":
                                self.robot.stop()
                            elif action == "turn_left":
                                self.action_controller.move_step(0, 0, 1)
                            elif action == "turn_right":
                                self.action_controller.move_step(0, 0, -1)
                            elif action == "turn_round":
                                def full_rotate():
                                    STEP_SPEED = 0.3
                                    vyaw = -STEP_SPEED * 2
                                    total_duration = 9.0
                                    start_time = time.time()
                                    try:
                                        while time.time() - start_time < total_duration:
                                            self.sport_client.Move(0, 0, vyaw)
                                            time.sleep(0.05)
                                    finally:
                                        self.sport_client.StopMove()
                                threading.Thread(target=full_rotate, daemon=True).start()
                            elif action == "lidar_off":
                                if self.lidar_ctrl:
                                    self.lidar_ctrl.turn_off()
                            elif action == "lidar_on":
                                if self.lidar_ctrl:
                                    self.lidar_ctrl.turn_on()
                            elif action == "alarm_on":
                                if self.alarm:
                                    self.alarm.flash_on()
                            elif action == "alarm_off":
                                if self.alarm:
                                    self.alarm.flash_off()
                            else:
                                self.action_controller.execute_action(action)
                            motion_triggered = True
                            GlobalState.mute_until = time.time() + 2.0
                            break

                    if motion_triggered:
                        time.sleep(0.5)
                        continue

                    # 模式切换 / 任务控制
                    if self.voice_module is None:
                        break
                    if cmd_type == "switch_mode":
                        self.robot.set_motion_mode(cmd_value)
                        try:
                            self.voice_module.speak(f"已切换到{cmd_value}模式", interruptible=False)
                        except AttributeError:
                            break
                    elif cmd_type == "task_control":
                        if cmd_value == "pause":
                            try:
                                self.voice_module.speak("已暂停任务", interruptible=False)
                            except AttributeError:
                                break
                        elif cmd_value == "resume":
                            try:
                                self.voice_module.speak("继续执行任务", interruptible=False)
                            except AttributeError:
                                break
                    elif cmd_type == "vision":
                        def vision_worker():
                            if self.vision_manager and self.voice_module:
                                try:
                                    self.voice_module.speak("让我看看...", interruptible=False)
                                except AttributeError:
                                    return
                                frame = self.vision_manager.capture_frame()
                                if frame is not None and self.voice_module:
                                    result_text, annotated, anomaly_list = self.vision_manager.infer(frame)
                                    try:
                                        if result_text == "无画面":
                                            self.voice_module.speak("画面处理失败，请稍后再试", interruptible=False)
                                        else:
                                            self.voice_module.speak(result_text, interruptible=False)
                                    except AttributeError:
                                        pass
                                elif self.voice_module:
                                    try:
                                        self.voice_module.speak("摄像头画面获取失败", interruptible=False)
                                    except AttributeError:
                                        pass
                            elif self.voice_module:
                                try:
                                    self.voice_module.speak("视觉模块暂不可用", interruptible=False)
                                except AttributeError:
                                    pass
                        vision_worker()
                    elif cmd_type == "chat":
                        val = cmd_value.strip()
                        if self.voice_module:
                            self._llm_chat_worker(val)

                time.sleep(0.1)
        except Exception as e:
            print(f"❌ 语音交互循环异常: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._voice_loop_running = False
            print("🧹 _voice_loop 线程已清理 _voice_loop_running=False")

    def stop(self):
        print("\n🔄 正在逐一停止所有服务...")
        # 停止巡检任务执行器
        if self.task_executor:
            try:
                self.task_executor.stop_task()
                print("✅ 巡检任务执行器已停止")
            except Exception as e:
                print(f"⚠️ 任务执行器停止异常: {e}")
        # 停止电量监听线程（自动回充）
        if getattr(self, 'battery_monitor', None):
            try:
                self.battery_monitor.stop()
            except Exception as e:
                print(f"⚠️ 电量监听线程停止异常: {e}")
        # 停止 RTK 卫星状态周期上报 + 串口监听
        try:
            upload_client.stop_rtk_report_timer()
        except Exception as e:
            print(f"⚠️ RTK 周期上报停止异常: {e}")
        if getattr(self, 'nmea_monitor', None):
            try:
                self.nmea_monitor.stop()
            except Exception as e:
                print(f"⚠️ RTK 串口监听停止异常: {e}")
        # 停止文件自动清理线程
        if getattr(self, 'file_cleaner', None):
            try:
                self.file_cleaner.stop()
            except Exception as e:
                print(f"⚠️ 文件自动清理停止异常: {e}")
        # 停止位置上报
        if self.position_reporter:
            self.position_reporter.stop()
        # 停止全局规划路径监听子进程
        if self.global_plan_sub:
            try:
                self.global_plan_sub.stop()
                print("✅ 全局规划路径监听子进程已停止")
            except Exception as e:
                print(f"⚠️ 全局规划路径监听子进程停止异常: {e}")
        # 停止上传
        self.upload_controller.stop()
        # 停止机器人日志上传
        try:
            robot_log_uploader.stop()
            print("✅ 机器人日志上传已停止")
        except Exception as e:
            print(f"⚠️ 机器人日志上传停止异常: {e}")
        # 停止远程Socket
        if ENABLE_REMOTE_CONTROL:
            robot_socket.stop()
        # 停止推流
        if self.stream_pusher:
            self.stream_pusher.stop()
        if self.front_camera_pusher:
            self.front_camera_pusher.stop()
        # 关闭云台控制
        if cfg.CAMERA_MODE == "c12pro_dual":
            try:
                c12pro_client.close()
                print("✅ 云卓云台控制已关闭")
            except Exception as e:
                print(f"⚠️ 云卓云台控制关闭异常: {e}")
        else:
            try:
                ptz_client.stop_status_poller()
                print("✅ 海康云台状态轮询已停止")
            except Exception as e:
                print(f"⚠️ 海康云台状态轮询停止异常: {e}")
        # 关闭视觉AI插件（含自动抓拍线程）
        if self.vision_manager:
            try:
                self.vision_manager.close()
                print("✅ 视觉AI管理器已关闭")
            except Exception as e:
                print(f"⚠️ 视觉AI关闭异常: {e}")
        # 关闭声光报警器
        if self.alarm:
            try:
                self.alarm.stop_all()
                self.alarm.close()
                print("✅ 声光报警器已关闭")
            except Exception as e:
                print(f"⚠️ 报警器关闭异常: {e}")
        # 关闭机器人底层
        self.robot.close()
        print("✅ 所有服务已正常停止")


if __name__ == "__main__":
    app = Go2App()
    app.run()

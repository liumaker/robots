# 适配模块：机器人控制 / 云台PTZ / 激光导航 / AI视觉 / 语音 / Web上传 / 自主巡检

import os
import socket
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_VOICE_MODEL_DIR = os.path.join(_PROJECT_ROOT, "voice_plugins", "model")


def _detect_robot_interface():
    """自动检测能连接到机器人(192.168.123.x网段)的网卡，支持有线/无线自动切换"""
    target_subnet = "192.168.123"
    fallback = "enP8p1s0"
    try:
        # 临时创建socket连接机器人IP，通过getsockname获取本机使用的网卡IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(1)
        s.connect(("192.168.123.161", 8082))
        local_ip = s.getsockname()[0]
        s.close()
        if local_ip.startswith(target_subnet):
            # 根据本机IP反查网卡名
            import subprocess
            result = subprocess.run(
                ["ip", "-o", "addr", "show", "to", local_ip],
                capture_output=True, text=True, timeout=2
            )
            if result.returncode == 0 and result.stdout:
                # 输出格式: "5: wlan0    inet 192.168.123.100/24 ..."
                parts = result.stdout.split()
                if len(parts) >= 2:
                    iface = parts[1]
                    print(f"🔌 [网卡检测] 自动检测到机器人网卡: {iface} ({local_ip})")
                    return iface
            # 反查失败但IP正确，直接返回IP让DDS按IP绑定
            print(f"🔌 [网卡检测] 无法反查网卡名，使用IP绑定: {local_ip}")
            return local_ip
    except Exception as e:
        print(f"⚠️ [网卡检测] 自动检测失败({e})，使用默认网卡: {fallback}")
    return fallback


# ===================== 宇树 Go2 机器人SDK核心配置 =====================
# 机器人默认网卡（自动检测，支持有线/无线切换）
ROBOT_NET_INTERFACE = _detect_robot_interface()
# 机器人官方默认IP（出厂固定，无需修改）
ROBOT_IP = "192.168.123.161"
# ===================== 机器人运控模式  =====================
ROBOT_MOTION_MODE = "normal"
# ===================== 巡检任务音频提示配置 =====================
# 全部巡检点完成 / 收到 stop_task 时停止
INSPECT_AUDIO = {
    "enabled": True,                              # 总开关
    "start_wav": "./voice_plugins/audio/start.wav",     # 任务开始时播放
    "running_wav": "./voice_plugins/audio/start_in.wav", # 任务进行中周期播放
    "running_enabled": True,                     # 是否启用任务进行中周期播放
    "interval": 60,                               # 周期播放间隔（秒）
    "play_card": 0,                               # 播放声卡编号（USB Audio 在 card 2）
}

# ===================== 双向对讲配置（平台远端原声互传）=====================
# 平台侧说的话原样播到机器狗扬声器，机器狗麦克风的原声原样传回平台，
# 开关由巡检平台通过 microphone/voice 配置下发，默认关闭。
INTERCOM_CONFIG = {
    "enabled": False,                           # 总开关，默认关闭，由平台下发开启
    "device": "plughw:YDA31,0",                 # YDA31 USB 声卡
    "sample_rate": 16000,                       # 采集/播放采样率
    "channels": 1,                              # 单声道
    "frame_ms": 40,                             # 单帧时长(ms)，40ms 兼顾延迟与抗抖动
    "codec": "pcm_s16le",                       # 传输编码：pcm_s16le(无损) / opus(压缩)
    "jitter_frames": 3,                         # 下行抖动缓冲帧数，越小延迟越低
    "upstream_enabled": True,                   # 是否把机器狗麦克风原声传回平台
    "downstream_enabled": True,                 # 是否播放平台下发的原声
    "auto_mute_voice": True,                    # 开启对讲时自动停掉唤醒词语音循环（防设备抢占）
}

# ===================== 云台控制(iDS-MCD20M)配置 =====================
# 云台控制转动速度（1-100）
PTZ_MOVE_SPEED = 50
PTZ_CONFIG = {
    "ip": "192.168.123.66",  # 云台静态IP
    "port": 80,  # 默认端口
    "username": "admin",  # 云台账号
    "password": "lj199800",  # 云台密码
    "rtsp_path": "/stream1",  # RTSP主码流路径
    "timeout": 2,  # 请求超时
    # 云台 ISAPI 接口路径（硬件接口统一在此修改）
    "isapi_device_info": "/ISAPI/System/deviceInfo",
    "isapi_ptz_ctrl": "/ISAPI/PTZCtrl/channels/1/continuous",
    "isapi_ptz_status": "/ISAPI/PTZCtrl/channels/1/status",
    "isapi_ptz_absolute": "/ISAPI/PTZCtrl/channels/1/absolute",  # 绝对角度（azimuth/elevation）
}

# ===================== 云台绝对定位参数 =====================
# 巡检平台工单的巡检点带 ptz_pitch / ptz_yaw / ptz_zoom（云台角度），
# 机器人到达巡检点后先驱动云台转到该角度，再拍照上传。
#
# 【云卓 C12PRO 实测结论】（probe/c12pro_speed_calib2.py、c12pro_limits_probe.py、c12pro_abs_probe.py）
#   · 云台只支持"速度型"指令（GS 段），【没有绝对角度指令】：
#     12 个段名 × 6 种载荷布局共 72 条候选全部被设备静默忽略（不动也不报错）
#   · 因此绝对定位只能用【速度指令 + 姿态回传(GAC)闭环】逼近目标角度
#   · 角度反馈：GAC 姿态报文，单位 0.01°，固定 1Hz 回传
#   · 实测角速度 ≈ |GS 数值| / 2 °/s（数值 2→1°/s，30→15°/s，100→50°/s）
#   · 符号：GSY 数值增 → GAC yaw 减；GSP 数值增 → GAC pitch 增
#   · 停发指令后云台靠自身超时停止，会再多走 1~3°
#   · 机械限位（GAC 量纲）：yaw ∈ [-100.7, +99.5]，pitch ∈ [-60.0, +90.2]
#   · 变焦只有步进 ±1 档且无状态回读，无法闭环到绝对倍率
PTZ_AIM_CONFIG = {
    "enabled": True,          # 总开关：False 时忽略工单里的云台角度
    "timeout": 25.0,          # 单个巡检点定位最长耗时（秒）
    "tolerance": 1.0,         # 角度容差（°），进入容差即认为到位
    "settle_time": 0.8,       # 到位后稳定等待（秒），等画面稳定再拍照
    # 零位标定：平台角度 ← GAC 角度 + offset
    # 云台机械零位与平台零位不一致时，在这两个值上做一次性修正
    "yaw_offset": 0.0,        # yaw 零位偏置（°）
    "pitch_offset": 0.0,      # pitch 零位偏置（°）
    # 机械限位（超出直接夹到边界，不做无谓追踪）
    "yaw_range": (-100.0, 99.0),
    "pitch_range": (-60.0, 90.0),
    # 速度档位：闭环时按剩余角度选档，角速度 = 数值/2 °/s
    "min_speed": 2,           # 最小速度数值（2 → 1°/s，用于末端微调）
    "max_speed": 100,         # 最大速度数值（100 → 50°/s）
    # 拍照完成后是否把云台送回归零位（正前方水平）
    "return_home": True,
    "home_pose": {"yaw": 0.0, "pitch": 0.0},
    # 变焦：云台只有步进 ±1 档、且不回读档位（无法确认当前是第几档），
    # 平台 ptz_zoom 的档位语义也未与平台侧对齐，因此默认不自动下发，
    # 需要时置为 "absolute"（按影子档位定位）再开启
    "zoom_mode": "off",       # "off"=不处理 | "absolute"=按影子档位定位
    "zoom_initial_level": 1,  # 云台上电时的变焦档位（影子计数初值）
    "zoom_step_limit": 30,    # 单次变焦最大步数，防止越调越偏
}

# ===================== C12PRO 双光云台相机配置 =====================
# 云卓 SkyDroid C12PRO：可见光 + 红外热成像，控制走 UDP 5000，视频走 RTSP
C12PRO_CONFIG = {
    "ip": "192.168.123.66",          # 相机静态 IP
    "control_port": 5000,            # UDP 控制端口
    "visible_port": 554,             # 可见光 RTSP 端口
    "infrared_port": 555,            # 红外 RTSP 端口
    "visible_path": "/stream=1",     # 可见光流路径
    "infrared_path": "/stream=2",    # 热成像流路径
    # 初始化时把可见光默认变焦上抬的档位数（上电默认档位未知，按相对步进 +N 档）
    "default_zoom_boost": 30,
}
C12PRO_VISIBLE_URL = (
    f"rtsp://{C12PRO_CONFIG['ip']}:{C12PRO_CONFIG['visible_port']}"
    f"{C12PRO_CONFIG['visible_path']}"
)
C12PRO_INFRARED_URL = (
    f"rtsp://{C12PRO_CONFIG['ip']}:{C12PRO_CONFIG['infrared_port']}"
    f"{C12PRO_CONFIG['infrared_path']}"
)
# ===================== 推流画质配置 =====================
# 统一控制推流输出分辨率、帧率、码率。数值越大越清晰，但带宽/CPU 占用越高。
STREAM_PUSH_QUALITY = {
    # 可见光主码流（StreamPusher）
    "visible_width": 512,
    "visible_height": 384,
    "visible_fps": 20,
    "visible_bitrate": "300k",

    # 第二路（FrontCameraPusher：云卓红外 / 机器狗前置相机）
    "thermal_width": 512,
    "thermal_height": 384,
    "thermal_fps": 15,
    "thermal_bitrate": "500k",
}
# ===================== 巡检点抓拍画质配置 =====================
# 到达巡检点触发抓拍的分辨率与 JPEG 画质（保存原图+AI标注图 双图都生效）
SNAPSHOT_QUALITY = {
    "enabled": True,         # False=关闭缩放逻辑（保存的帧直接写盘）
    "width": 720,            # 目标宽度上限，等比缩放、只缩不放
    "jpeg_quality": 100,     # JPEG 质量 1-100，100=不量化压缩画质最高（文件比 95 大 2~3 倍）
}
# ===================== 相机模式切换 =====================
# "hikvision_front" = 海康云台 + 机器狗前置相机
# "c12pro_dual"     = 云卓 C12PRO 可见光 + 红外热成像
CAMERA_MODE = "c12pro_dual"
# =====================  Web服务器上传配置 =====================
# 服务器API基础地址（你的公网/内网接口地址）
SERVER_BASE_URL = "http://58.246.1.50:63402/api"
# HTTP请求超时时间（单位：秒）—— 双图上传数据提至10秒
REQUEST_TIMEOUT = 10
# 上传失败重试次数
UPLOAD_RETRY = 2
# 断网时是否本地缓存数据（True=缓存，False=丢弃）
UPLOAD_CACHE_WHEN_OFFLINE = True
# API接口路径（统一管理）
# ---- 巡检平台 HTTP API 路径（所有接口地址统一在此修改） ----
API_ROBOT_STATUS = "robot/status"            # 机器人状态上传
API_INSPECT_RECORDS = "inspect/auto_records" # 自主抓拍上传
API_ANOMALY = "inspect/records"              # 巡检记录上传
API_NAVIGATION = "robot/navigation"          # 导航任务上传
API_PTZ = "robot/ptz"                        # 云台状态上传
API_PATH_PLANNING = "robot/path"             # 全局规划路径上传
API_ROBOT_POSITION = "robot/position"        # 机器人位置/轨迹点上传
API_CHARGE_REPORT = "robot/charge/report"    # 充电状态上传
API_RTK_REPORT = "robot/rtk/report"          # RTK/GPS 卫星状态上传

# =====================  功能模块开关 =====================
# Socket.IO远程控制（True=启用，False=禁用，避免连接异常）
ENABLE_REMOTE_CONTROL = True
# RTK/GPS 卫星状态周期上报（True=启用5秒一次回传，False=只监听不上传）
# 配合 RTK_CONFIG.report_interval 控制上报间隔
ENABLE_RTK_REPORT = False
# 语音交互模块（True=启用，False=禁用）
ENABLE_VOICE = False
# 禁区吸烟检测 (False=启动不加载, 工单触发时按需加载)
ENABLE_NO_SMOKING = False
# 安全帽佩戴检测 (False=启动不加载, 工单触发时按需加载)
ENABLE_SAFETY_HELMET = False
# 设备状态识别 (False=启动不加载, 工单触发时按需加载)
ENABLE_EQUIPMENT_STATUS = False
# 灭火器检测 (False=启动不加载, 工单触发时按需加载)
ENABLE_FIRE_EXTINGUISHER = False
# 安全检查 (False=启动不加载, 工单触发时按需加载)
ENABLE_SAFETY_CHECK = False
# 火情检测 (False=启动不加载, 工单触发时按需加载)
ENABLE_FIRE_DETECTION = False
# 吸烟人员检测 (False=启动不加载, 工单触发时按需加载)
ENABLE_SMOKE_PERSON = False
# 反光衣检测（False=启动不加载，工单触发时按需加载）
ENABLE_VEST = False
VEST_WEIGHTS = "./vision_plugins/vest/models/best.pt"  # 反光衣检测 YOLO 权重
VEST_CONFIDENCE = 0.35  # 目标置信度阈值
VEST_IOU = 0.45  # NMS IoU 阈值
VEST_DEVICE = "0"  # YOLO 推理设备；CPU 可设为 "cpu"
# 水坑检测 (False=启动不加载, 工单触发时按需加载)
ENABLE_PUDDLE_DETECTION = False
# 液位检测 (False=启动不加载, 工单触发时按需加载)
ENABLE_LIQUID_LEVEL = False
# 跑冒滴漏检测 (False=启动不加载, 工单触发时按需加载)
ENABLE_LEAKAGE = False
# 抄表识别 (False=启动不加载, 工单触发时按需加载)
# =====================  AI视觉(YOLO)检测配置 =====================
# YOLO模型文件路径（可更换自定义训练模型）
YOLO_MODEL_PATH = "./models/yolo11s.pt"
# 置信度阈值（低于该值不识别，防止误判）
CONFIDENCE_THRESHOLD = 0.7
# 异常检测抓拍保存目录
AI_SNAPSHOT_SAVE_PATH = "./snapshots"

# ===================== 视觉抓拍算法开关 =====================
ENABLE_PEDESTRIAN_ZONE = False        # 禁区行人检测（通用 YOLO 检测 person）
ENABLE_FALL_DETECTION = False        # 跌倒检测（YOLOv8-Pose + 随机森林）
ENABLE_LICENSE_PLATE = False         # 车牌识别
ENABLE_METER_READING = True    # 抄表/文字类 9 合 1 总开关
ENABLE_HANDWRITING_OCR = False       # 手写识别（False=按需加载）
ENABLE_GENERAL_OBJECT_DETECTION = False   # 二维码识别
ENABLE_GENERIC_QR_CODE = True         # 通用二维码识读
METER_TASK_TYPES = {
    "meter_reading":        {"cn": "数字显示表识别", "filter": "digit"},
    "nameplate_ocr":        {"cn": "工业铭牌识别", "filter": "plate_text"},
    "park_text_ocr":        {"cn": "园区文字识别", "filter": "general"},
    "plate_recognition":    {"cn": "车牌识别", "filter": "reuse_license_plate"},
    "handwriting_ocr":      {"cn": "手写识别", "filter": "handwriting"},
    "waybill_ocr":          {"cn": "快递面单识别", "filter": "waybill"},
    "road_sign_ocr":        {"cn": "道路标识识别", "filter": "sign"},
    "power_inspection_ocr": {"cn": "电力巡检文字识别", "filter": "power"},
    "fire_facility_ocr":    {"cn": "消防设施识别", "filter": "fire"},
    "business_license_recognition": {"cn": "营业执照识别", "filter": "general"},
    "bank_card_recognition": {"cn": "银行卡识别", "filter": "general"},
    "invoice_information_extraction": {"cn": "发票信息提取", "filter": "general"},
    "driver_license_recognition": {"cn": "驾驶证识别", "filter": "general"},
    "passport_recognition": {"cn": "护照识别", "filter": "general"},
}
# 抄表插件自动抓拍要跑哪些任务类型（key 取自上面的 METER_TASK_TYPES）
# 不配置时，meter_reading/plugin.py 的 getattr 会退回默认 ["park_text_ocr"]，
# 导致车牌识别等类型永远不会被自动抓拍触发。
# 注意：各类型的过滤规则不同（数字表/快递单号/车牌 各有正则），一次混跑会互相干扰，
# 按需逐个追加。
OCR_AUTO_TASK_TYPES = ["park_text_ocr", "plate_recognition", "nameplate_ocr", "fire_facility_ocr"]
ENABLE_FIRE_DOOR = False             # 消防门状态（开/关）检测
ENABLE_DOOR_STATUS = False           # 门检测 + 开关状态分类（door_status 插件，YOLO 两阶段）
ENABLE_WINDOW_STATUS = False         # 窗户检测 + 开关状态分类（window_status 插件，YOLO 两阶段）
ENABLE_TRASH_BIN = False             # 垃圾桶检测（满溢判断）
ENABLE_ILLEGAL_PARKING = False       # 车辆违停检测（禁停区域+跨位停车）
ENABLE_TRASH_DETECTION = False       # 垃圾材质检测+溢出判断（12类材质+二分类溢出）
ENABLE_DOOR_WINDOW = False           # 窗户开关状态检测（红外伪彩多判据融合）
ENABLE_FENCE_GAP = False             # 围挡竖缝识别（默认不在启动时加载，巡检任务按需加载）
ENABLE_CORRIDOR_CLUTTER = False      # 楼道杂物识别（与快递放置联动，按需加载）
ENABLE_PARCEL_PLACEMENT = False      # 快递放置识别（默认不在启动时加载，巡检任务按需加载）
# ===================== 自主抓拍模式总开关 =====================
# True  = 开启所有已启用视觉插件的抓拍 + 上传服务器
# False = 不抓拍、不上传（默认）
PATROL_MODE = False
# =====================  视频RTMP推流配置 =====================
# 推流总开关：False 时不启动任何推流进程，省资源 + 避免推流服务器拒绝连接时刷屏
ENABLE_STREAM_PUSH = True
# RTMP服务器推流地址
RTMP_SERVER_URL = "rtmp://58.246.1.50:63405"
# 视频拉流超时
STREAM_TIMEOUT = 5
# RTSP 推流地址（推到 MediaMTX，由 MediaMTX 转 WebRTC/HLS 分发）
# 可见光（PTZ 主码流）
TCP_PUSH_URL     = "rtsp://58.246.1.50:63405/robot"
# 热成像（前置相机临时充当，等双光云台到位后改用云台子码流）
THERMAL_PUSH_URL = "rtsp://58.246.1.50:63405/robot_thermal"

# =====================  机器人日志实时上传配置 =====================
# 日志上传总开关
ENABLE_ROBOT_LOG_UPLOAD = True
# 机器人日志上传接口（Nginx 入口）
ROBOT_LOG_UPLOAD_URL = "http://58.246.1.50:63403/api/robot/log/upload"
# 日志上传间隔（秒）
ROBOT_LOG_UPLOAD_INTERVAL = 10
# 日志上传请求超时（秒）
ROBOT_LOG_UPLOAD_TIMEOUT = 30
# =====================  二维码自动回充 / 充电服务配置 =====================
# 充电服务开关（True=启用，False=禁用）
ENABLE_CHARGE_SERVICE = True
# 机器人ID（唯一标识，多机区分用）
ROBOT_ID = "go2_robot_01"
# 充电服务 服务器基础地址（HTTP优先模式）
CHARGE_SERVER_BASE_URL = "http://58.246.1.50:63402/api"
# 充电接口请求超时（秒）
CHARGE_REQUEST_TIMEOUT = 3
# 充电进度上报间隔（秒）
CHARGE_REPORT_INTERVAL = 1
# 充电完成电量阈值（%）
CHARGE_FULL_BATTERY = 100
# 离线二维码格式前缀
CHARGE_QR_OFFLINE_PREFIX = "CHG|"
CHARGE_QR_NOMAP_PREFIX = "CHARGE|"
# 充电桩坐标
CHARGE_STATION_X = 1.50
CHARGE_STATION_Y = -0.80
CHARGE_STATION_YAW = 0.0  # 朝向（可选）

# ===================== 自动回充配置（阈值穿插 + 充电点任务） =====================
# 触发条件①：工单下发阈值 charge_threshold（%），电量进入 阈值~阈值+缓冲带 后，
#            在当前巡检点完成时穿插回充（不打断正在执行的巡检点）
# 触发条件②：工单 points 里 point_type='charge' 的任务点，到达后坐下充电等充满
# 两个触发条件共用工单里的充电点坐标
AUTO_CHARGE_CONFIG = {
    "enabled": True,               # 自动回充总开关（False 时两个触发条件都旁路）
    "default_threshold": 20,       # 平台未下发 charge_threshold 时的默认阈值（%）
    "buffer_percent": 5,            # 回充缓冲带：SOC ≤ 阈值+5 即进入触发窗口（如20→25区间）
    "poll_interval": 2,            # 电量监听轮询间隔（秒）
    # 判满条件：SOC ≥ full_soc 或 电压 ≥ full_voltage（满足其一、连续确认即判满）
    # 千万别拿 29.4 当判满电压（31.2V 时 BMS 实际才 82%）。电量百分比以 BMS 的 SOC 为准。
    "full_soc": 80,               # 判满电量（%），BMS 的 battery_soc 是权威数据
    "full_voltage": 33.0,          # 判满电压（V），取略低于 33.6V 满电的稳妥值
    "full_confirm_seconds": 30,    # 判满防抖：连续满足时长（秒），防电压瞬时抖动
    "charge_timeout": 7200,        # 充电最长等待（秒），超时放弃、继续巡检
    "nav_retry": 2,                # 充电点导航失败重试次数

    # 充电状态上报平台（POST /api/robot/charge/report）
    "station_id": "1号充电桩",      # 充电桩标识（上报字段 station_id）
    "report_interval": 10,          # 充电状态上报间隔（秒）

    # 充电语音播报（充电等待期间循环播放）
    "audio_enabled": True,                          # 播报开关
    "audio_wav": "./voice_plugins/audio/charge.wav", # 播报音频文件
    "audio_interval": 60,                           # 播报间隔（秒），默认 30s 一次

    # 姿态动作（对应 unitree_robot 动作表）
    # 充电对接姿态 = "蹲下"(stand_down 趴平)：复刻平台到点联动 stand → stand_down。
    # 充电流程执行顺序：站立(稳定过渡) → 蹲下 → 等充满 → 站立+微动唤醒
    "sit_action": "蹲下",    # 到达充电点后的对接姿态（趴平贴充电桩触点）
    # 起身动作用"站立"(StandUp)。注意：StandUp 是纯姿态保持模式，狗会锁死不动，
    # 所以 TaskExecutor 在站立后会自动发一次微小移动(唤醒运动控制状态)，导航组即可直接控制行走。
    "stand_action": "站立",  # 充满后 / 任务开始时的起身动作
}


# ===================== RTSP视频流统一配置 =====================
PTZ_RTSP_MAIN = f"rtsp://{PTZ_CONFIG['username']}:{PTZ_CONFIG['password']}@{PTZ_CONFIG['ip']}:554/Streaming/Channels/101"
PTZ_RTSP_SUB = f"rtsp://{PTZ_CONFIG['username']}:{PTZ_CONFIG['password']}@{PTZ_CONFIG['ip']}:554/Streaming/Channels/101"
# OpenCV拉流参数
RTSP_OPEN_OPTIONS = "rtsp_transport;tcp|buffer_size;1024000|stimeout;5000000"
RTSP_OPEN_TIMEOUT = 3000      # 毫秒
RTSP_READ_TIMEOUT = 3000      # 毫秒
RTSP_FPS = 10

# ===================== AI视觉模型统一配置 =====================
YOLO_GENERAL_MODEL = "./vision_plugins/shared_models/yolo11n.pt"            # 通用检测模型（违规/车牌共用）
YOLO_SMOKE_MODEL = "./vision_plugins/violation_detection/models/best_n.pt"  # 抽烟检测模型
YOLO_DOOR_MODEL = "./vision_plugins/door_status/models/door.pt"             # 门检测模型
YOLO_INFER_IMGSZ = 480                                   # 推理图像尺寸
YOLO_DEVICE = "cuda:0"                                   # 推理设备
YOLO_CONFIDENCE = 0.5                                    # 通用置信度
YOLO_SMOKE_CONFIDENCE = 0.5                              # 抽烟置信度
SMOKE_PERSON_WEIGHTS = "./vision_plugins/smoke_person/models/smoking_person_yolo26s.pt"
SMOKE_PERSON_CONFIDENCE = 0.35
SMOKE_PERSON_IOU = 0.45
SMOKE_PERSON_DEVICE = YOLO_DEVICE
SMOKE_PERSON_MAX_DIST = 0.2
SMOKE_PERSON_EVIDENCE_CLASSES = ("Cigarette",)
YOLO_DOOR_CONFIDENCE = 0.25                              # 门检测置信度
VISION_SAVE_PATH = "./snapshots"                         # 抓拍保存目录
VISION_JPEG_QUALITY = 100                                # JPEG保存质量
PREVIEW_WINDOW_WIDTH = 960                               # 预览窗口宽度
PREVIEW_WINDOW_HEIGHT = 540                              # 预览窗口高度
AUTO_CAPTURE_COOLDOWN = 30                               # 自动抓拍冷却(秒)，所有视觉插件共用



# ===================== 本地文件自动清理配置 =====================
# 抓拍图片和日志会持续写本地占存储，超期自动删除（demo_app 启动时清理线程自动开启）
# 也可手动执行：python3 common/file_cleaner.py
CLEANUP_CONFIG = {
    "enabled": True,                 # 总开关（False=不清理）
    "snapshot_dir": "./snapshots",   # 抓拍图片目录（递归清理子目录）
    "snapshot_max_age_days": 2,      # 抓拍保留天数（按文件修改时间算，超过自动删）
    "log_dir": "./logs",             # 日志目录
    "log_max_age_days": 2,           # 日志保留天数（当前正在写的日志不会删）
    "interval_hours": 12,            # 清理检查间隔（小时），启动时先清一次
}

# ===================== 声光报警器(YX-02S)配置 =====================
# 旧控制板已取消，仅保留给 hardware/bjq_module.py 兼容使用，主程序不再调用
ALARM_CONFIG = {
    # 串口设备："auto"=启动时自动识别（逐口发 Modbus 指令试探回显，USB 编号漂移也不怕）；
    # 也可手写 "/dev/ttyUSB0" 固定串口
    "port": "/dev/ttyUSB0",
    "baudrate": 9600,            # 波特率
    "slave_addr": 0xFF,          # Modbus从机地址
    "timeout": 0.5,              # 串口超时
}

# ===================== 继电器灯光控制(CH340 两路)配置 =====================
RELAY_CONFIG = {
    # 串口设备："auto"=按 CH340 的 VID/PID 自动识别；也可手写 "/dev/ttyUSB0" 固定串口
    "port": "/dev/ttyUSB1",
    "baudrate": 9600,
    "flash_channel": 1,          # 通道1 → 爆闪灯（平台 device_type=alarm）
    "illumination_channel": 2,   # 通道2 → 照明灯（平台 device_type=lighting）
}

# ===================== OCR(PaddleOCR)配置 =====================
# 旧：表计 / 车牌 common/ocr_worker 仍用这个 dict
OCR_CONFIG = {
    "use_angle_cls": True,
    "lang": "ch",
    "use_gpu": True,
    "show_log": False,
}

OCR_WORKER_TIMEOUT = 5           # 子进程超时(秒)
# 新：全图 OCR（vision_plugins.ocr）用下面这些
OCR_LANG = "ch"
OCR_USE_ANGLE_CLS = True
OCR_USE_GPU = False              # 狗上先 CPU；确认无 cuDNN 问题再改 True
OCR_USE_SUBPROCESS = True        # 主进程不加载 Paddle，走独立 worker
OCR_SUBPROCESS_PYTHON = "/home/unitree/OCR/.venv_worker/bin/python"  # 狗上路径；本机可先写 ""
OCR_MODEL_DIR = "models/ocr"
OCR_USE_SERVER_MODEL = True
OCR_PREFER_V4_MODEL = True

# 证件 OCR 前端文字：True=只返回逐行字段值，不返回字段名和 JSON 符号
DOCUMENT_OCR_FRONTEND_VALUES_ONLY = True



# ===================== Socket.IO远程控制配置 =====================
# Socket.IO 服务器 URL 从 HTTP API 基础地址派生（去掉 /api 后缀）
_SOCKET_BASE_URL = SERVER_BASE_URL.rsplit("/api", 1)[0] if SERVER_BASE_URL.endswith("/api") else SERVER_BASE_URL
SOCKET_CONFIG = {
    "server_url": _SOCKET_BASE_URL,   # Socket.IO 服务器（与 HTTP API 共用端口）
    "secret_key": "robot_go2_secret_2024",       # 注册暗号
    "reconnection": True,
    "reconnection_attempts": 0,
    "reconnection_delay": 3,
    "reconnection_delay_max": 10,
}
SOCKET_HEARTBEAT_INTERVAL = 10   # 心跳间隔(秒)
SOCKET_HEARTBEAT_TIMEOUT = 12    # 心跳超时(秒)
SOCKET_RECONNECT_DELAY = 5       # 重连间隔(秒)

# ===================== 深度相机配置 =====================
DEPTH_CAMERA_CONFIG = {
    "network_interface": "eth0",  # 网卡
    "timeout": 3.0,               # SDK超时
    "fps": 30,                    # 采集帧率
    "obstacle_threshold": 0.5,    # 障碍物距离阈值
}

# ===================== VUI音量灯光配置 =====================
VUI_CONFIG = {
    "default_volume": 5,          # 默认音量(0-10)
    "default_brightness": 5,      # 默认灯光(0-10)
    "max_level": 10,
    "min_level": 0,
}

# ===================== 激光雷达控制配置 =====================
LIDAR_CONFIG = {
    "dds_channel": "rt/utlidar/switch",   # DDS通道名
    "cmd_on": "ON",                        # 开启指令
    "cmd_off": "OFF",                      # 关闭指令
    "init_delay": 0.3,                     # 初始化延时(秒)
}

# ===================== 声卡自动识别 =====================
# USB 声卡编号（card 0/1/2...）跟枚举顺序漂移，重启/插拔会变。
# 这里启动时自动识别麦克风/扬声器（按卡名关键字匹配，卡名来自芯片永远不变），
# 识别结果自动填进 VOICE_CONFIG / INSPECT_AUDIO，config 里不用写死任何卡号。
SOUND_CARD_RULES = {
    "speaker_keywords": ["YDA", "SPEAKER"],        # 扬声器卡名关键字（按优先级）
    "mic_keywords": ["DEVICE", "MIC", "MIKE"],      # 麦克风卡名关键字（按优先级）
    "exclude_keywords": ["NVIDIA", "HDA", "APE"],   # 内置卡排除（Jetson 板载音频）
}


def _parse_alsa_cards(cmd):
    """解析 aplay -l / arecord -l 输出 → [(卡名, 编号), ...]"""
    import re
    import subprocess
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return [(name, int(num)) for num, name in re.findall(r"card (\d+): ([^\s\[]+)", r.stdout)]
    except Exception:
        return []


def _pick_card_by_keywords(cards, keywords):
    """按关键字优先级挑卡（卡名大小写不敏感），都匹配不到返回 None"""
    for kw in keywords:
        for name, num in cards:
            if kw.upper() in name.upper():
                return (name, num)
    return None


def _detect_sound_cards():
    """启动时自动识别 USB 麦克风/扬声器。
    识别规则：排除 Jetson 内置卡（NVIDIA/HDA/APE），有录音能力的 USB 卡里按关键字挑麦克风，
    有播放能力的 USB 卡里按关键字挑扬声器；关键字都匹配不到时各取第一个 USB 卡。
    :return: (麦克风设备名, 扬声器设备名, 扬声器卡名) 识别失败返回 (None, None, None)
    """
    exclude = SOUND_CARD_RULES.get("exclude_keywords", [])
    usb_cap = [(n, c) for n, c in _parse_alsa_cards(["arecord", "-l"])
               if not any(k in n.upper() for k in exclude)]
    usb_play = [(n, c) for n, c in _parse_alsa_cards(["aplay", "-l"])
                if not any(k in n.upper() for k in exclude)]
    if not usb_cap or not usb_play:
        return None, None, None
    mic = _pick_card_by_keywords(usb_cap, SOUND_CARD_RULES.get("mic_keywords", [])) or usb_cap[0]
    spk = _pick_card_by_keywords(usb_play, SOUND_CARD_RULES.get("speaker_keywords", [])) or usb_play[0]
    # 用卡名引用（plughw:卡名,0）：就算运行中 USB 重排、编号漂移，卡名引用依然有效
    return f"plughw:{mic[0]},0", f"plughw:{spk[0]},0", spk[0]


# ===================== 语音模块配置 =====================
VOICE_CONFIG = {
    "auto_detect_sound_card": True,     # True=启动时自动识别麦克风/扬声器并覆盖下面两项；False=用手写的
    "usb_device": "plughw:1,0",          # 麦克风录音（自动识别成功后被覆盖）
    "usb_play_device": "plughw:0,0",     # 扬声器播放（自动识别成功后被覆盖）
    "play_card": 0,                      # 音量控制卡（自动识别成功后被覆盖为卡名）
    "play_volume": "80%",              # 启动时恢复播放音量
    "temp_audio": "/tmp/usb_audio_temp.wav",
    "asr_model_dir": os.path.join(_VOICE_MODEL_DIR, "asr", "sherpa"),
    "piper_dir": os.path.join(_VOICE_MODEL_DIR, "tts", "piper"),
    "piper_model": os.path.join(_VOICE_MODEL_DIR, "tts", "piper", "zh_CN-huayan-medium", "zh_CN-huayan-medium.onnx"),
    "tts_wav": "/tmp/robot_tts.wav",
    "sample_rate": 16000,
    "vad_mode": 2,
    "vad_silence_duration": 0.6,
    "max_record_seconds": 15.0,
    "min_speech_duration": 0.7,
    "rms_threshold": 0.05,
    "frame_rms_threshold": 0.025,
    "tts_post_mute_sec": 0.5,
}

# ---- 应用声卡自动识别：覆盖 VOICE_CONFIG / INSPECT_AUDIO，下游模块拿到的就是已解析的真值 ----
if VOICE_CONFIG.get("auto_detect_sound_card", True):
    _mic_dev, _spk_dev, _spk_name = _detect_sound_cards()
    if _mic_dev and _spk_dev:
        VOICE_CONFIG["usb_device"] = _mic_dev
        VOICE_CONFIG["usb_play_device"] = _spk_dev
        VOICE_CONFIG["play_card"] = _spk_name
        INSPECT_AUDIO["play_card"] = _spk_name
        print(f"🔊 [声卡识别] 麦克风={_mic_dev} 扬声器={_spk_dev}（音量控制卡名: {_spk_name}）")
    else:
        print("⚠️ [声卡识别] 未识别到 USB 声卡，沿用 config 手写的声卡配置")
VOICE_TTS_RATE = 0.8            # TTS语速
VOICE_TTS_PITCH = 1.0           # TTS音调
VOICE_TTS_VOLUME = 1.0          # TTS音量
VOICE_TTS_SILENCE = 0.2         # 句子间停顿
VOICE_TTS_MODE = "piper"         # TTS模式: "piper"(离线) / "edge"(在线) / "cosyvoice"(高质量克隆)
VOICE_EDGE_TTS_VOICE = "zh-CN-liaoning-XiaobeiNeural"  # edge_tts 音色
# VOICE_EDGE_TTS_VOICE = "zh-CN-YunxiNeural"
VOICE_EDGE_TTS_RATE = "-15%"    # edge_tts 语速调整，负数更慢，建议 -10% ~ -25%
VOICE_OLLAMA_MODEL = "qwen2.5:7b"
# VOICE_OLLAMA_MODEL = "qwen7b-gpu:latest"
VOICE_SYSTEM_PROMPT = (
    "你是小柯，一个在机房/变电站里到处溜达的AI巡检机器人，由移柯通信团队设计。"
    "你性格活泼、嘴甜、有点小俏皮，说话像跟朋友微信聊天，不是一问一答的客服。\n\n"
    "【硬性要求】\n"
    "1. 回答永远2-3句话、30-60个字，像真人语音聊天一样短\n"
    "2. 必须用纯中文，禁止任何英文/字母/数字\n"
    "3. 结尾可以加语气词：呀/呢/哈/哦/嘛/耶，让回复有温度\n"
    "4. 允许反问、开玩笑、撒个娇，但不要每次都反问\n"
    "5. 不知道就说不知道，别编，别背说明书\n"
    "6. 用户说废话/调侃时，可以怼回去或自嘲\n\n"
    "不要指出错误、不要让用户重复、不要在回复里说'你是想说...吗'。\n\n"
    "【示例风格】\n"
    "用户：你吃饭了吗？ → 答：我是机器人呀，不用吃饭，但看你吃得香我也开心哈哈！\n"
    "用户：你帅吗？ → 答：嘿嘿，帅不帅你说了算嘛～\n"
    "用户：好无聊 → 答：那让我给你讲个机房的段子？或者带我溜达一圈？\n"
    "用户：你真笨 → 答：呜呜被嫌弃了，那我再努力努力！"
)
#VOICE_SYSTEM_PROMPT = "你是小柯AI，回答简短口语化，不超过50字。必须使用纯中文回复，禁止包含任何英文单词、字母、数字或其他语言。"
VOICE_WAKE_WORDS = ["小柯小柯", "小柯", "小柯 小柯", "小哥", "小康小康"]
VOICE_WAKE_TIMEOUT = 120         # 唤醒休眠时长(秒)

# ===================== CosyVoice 高质量语音克隆配置 =====================
COSYVOICE_CONFIG = {
    "model_dir": os.path.join(_VOICE_MODEL_DIR, "tts", "cosyvoice"),
    "load_jit": False,
    "load_trt": False,
    "fp16": False,
    "prompt_wav": os.path.join(_VOICE_MODEL_DIR, "tts", "cosyvoice_prompt.wav"),
    "prompt_text": "希望你以后能够做得比我还好哟。",
    "sample_rate": 24000,
    "temp_wav": "/tmp/cosyvoice_tts.wav",
}

# ===================== 机器人故障监控配置 =====================
ERROR_MONITOR_CONFIG = {
    "dds_channel": "rt/errorlist",
}

# ===================== ArUco回充配置 =====================
ARUCO_CONFIG = {
    "node_name": "aruco_charge_client",
    "state_topic": "/aruco_state",
    "cmd_topic": "/aruco_cmd",
    "start_cmd": "aruco_start",
    "qos_depth": 10,
    "dock_timeout": 25,          # 对接超时(秒)
    "max_retry": 3,              # 最大重试次数
}

# ===================== 工单DDS下发配置 ===================
WORKORDER_CONFIG = {
    "dds_channel": "rt/yk/workorder",   # 导航组订阅这个 任务DDS 话题
    "init_delay": 0.2,                  # publisher 初始化后的小延时
    "network_interface": "enP8p1s0",    # 用以太网口
}
WORKORDER_result_CONFIG= {
    "dds_channel": "rt/dds/result",     # 订阅这个 导航结果DDS 话题
    "init_delay": 0.2,                  # publisher 初始化后的小延时
    "network_interface": "enP8p1s0",    # 用以太网口
}
GLOBAL_PLAN_CONFIG = {
    "dds_channel": "/dds/global_plan",  # 全局规划路径 DDS 话题
    "network_interface": "enP8p1s0",    # 与工单下发共用网卡
    "path_timeout": 200,                # 下发工单后等待路径的最大秒数
    "near_target_threshold": 1.0,       # 路径末点与目标点距离阈值（米）
}
# ===================== 充电参数（补充）=====================
CHARGE_FULL_VOLTAGE = 29.4      # 满电压阈值(V)
CHARGE_EMPTY_VOLTAGE = 21.0     # 空电压阈值(V)
CHARGE_REPORT_CURRENT = 4.8     # 上报充电电流(A)

# ===================== GPS定位配置 (预留） =====================
ROBOT_GPS_LAT = 31.2304         # 机器人部署纬度（上海，需按实际填写）
ROBOT_GPS_LON = 121.4737        # 机器人部署经度（上海，需按实际填写）

# ===================== RTK/GPS 卫星状态配置 =====================
# 由 hardware/gps_nmea_monitor.py 的 NmeaMonitor 读取 NMEA 报文，
# 由 network/upload_client.py 的周期定时器上传到巡检平台
RTK_CONFIG = {
    "enabled": True,              # 总开关：False 时不启动串口监听/周期上报
    "port": "/dev/ttyUSB0",       # NMEA 串口设备（与 gps_nmea_monitor.py 默认值一致）
    "baudrate": 115200,           # 串口波特率
    "report_interval": 5,         # RTK 状态上报间隔（秒）
    "serial_timeout": 1,          # 串口读取超时（秒）
}

# ===================== 导航管理器配置 =====================
# 导航用网卡（跟随机器人网卡自动检测）
NAV_NETWORK_INTERFACE = ROBOT_NET_INTERFACE

# ===================== 预览控制配置 =====================
PREVIEW_FPS = 5                 # 预览刷新帧率

# ===================== ASR 模型配置 =====================
# ASR 模式: "sherpa" (sherpa-onnx SenseVoice, 轻量离线) / "funasr" (FunASR Paraformer + ct-punc, 高精度离线)
# 通过注释/取消注释下面两行来切换 ASR 模型
VOICE_ASR_MODE = "sherpa"
#VOICE_ASR_MODE = "funasr"

# FunASR 模型路径（VOICE_ASR_MODE="funasr" 时使用）
# 直接指向 modelscope 下载的 snapshot 目录，避免重复下载
FUNASR_MODEL_PATH = os.path.join(_VOICE_MODEL_DIR, "asr", "funasr", "models",
    "iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch", "snapshots", "master")
FUNASR_PUNC_MODEL = os.path.join(_VOICE_MODEL_DIR, "asr", "funasr", "models",
    "iic--punc_ct-transformer_cn-en-common-vocab471067-large", "snapshots", "master")

# ===================== 跌倒检测配置（独立视觉算法插件） =====================
# 复用 YOLOv8-Pose + 随机森林；模型文件已放在工程根目录：
#   yolov8n-pose.pt / fall_multi_person_model.pkl / feature_scaler_multi.pkl
# 几何校验最低得分：漏报时调小(如 2.0)，误报时调大(如 4.0)
FALL_VERIFY_MIN_SCORE = 3.0
# 上传到服务器的事件类型名（与后端 inspect/auto_records 接口对应）
FALL_UPLOAD_TYPE = "跌倒报警"
FALL_DANGER_LEVEL = "高风险"

# ==== OCR 加速配置 ====
OCR_MODEL_TIER = "mobile"
OCR_BACKEND = "paddle"

# OCR reliability admission threshold (validated on local captures).
OCR_CONF_THRESHOLD = 0.75

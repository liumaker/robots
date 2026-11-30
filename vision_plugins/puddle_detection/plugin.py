"""水坑检测。"""
from pathlib import Path
from vision_plugins.yolo_anomaly import YoloAnomalyPlugin


class PuddleDetectionPlugin(YoloAnomalyPlugin):
    plugin_name = 'puddle_detection'
    default_weights = Path(__file__).resolve().parent / 'models' / 'water_best.pt'
    aliases = {'puddle': '水坑', 'puddles': '水坑', '水坑': '水坑', '积水': '水坑'}
    display_names = {'水坑': 'puddle'}
    normal_text = '未检测到水坑'

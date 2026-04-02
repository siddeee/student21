# -*- coding: utf-8 -*-
"""
该脚本作为应用的文本配置文件。

它集中管理了界面中所有需要显示的静态文本，如窗口标题、标签、描述等。
通过修改此文件中的字典，可以方便地实现界面语言的切换或内容的自定义，
而无需修改主程序的代码。
"""

# 登录界面左侧文本配置
LOGIN_LEFT_TEXTS = {  # 用于登录界面的标题、副标题和描述
    "title": "学生上课行为检测系统",
    "subtitle": "学生上课行为检测 · 智能识别", 
    "description": "基于深度学习的学生上课行为检测系统\n实时识别学生上课行为"
}

# 主界面文本配置
MAIN_TEXTS = {  # 用于主窗口的标题
    "title": "基于YOLO算法的学生上课行为检测系统",
    "panel_title": "学生上课行为检测"
}

# 全局类别名称映射
CLASS_NAME_MAP = {
    'Using_phone': '使用手机',
    'bend': '弯腰',
    'book': '看书',
    'bow_head': '低头',
    'hand-raising': '举手',
    'phone': '看手机',
    'raise_head': '抬头',
    'reading': '阅读',
    'sleep': '睡觉',
    'turn_head': '转头',
    'upright': '坐直',
    'writing': '书写'
}

# 界面风格配置
THEME_CONFIG = {
    "theme_css": "css/themes/tech-dark-1.css",  # 主题样式文件
    "anim_css": "css/animations/tech-anim-1.css" # 动画样式文件
}

# ===================== 【新增】小目标检测专属配置 =====================
# 1. 聚类得到的9个锚框（像素尺寸）
# 【注意】运行 anchor_clustering.py 后，将输出的9个锚框列表填入下方
SMALL_OBJ_ANCHORS = [5,6, 8,15, 10,12, 20,30, 25,40, 35,50, 60,80, 90,110, 120,150]

# 2. 小目标置信度阈值（低于全局阈值，避免漏检）
SMALL_OBJ_CONF_THRESH = 0.15

# 3. 小目标NMS IoU阈值（低于全局，避免重复框被过滤）
SMALL_OBJ_NMS_IOU_THRESH = 0.3

# 4. 小目标面积阈值（像素：小于该值判定为小目标）
SMALL_OBJ_AREA_THRESH = 10*10  # 10x10像素

# ===================== 【新增】全局默认配置 =====================
# 输入图片尺寸（和训练脚本保持一致）
IMG_SIZE = 640

# 全局置信度阈值
GLOBAL_CONF_THRESH = 0.25

# 全局NMS IoU阈值
GLOBAL_NMS_IOU_THRESH = 0.5
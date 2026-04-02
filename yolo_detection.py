import cv2
import json
import sys
import os
import numpy as np
from pathlib import Path
from typing import Union, Any
import argparse
import threading
import torch
import torch.nn as nn

# 添加本地ultralytics目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ultralytics'))

# ===================== 【修改1】导入新增的小目标配置 =====================
from config_text import (
    CLASS_NAME_MAP,
    SMALL_OBJ_ANCHORS, SMALL_OBJ_CONF_THRESH, SMALL_OBJ_NMS_IOU_THRESH, SMALL_OBJ_AREA_THRESH,
    IMG_SIZE, GLOBAL_CONF_THRESH, GLOBAL_NMS_IOU_THRESH
)

# 全局模型缓存字典（格式: {模型路径: 模型实例}）
_model_cache = {}
_cache_lock = threading.Lock()  # 线程安全锁


def get_device():
    """获取当前可用的计算设备"""
    if torch.cuda.is_available():
        return '0'  # 使用第一块GPU
    return 'cpu'


# ===================== 【修改2】修改模型加载函数，支持小目标模式 =====================
def load_model_with_cache(
        model_path: str,
        conf_threshold: float = 0.5,
        small_obj_mode: bool = False
) -> Any:
    """带缓存的模型加载函数，支持小目标模式（替换锚框+强化8x检测头）"""
    # Lazy import to speed up server start
    from ultralytics import YOLO

    global _model_cache

    with _cache_lock:
        # 检查模型是否已缓存（区分小目标模式和普通模式）
        cache_key = f"{model_path}_small_obj" if small_obj_mode else model_path
        if cache_key in _model_cache:
            model = _model_cache[cache_key]
            model.conf = conf_threshold  # 更新置信度阈值
            return model

        # 加载新模型
        print(f"⏳ 正在加载模型: {model_path} (小目标模式: {small_obj_mode})")
        model = YOLO(model_path)
        model.conf = conf_threshold

        # 小目标模式：替换锚框 + 强化8x检测头
        if small_obj_mode:
            # 替换锚框为小目标专属锚框
            model.model.args["anchors"] = SMALL_OBJ_ANCHORS
            model.model.stride = torch.tensor([8, 16, 32])  # 检测分支步长

            # 强化8x小尺度检测分支
            detect_layer = model.model.model[-1]
            # 8x分支对应的特征通道（默认256，提升到384）
            detect_layer.cv2[0].conv = nn.Conv2d(
                in_channels=detect_layer.cv2[0].conv.in_channels,
                out_channels=384,
                kernel_size=3,
                padding=1,
                bias=True
            )
            # 重新初始化权重
            nn.init.kaiming_normal_(detect_layer.cv2[0].conv.weight, mode='fan_out', nonlinearity='relu')
            print("✅ 小目标模式已开启：替换锚框 + 强化8x检测分支")

        # 缓存模型
        _model_cache[cache_key] = model
        return model


# ===================== 【修改3】新增小目标后处理函数 =====================
def small_obj_postprocess(
        results,
        img_shape,
        small_obj_mode: bool = False
):
    """
    小目标检测后处理：自适应置信度+分类型NMS+噪声框过滤
    """
    # 解析预测结果
    boxes = results.boxes.xyxy.cpu().numpy()  # 左上角+右下角 (x1,y1,x2,y2)
    confs = results.boxes.conf.cpu().numpy()  # 置信度
    classes = results.boxes.cls.cpu().numpy()  # 类别
    class_names = results.names  # 类别名称映射

    if len(boxes) == 0:
        return []

    # 计算每个框的面积（像素）
    box_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    # 1. 分目标类型筛选
    final_boxes = []
    for i in range(len(boxes)):
        box = boxes[i]
        conf = confs[i]
        cls = classes[i]
        area = box_areas[i]

        # 过滤极小噪声框（5x5以下）
        if area < 5 * 5:
            continue

        # 自适应置信度阈值
        if small_obj_mode and area < SMALL_OBJ_AREA_THRESH:  # 小目标
            if conf < SMALL_OBJ_CONF_THRESH:
                continue
            nms_iou = SMALL_OBJ_NMS_IOU_THRESH
        else:  # 普通目标
            if conf < GLOBAL_CONF_THRESH:
                continue
            nms_iou = GLOBAL_NMS_IOU_THRESH

        final_boxes.append([
            box[0], box[1], box[2], box[3],  # bbox
            conf, cls, class_names[int(cls)],  # 置信度、类别ID、类别英文名
            nms_iou, area  # NMS阈值、面积
        ])

    if len(final_boxes) == 0:
        return []

    final_boxes = np.array(final_boxes, dtype=object)

    # 2. 分类型执行NMS（小目标/普通目标分开，避免互相干扰）
    if small_obj_mode:
        # 分离小目标和普通目标
        small_obj_mask = (final_boxes[:, -1].astype(float) < SMALL_OBJ_AREA_THRESH)
        small_objs = final_boxes[small_obj_mask]
        normal_objs = final_boxes[~small_obj_mask]

        # 小目标NMS
        small_objs_nms = []
        if len(small_objs) > 0:
            small_boxes = small_objs[:, :4].astype(float)
            small_confs = small_objs[:, 4].astype(float)
            indices = cv2.dnn.NMSBoxes(
                small_boxes.tolist(),
                small_confs.tolist(),
                score_threshold=SMALL_OBJ_CONF_THRESH,
                nms_threshold=SMALL_OBJ_NMS_IOU_THRESH
            )
            if len(indices) > 0:
                small_objs_nms = small_objs[indices.flatten()]

        # 普通目标NMS
        normal_objs_nms = []
        if len(normal_objs) > 0:
            normal_boxes = normal_objs[:, :4].astype(float)
            normal_confs = normal_objs[:, 4].astype(float)
            indices = cv2.dnn.NMSBoxes(
                normal_boxes.tolist(),
                normal_confs.tolist(),
                score_threshold=GLOBAL_CONF_THRESH,
                nms_threshold=GLOBAL_NMS_IOU_THRESH
            )
            if len(indices) > 0:
                normal_objs_nms = normal_objs[indices.flatten()]

        # 合并结果
        final_boxes = np.vstack([small_objs_nms, normal_objs_nms]) if (
                    len(small_objs_nms) > 0 and len(normal_objs_nms) > 0) else (
            small_objs_nms if len(small_objs_nms) > 0 else normal_objs_nms)
    else:
        # 普通模式：统一NMS
        all_boxes = final_boxes[:, :4].astype(float)
        all_confs = final_boxes[:, 4].astype(float)
        indices = cv2.dnn.NMSBoxes(
            all_boxes.tolist(),
            all_confs.tolist(),
            score_threshold=GLOBAL_CONF_THRESH,
            nms_threshold=GLOBAL_NMS_IOU_THRESH
        )
        if len(indices) > 0:
            final_boxes = final_boxes[indices.flatten()]
        else:
            final_boxes = []

    # 格式化输出
    formatted_results = []
    for box in final_boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        conf = float(box[4])
        cls_id = int(box[5])
        class_en = box[6]
        formatted_results.append({
            "bbox": [x1, y1, x2, y2],
            "confidence": conf,
            "cls_id": cls_id,
            "class_en": class_en
        })

    return formatted_results


def yolo_detection(
        image_path: str,
        model_path: str,
        output_image_path: Union[str, None] = None,
        output_json_path: Union[str, None] = None,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        filtered_categories: Union[list, None] = None,
        small_obj_mode: bool = False  # ===================== 【修改4】新增小目标模式参数 =====================
) -> tuple:
    """
    YOLOv8目标检测函数（支持小目标模式）

    参数:
        image_path (str): 输入图片路径
        model_path (str): 训练好的模型路径(.pt)
        output_image_path (str, optional): 输出图片路径，默认同输入路径加'_detected'
        output_json_path (str, optional): 输出JSON路径，默认同输入路径加'_result.json'
        conf_threshold (float): 置信度阈值，默认0.5
        iou_threshold (float): IOU阈值，默认0.5
        filtered_categories (list, optional): 需要保留的类别列表，默认None表示保留所有类别
        small_obj_mode (bool): 是否开启小目标模式，默认False

    返回:
        tuple: (输出图片路径, 输出JSON路径)
    """

    # 处理默认输出路径
    image_path = str(Path(image_path).resolve())
    input_path = Path(image_path)

    if output_image_path is None:
        output_image_path = str(input_path.with_name(f"{input_path.stem}_detected{input_path.suffix}"))
    if output_json_path is None:
        output_json_path = str(input_path.with_name(f"{input_path.stem}_result.json"))

    # 加载模型（支持小目标模式）
    model = load_model_with_cache(model_path, conf_threshold, small_obj_mode)

    # 读取并预处理图片
    if not Path(image_path).exists():
        raise FileNotFoundError(f"输入图片不存在: {image_path}")

    # Use imdecode to support non-ASCII paths on Windows
    try:
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Error reading image with imdecode: {e}")
        img = None

    if img is None:
        # Fallback to standard imread if imdecode fails
        img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"无法读取图片文件: {image_path}")

    # 推理
    import time
    device = get_device()
    print(f"🚀 Inference using device: {device} (小目标模式: {small_obj_mode})")
    start_time = time.time()
    results = model.predict(source=img, conf=conf_threshold, iou=iou_threshold, device=device)
    end_time = time.time()
    inference_time = (end_time - start_time) * 1000  # 转换为毫秒

    # ===================== 【修改5】使用小目标后处理函数解析结果 =====================
    formatted_results = small_obj_postprocess(results[0], img.shape[:2], small_obj_mode)

    # 构建输出数据
    output_data = {
        "detections": [],
        "inference_time": f"{inference_time:.1f}ms"
    }
    class_counter = {}

    for det in formatted_results:
        x1, y1, x2, y2 = det["bbox"]
        conf = det["confidence"]
        cls_id = det["cls_id"]
        class_en = det["class_en"]
        chinese_name = CLASS_NAME_MAP.get(class_en, class_en)

        print(f"检测到: {chinese_name}，置信度: {conf:.2f}, id={cls_id}")

        # 记录检测结果
        detection = {
            "class": chinese_name,
            "class_en": class_en,
            "cls_id": cls_id,
            "confidence": round(conf, 4),
            "bbox": {
                "xmin": x1,
                "ymin": y1,
                "xmax": x2,
                "ymax": y2
            }
        }
        output_data["detections"].append(detection)

        # 统计类别数量
        if class_en in class_counter:
            class_counter[class_en] += 1
        else:
            class_counter[class_en] = 1

    if class_counter:
        # 添加类别统计
        output_data["category_counts"] = {
            CLASS_NAME_MAP.get(k, k): v
            for k, v in class_counter.items()
        }
    print("output_json", output_data)

    # 保存JSON
    with open(output_json_path, 'w') as f:
        json.dump(output_data, f, indent=4)

    # 绘制检测框
    img_with_boxes = img.copy()

    # 预定义颜色调色板 (BGR格式)
    COLOR_PALETTE = [
        (51, 87, 255),  # 0: 红橙色
        (87, 255, 51),  # 1: 亮绿色
        (255, 87, 51),  # 2: 蓝色
        (255, 51, 243),  # 3: 紫粉色
        (168, 51, 255),  # 4: 粉紫色
        (246, 255, 51),  # 5: 青色
        (51, 214, 255),  # 6: 金黄色
        (255, 51, 168),  # 7: 紫罗兰
        (51, 51, 255),  # 8: 纯红
        (0, 255, 0),  # 9: 纯绿
        (255, 0, 0),  # 10: 纯蓝
        (0, 255, 255),  # 11: 黄色
        (255, 0, 255),  # 12: 品红
        (255, 255, 0),  # 13: 青色
        (0, 0, 255),  # 14: 深红
        (0, 128, 255),  # 15: 橙色
        (128, 0, 128),  # 16: 紫色
        (128, 128, 0),  # 17: 深青色
        (0, 128, 128),  # 18: 橄榄色
        (128, 0, 0)  # 19: 深蓝
    ]

    # 应用类别过滤
    filtered_detections = output_data["detections"]
    if filtered_categories:
        if isinstance(filtered_categories, str):
            filtered_categories = [filtered_categories]
        filtered_detections = [det for det in output_data["detections"] if det['class'] in filtered_categories]

    for det in filtered_detections:
        xmin, ymin = det['bbox']['xmin'], det['bbox']['ymin']
        xmax, ymax = det['bbox']['xmax'], det['bbox']['ymax']

        # 根据类别ID获取颜色
        cls_id = det.get('cls_id', 0)
        color = COLOR_PALETTE[cls_id % len(COLOR_PALETTE)]

        # 绘制边界框
        cv2.rectangle(img_with_boxes, (xmin, ymin), (xmax, ymax), color, 4)

        # 获取中文标签
        display_name = det['class']
        label = f"{display_name} {det['confidence']:.2f}"

        # 使用支持中文的绘制方法
        img_with_boxes = draw_chinese_text(
            img_with_boxes,
            label,
            (xmin, ymin - 30),
            font_size=30,
            bg_color=color
        )

    # 保存结果图
    cv2.imwrite(output_image_path, img_with_boxes)

    return output_image_path, output_json_path


def draw_chinese_text(img, text, pos, font_path='simhei.ttf', font_size=20, bg_color=(0, 255, 0)):
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np

    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        font = ImageFont.load_default()
        print(f"⚠️ 字体文件 {font_path} 加载失败，使用默认字体（可能不支持中文）")

    # 转换BGR颜色到RGB
    rgb_color = (bg_color[2], bg_color[1], bg_color[0])

    # 绘制文字背景（增强可读性）
    text_bbox = draw.textbbox(pos, text, font=font)
    draw.rectangle(text_bbox, fill=rgb_color)

    # 绘制文字 (白色文字)
    draw.text(pos, text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='YOLOv8目标检测工具（支持小目标模式）')
    parser.add_argument('--image', type=str, required=True, help='输入图片路径')
    parser.add_argument('--model', type=str, default='yolo12n', help='模型路径(.pt文件)或模型名称(如yolo12n)')
    parser.add_argument('--output-img', type=str, help='输出图片路径（可选）')
    parser.add_argument('--output-json', type=str, help='输出JSON路径（可选）')
    parser.add_argument('--conf', type=float, default=0.5, help='置信度阈值（默认0.5）')
    parser.add_argument('--iou', type=float, default=0.5, help='IOU阈值（默认0.5）')
    # ===================== 【修改6】新增小目标模式命令行参数 =====================
    parser.add_argument('--small-obj', action='store_true', help='开启小目标检测模式（默认关闭）')
    args = parser.parse_args()

    # 调用检测函数
    try:
        result_img, result_json = yolo_detection(
            image_path=args.image,
            model_path=args.model,
            output_image_path=args.output_img,
            output_json_path=args.output_json,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            small_obj_mode=args.small_obj  # 传递小目标模式参数
        )
        print(f"检测完成！\n图片结果: {result_img}\nJSON结果: {result_json}")
    except Exception as e:
        print(f"❌ 检测失败: {str(e)}")
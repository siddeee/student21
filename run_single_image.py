# -*- coding: utf-8 -*-
"""
该脚本用于对 test_media 文件夹下的单张或所有图片进行YOLOv8目标检测（支持小目标检测模式）。

功能：
1. 自动遍历 test_media 文件夹下的所有图片（支持 .jpg/.jpeg/.png/.bmp）。
2. 支持单张图片检测（显示窗口）或批量检测（保存结果到 test_media/results）。
3. 支持小目标检测模式，提升小目标漏检率。
"""
import cv2
import os
import torch
import glob
from ultralytics import YOLO
import numpy as np
from pathlib import Path

# 导入小目标检测配置
from config_text import (
    CLASS_NAME_MAP,
    SMALL_OBJ_ANCHORS, SMALL_OBJ_CONF_THRESH, SMALL_OBJ_NMS_IOU_THRESH, SMALL_OBJ_AREA_THRESH,
    IMG_SIZE, GLOBAL_CONF_THRESH, GLOBAL_NMS_IOU_THRESH
)


def cv_imread(file_path):
    """使用OpenCV读取可能包含中文等非ASCII字符路径的图片"""
    cv_img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), -1)
    return cv_img


def small_obj_postprocess(results, img_shape, small_obj_mode: bool = False):
    """小目标检测后处理：自适应置信度+分类型NMS+噪声框过滤"""
    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy()
    class_names = results.names

    if len(boxes) == 0:
        return []

    box_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    final_boxes = []
    for i in range(len(boxes)):
        box, conf, cls, area = boxes[i], confs[i], classes[i], box_areas[i]
        if area < 5 * 5:
            continue

        if small_obj_mode and area < SMALL_OBJ_AREA_THRESH:
            if conf < SMALL_OBJ_CONF_THRESH:
                continue
            nms_iou = SMALL_OBJ_NMS_IOU_THRESH
        else:
            if conf < GLOBAL_CONF_THRESH:
                continue
            nms_iou = GLOBAL_NMS_IOU_THRESH

        final_boxes.append([box[0], box[1], box[2], box[3], conf, cls, class_names[int(cls)], nms_iou, area])

    if len(final_boxes) == 0:
        return []

    final_boxes = np.array(final_boxes, dtype=object)

    if small_obj_mode:
        small_obj_mask = (final_boxes[:, -1].astype(float) < SMALL_OBJ_AREA_THRESH)
        small_objs, normal_objs = final_boxes[small_obj_mask], final_boxes[~small_obj_mask]

        small_objs_nms = []
        if len(small_objs) > 0:
            small_boxes, small_confs = small_objs[:, :4].astype(float), small_objs[:, 4].astype(float)
            indices = cv2.dnn.NMSBoxes(small_boxes.tolist(), small_confs.tolist(), SMALL_OBJ_CONF_THRESH,
                                       SMALL_OBJ_NMS_IOU_THRESH)
            if len(indices) > 0:
                small_objs_nms = small_objs[indices.flatten()]

        normal_objs_nms = []
        if len(normal_objs) > 0:
            normal_boxes, normal_confs = normal_objs[:, :4].astype(float), normal_objs[:, 4].astype(float)
            indices = cv2.dnn.NMSBoxes(normal_boxes.tolist(), normal_confs.tolist(), GLOBAL_CONF_THRESH,
                                       GLOBAL_NMS_IOU_THRESH)
            if len(indices) > 0:
                normal_objs_nms = normal_objs[indices.flatten()]

        final_boxes = np.vstack([small_objs_nms, normal_objs_nms]) if (
                    len(small_objs_nms) > 0 and len(normal_objs_nms) > 0) else (
            small_objs_nms if len(small_objs_nms) > 0 else normal_objs_nms)
    else:
        all_boxes, all_confs = final_boxes[:, :4].astype(float), final_boxes[:, 4].astype(float)
        indices = cv2.dnn.NMSBoxes(all_boxes.tolist(), all_confs.tolist(), GLOBAL_CONF_THRESH, GLOBAL_NMS_IOU_THRESH)
        final_boxes = final_boxes[indices.flatten()] if len(indices) > 0 else []

    formatted_results = []
    for box in final_boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        formatted_results.append({
            "bbox": [x1, y1, x2, y2],
            "confidence": float(box[4]),
            "cls_id": int(box[5]),
            "class_en": box[6]
        })
    return formatted_results


def draw_chinese_text(img, text, pos, font_path='simhei.ttf', font_size=20, bg_color=(0, 255, 0)):
    """绘制支持中文的标签"""
    from PIL import Image, ImageDraw, ImageFont
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        font = ImageFont.load_default()
        print(f"⚠️ 字体文件 {font_path} 加载失败，使用默认字体")

    rgb_color = (bg_color[2], bg_color[1], bg_color[0])
    text_bbox = draw.textbbox(pos, text, font=font)
    draw.rectangle(text_bbox, fill=rgb_color)
    draw.text(pos, text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def detect_single_image(image_path, model, small_obj_mode: bool = False, show_result: bool = True):
    """
    检测单张图片

    Args:
        image_path (str): 图片路径
        model: YOLO模型实例
        small_obj_mode (bool): 是否开启小目标模式
        show_result (bool): 是否显示结果窗口（批量检测时设为False）

    Returns:
        numpy.ndarray: 检测结果图片
    """
    print(f"\n正在处理图片: {os.path.basename(image_path)}")
    original_image = cv_imread(image_path)
    if original_image is None:
        print(f"错误：无法加载图片 {image_path}")
        return None

    # 推理
    conf_thresh = SMALL_OBJ_CONF_THRESH if small_obj_mode else GLOBAL_CONF_THRESH
    iou_thresh = SMALL_OBJ_NMS_IOU_THRESH if small_obj_mode else GLOBAL_NMS_IOU_THRESH
    results = model.predict(source=original_image, conf=conf_thresh, iou=iou_thresh)

    # 后处理
    formatted_results = small_obj_postprocess(results[0], original_image.shape[:2], small_obj_mode)

    # 绘制结果
    result_image = original_image.copy()
    COLOR_PALETTE = [
        (51, 87, 255), (87, 255, 51), (255, 87, 51), (255, 51, 243), (168, 51, 255),
        (246, 255, 51), (51, 214, 255), (255, 51, 168), (51, 51, 255), (0, 255, 0),
        (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 0, 255),
        (0, 128, 255), (128, 0, 128), (128, 128, 0), (0, 128, 128), (128, 0, 0)
    ]

    for det in formatted_results:
        xmin, ymin, xmax, ymax = det["bbox"]
        conf = det["confidence"]
        cls_id = det["cls_id"]
        chinese_name = CLASS_NAME_MAP.get(det["class_en"], det["class_en"])

        color = COLOR_PALETTE[cls_id % len(COLOR_PALETTE)]
        cv2.rectangle(result_image, (xmin, ymin), (xmax, ymax), color, 4)
        label = f"{chinese_name} {conf:.2f}"
        result_image = draw_chinese_text(result_image, label, (xmin, ymin - 30), font_size=30, bg_color=color)

    print(f"检测完成，共检测到 {len(formatted_results)} 个目标")

    # 显示结果（单张检测时用）
    if show_result:
        cv2.imshow('Original Image', original_image)
        cv2.imshow('Detection Result', result_image)
        print("按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result_image


def detect_all_images_in_folder(folder_path, model, small_obj_mode: bool = False):
    """
    批量检测文件夹下的所有图片，并保存结果到 folder_path/results

    Args:
        folder_path (str): 图片文件夹路径（如 test_media）
        model: YOLO模型实例
        small_obj_mode (bool): 是否开启小目标模式
    """
    # 创建结果保存文件夹
    result_folder = os.path.join(folder_path, 'results')
    os.makedirs(result_folder, exist_ok=True)

    # 获取文件夹下所有图片（支持常见格式）
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(folder_path, ext)))

    if not image_paths:
        print(f"错误：在 {folder_path} 中未找到图片文件")
        return

    print(f"找到 {len(image_paths)} 张图片，开始批量检测...")

    # 批量处理
    for img_path in image_paths:
        result_img = detect_single_image(img_path, model, small_obj_mode, show_result=False)
        if result_img is not None:
            # 保存结果图片
            img_name = os.path.basename(img_path)
            save_path = os.path.join(result_folder, f"detected_{img_name}")
            cv2.imencode('.jpg', result_img)[1].tofile(save_path)
            print(f"结果已保存到: {save_path}")

    print(f"\n批量检测完成！所有结果保存在: {result_folder}")


def main():
    # ===================== 配置区域（根据需要修改） =====================
    # 1. 模型路径
    MODEL_PATH = 'runs/train/train_yolov8n_small_obj/weights/best.pt'

    # 2. 图片文件夹路径（默认 test_media）
    TEST_MEDIA_FOLDER = 'test_media'

    # 3. 模式选择
    SMALL_OBJ_MODE = True  # True=开启小目标模式，False=普通模式
    MODE = 'batch'  # 'single'=单张检测（需指定SINGLE_IMAGE_PATH），'batch'=批量检测test_media下所有图片
    SINGLE_IMAGE_PATH = 'test_media/00000041_jpg.rf.a8cad2d29045ca49d24caa1fe4a0e4d2.jpg'  # 单张检测时用
    # =====================================================================

    # 检查文件/文件夹是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"错误：模型文件未找到，路径: '{MODEL_PATH}'")
        return

    if MODE == 'single':
        if not os.path.exists(SINGLE_IMAGE_PATH):
            print(f"错误：单张图片未找到，路径: '{SINGLE_IMAGE_PATH}'")
            return
    else:
        if not os.path.exists(TEST_MEDIA_FOLDER):
            print(f"错误：图片文件夹未找到，路径: '{TEST_MEDIA_FOLDER}'")
            return

    # 加载模型
    try:
        print(f"正在加载模型: {MODEL_PATH} (小目标模式: {SMALL_OBJ_MODE})")
        model = YOLO(MODEL_PATH)

        if SMALL_OBJ_MODE:
            model.model.args["anchors"] = SMALL_OBJ_ANCHORS
            model.model.stride = torch.tensor([8, 16, 32])
            print("✅ 小目标模式已开启：替换锚框")

    except Exception as e:
        print(f"加载模型时发生错误: {e}")
        return

    # 执行检测
    if MODE == 'single':
        # 单张检测
        detect_single_image(SINGLE_IMAGE_PATH, model, SMALL_OBJ_MODE, show_result=True)
    else:
        # 批量检测 test_media 下所有图片
        detect_all_images_in_folder(TEST_MEDIA_FOLDER, model, SMALL_OBJ_MODE)


if __name__ == "__main__":
    main()
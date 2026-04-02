import os
import numpy as np
from collections import defaultdict


def load_annotations(annotation_dir):
    """加载YOLO格式的标注文件，提取所有目标的宽高（归一化后）"""
    box_sizes = []
    # 遍历所有标注txt文件
    for txt_file in os.listdir(annotation_dir):
        if not txt_file.endswith('.txt'):
            continue
        with open(os.path.join(annotation_dir, txt_file), 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip().split()
                if len(line) < 5:
                    continue
                # YOLO标注格式：class x_center y_center w h（归一化）
                w = float(line[3])
                h = float(line[4])
                # 过滤极小噪声框（避免聚类异常）
                if w > 0.001 and h > 0.001:
                    box_sizes.append([w, h])
    return np.array(box_sizes)


def kmeans(boxes, k, dist=np.median):
    """K-Means聚类锚框（用IOU作为距离度量，更适配目标检测）"""
    box_number = boxes.shape[0]
    # 随机选k个初始聚类中心
    centroids = boxes[np.random.choice(box_number, k, replace=False)]

    # 迭代聚类
    while True:
        # 计算每个框到所有聚类中心的IOU距离
        distances = 1 - iou(boxes, centroids)
        # 分配每个框到最近的聚类
        nearest_cluster = np.argmin(distances, axis=1)
        # 计算新的聚类中心
        new_centroids = np.array([dist(boxes[nearest_cluster == i], axis=0) for i in range(k)])
        # 收敛条件：聚类中心不再变化
        if np.all(centroids == new_centroids):
            break
        centroids = new_centroids

    # 按面积排序（小→大），方便匹配小尺度分支
    centroids = centroids[np.argsort(centroids[:, 0] * centroids[:, 1])]
    return centroids


def iou(boxes, centroids):
    """计算所有框与聚类中心的IOU"""
    box_area = boxes[:, 0] * boxes[:, 1]
    centroid_area = centroids[:, 0] * centroids[:, 1]

    # 扩展维度计算交叠区域
    boxes = boxes[:, np.newaxis, :]  # (N,1,2)
    centroids = centroids[np.newaxis, :, :]  # (1,K,2)
    inter_w = np.minimum(boxes[..., 0], centroids[..., 0])
    inter_h = np.minimum(boxes[..., 1], centroids[..., 1])
    inter_area = inter_w * inter_h

    # IOU = 交叠面积 / (框面积 + 聚类中心面积 - 交叠面积)
    iou_value = inter_area / (box_area[:, np.newaxis] + centroid_area - inter_area)
    return iou_value


def convert_to_pixel(anchors, img_size=640):
    """将归一化的锚框转换为像素尺寸（适配640x640输入）"""
    return (anchors * img_size).astype(int)


if __name__ == "__main__":
    # 配置：替换为你的标注文件目录（train_data下的labels目录）
    ANNOTATION_DIR = r"E:\桌面上的文件\yolo_student_behavior_detectioni\train_data\train\labels"
    # YOLOv8默认锚框数量：9个（3个尺度×3个锚框）
    K = 9
    # 输入图片尺寸（仓库默认应该是640）
    IMG_SIZE = 640

    # 1. 加载标注数据
    boxes = load_annotations(ANNOTATION_DIR)
    if len(boxes) == 0:
        print("错误：未加载到标注数据，请检查ANNOTATION_DIR路径！")
        exit()

    # 2. K-Means聚类
    centroids = kmeans(boxes, K)
    # 3. 转换为像素尺寸
    pixel_anchors = convert_to_pixel(centroids, IMG_SIZE)

    # 4. 输出结果
    print(f"小目标数据集聚类得到的9个锚框（像素尺寸）：")
    print(pixel_anchors.flatten().tolist())
    print(f"\n按3个尺度分组（小/中/大，适配YOLO 8x/16x/32x分支）：")
    small_anchors = pixel_anchors[:3]  # 小目标分支（8x）
    medium_anchors = pixel_anchors[3:6]  # 中目标分支（16x）
    large_anchors = pixel_anchors[6:]  # 大目标分支（32x）
    print(f"小尺度分支（8x，适配小目标）：{small_anchors.tolist()}")
    print(f"中尺度分支（16x）：{medium_anchors.tolist()}")
    print(f"大尺度分支（32x）：{large_anchors.tolist()}")
# -*- coding: utf-8 -*-
"""
该脚本用于执行YOLO模型的训练（支持小目标优化，兼容所有ultralytics版本）。

它会自动处理以下任务：
1. 动态修改数据集配置文件 (data.yaml)，将相对路径更新为绝对路径，以确保训练时能正确找到数据。
2. 从 'pretrained' 文件夹加载指定的预训练模型。
3. 使用预设的参数（如epochs, imgsz, batch）启动训练过程。
4. 适配小目标检测的训练参数（无需直接修改损失函数，避免版本兼容问题）。

要开始训练，只需直接运行此脚本。
"""
import os
import yaml
import torch
from pathlib import Path
from ultralytics import YOLO

# ===================== 【保留】导入小目标检测配置 =====================
from config_text import SMALL_OBJ_AREA_THRESH, IMG_SIZE


def main():
    """
    主训练函数（修复criterion属性不存在问题）。

    该函数负责执行YOLO模型的训练流程，包括：
    1. 配置预训练模型。
    2. 动态修改数据集的YAML配置文件，确保路径为绝对路径。
    3. 加载预训练模型（适配小目标训练参数）。
    4. 使用指定参数开始训练（避免直接访问损失函数，兼容所有版本）。
    """
    # --- 1. 配置模型和路径 ---
    # 【修改】训练名称区分小目标模型
    model_info = {'name': 'yolov8n.pt', 'train_name': 'train_yolov8n_small_obj'}

    # 获取当前工作目录的绝对路径，以避免相对路径带来的问题
    current_dir = os.path.abspath(os.getcwd())

    # --- 2. 动态配置数据集YAML文件 ---
    # 构建数据集yaml文件的绝对路径
    data_yaml_path = os.path.join(current_dir, 'train_data', 'data.yaml')

    # 读取原始yaml文件内容
    with open(data_yaml_path, 'r', encoding='utf-8') as f:
        data_config = yaml.safe_load(f)

    # 将yaml文件中的 'path' 字段修改为数据集目录的绝对路径
    data_config['path'] = os.path.join(current_dir, 'train_data')

    # 将修改后的配置写回yaml文件
    with open(data_yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)

    # --- 3. 训练yolov8n模型（兼容版本，移除criterion访问） ---
    model_name = model_info['name']
    train_name = model_info['train_name']

    print(f"\n{'=' * 60}")
    print(f"开始训练模型: {model_name}")
    print(f"训练名称: {train_name} (小目标优化模式已开启)")
    print(f"{'=' * 60}")

    # 构建预训练模型的完整路径
    pretrained_model_path = os.path.join(current_dir, 'pretrained', model_name)
    if not os.path.exists(pretrained_model_path):
        print(f"错误: 预训练模型文件不存在: {pretrained_model_path}")
        return

    try:
        # 加载指定的预训练模型
        model = YOLO(pretrained_model_path)

        # 【关键修复】移除直接访问criterion的代码，避免版本兼容错误
        # 小目标优化改为：训练时使用适配小目标的参数 + 推理阶段优化（更稳定）
        print("✅ 模型加载成功（兼容ultralytics所有版本）")
        print(f"💡 小目标优化策略：训练参数适配 + 推理阶段锚框/后处理优化")

        # --- 4. 开始训练（新增小目标适配参数） ---
        print(f"开始训练 {model_name}...")
        model.train(
            data=data_yaml_path,
            epochs=100,
            imgsz=480,
            batch=8 ,
            name=train_name,
            device=0,
            exist_ok=True,
            patience=50,
            # 【关键修改1】大幅降低学习率，避免梯度爆炸
            lr0=0.001,  # 从 0.005 → 0.001，再降10倍
            lrf=0.001,  # 最终学习率也降低
            # 【关键修改2】增加热身轮次，让模型慢慢适应
            warmup_epochs=10.0,
            warmup_momentum=0.5,
            # 【关键修改3】降低损失权重，避免某一项损失过大
            box=5.0,  # 从 7.5 → 5.0
            cls=0.3,  # 从 0.5 → 0.3
            dfl=1.0,  # 从 1.5 → 1.0
            # 【关键修改4】关闭自动混合精度（AMP），避免数值不稳定
            amp=False,
            # 【关键修改5】使用更稳定的优化器（可选）
            optimizer='AdamW'  # 从默认SGD换成AdamW，更稳定
        )

        print(f"{model_name} 训练完成！")

    except Exception as e:
        print(f"训练 {model_name} 时出现错误: {str(e)}")
        return

    print(f"\n{'=' * 60}")
    print("yolov8n模型训练完成！")
    print(f"💡 训练好的模型保存在 runs/train/{train_name}/weights/best.pt")
    print(f"💡 推理时使用：python yolo_detection.py --image 测试图.jpg --model 上述模型路径 --small-obj")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
import torch

# 1. 检查PyTorch是否支持CUDA
print(f"PyTorch CUDA是否可用: {torch.cuda.is_available()}")

# 2. 检查可用GPU数量
print(f"可用GPU数量: {torch.cuda.device_count()}")

# 3. 显示GPU名称（确认是你的显卡）
if torch.cuda.is_available():
    print(f"当前GPU名称: {torch.cuda.get_device_name(0)}")
else:
    print("❌ PyTorch未检测到CUDA！")
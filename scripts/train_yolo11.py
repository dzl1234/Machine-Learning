import os

# 新增：Windows 多进程兼容补丁
if os.name == 'nt':
    import multiprocessing

    multiprocessing.freeze_support()

import torch
from ultralytics import YOLO
from config import MODEL_NAME, EPOCHS, BATCH_SIZE, IMG_SIZE, DEVICE, YOLO_ROOT


def train():
    # 1. 强制单进程 + 固定 CUDA 环境
    torch.set_num_threads(1)  # 限制 CPU 线程数，避免冲突
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # 解决 CUDA 异步报错

    # 2. 初始化模型
    model = YOLO(MODEL_NAME)
    print(f"✅ 成功加载模型：{MODEL_NAME}")

    # 3. 拼接 yaml 路径
    yaml_path = os.path.join(YOLO_ROOT, "voc.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"❌ 找不到 voc.yaml：{yaml_path}")
    print(f"🔍 数据集配置文件：{yaml_path}")

    # 4. 开始训练（关闭多进程 + 适配 Windows）
    print("🚀 开始训练 YOLO11 模型（单进程模式）...")
    results = model.train(
        data=yaml_path,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=0,  # 核心：Windows 下必须设为 0
        amp=False,  # 关闭 AMP 避免 NumPy/CUDA 冲突
        patience=50,
        save=True,
        save_period=10,
        project="runs/train",
        name="voc_yolo11",
        exist_ok=True,
        verbose=True,
        seed=42,
        single_cls=False,
        rect=False,  # 关闭矩形推理，减少内存占用
        cache=False,  # 关闭数据缓存，避免多进程冲突
    )

    print("\n✅ 训练完成！")
    print(f"📊 结果保存路径：runs/train/voc_yolo11")


if __name__ == '__main__':
    # 验证环境
    print(f"📌 PyTorch 版本：{torch.__version__}")
    print(f"📌 CUDA 可用：{torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"📌 GPU 名称：{torch.cuda.get_device_name(0)}")

    # 启动训练
    train()

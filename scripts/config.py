# ================= 全局配置文件 =================
import os

# ========== 数据集路径配置 ==========
VOC_ROOT = r"D:\YOLO11_VOC_Experiment\data\VOCdevkit\VOC2012"
YOLO_ROOT = r"D:\YOLO11_VOC_Experiment\data\voc_yolo"

# ========== 模型配置 ==========
MODEL_NAME = "yolo11n.pt"

# ========== 训练参数配置 ==========
IMG_SIZE = 640
BATCH_SIZE = 16
EPOCHS = 1
DEVICE = 0

# ========== 类别配置 ==========
CLASSES = ['person', 'car', 'bus', 'bicycle']
NC = len(CLASSES)


# ========== 路径校验函数（仅手动运行时执行） ==========
def check_path_layer_by_layer(path):
    if not path:
        print("路径为空！")
        return False
    parts = [p for p in path.split(os.sep) if p]
    current = parts[0] + os.sep
    print(f"开始校验路径：{path}")
    print(f"1. 校验盘符：{current} → {'存在' if os.path.exists(current) else '不存在'}")

    for i in range(1, len(parts)):
        current = os.path.join(current, parts[i])
        exist = os.path.exists(current)
        print(f"{i + 1}. 校验层级：{current} → {'存在' if exist else '不存在'}")
        if not exist:
            print(f"❌ 错误：该层级路径不存在！")
            return False
    return True


# ========== 仅手动运行 config.py 时执行校验 ==========
if __name__ == '__main__':
    print("===== VOC_ROOT 路径校验 =====")
    voc_path_ok = check_path_layer_by_layer(VOC_ROOT)
    print("\n===== YOLO_ROOT 路径校验 =====")
    yolo_path_ok = check_path_layer_by_layer(YOLO_ROOT)

    if not voc_path_ok:
        raise ValueError(f"\nVOC数据集路径不存在！请检查：{VOC_ROOT}")
    os.makedirs(YOLO_ROOT, exist_ok=True)
    print(f"\n✅ 所有路径配置正确！")

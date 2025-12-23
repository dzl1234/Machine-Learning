import os
import shutil
import random
import xml.etree.ElementTree as ET
from config import VOC_ROOT, YOLO_ROOT, CLASSES

# ================= 参数 =================
TRAIN_RATIO = 0.8        # 80% 训练 / 20% 验证
RANDOM_SEED = 42
# ======================================


def convert_box(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x_center = (box[0] + box[1]) / 2.0
    y_center = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (
        x_center * dw,
        y_center * dh,
        w * dw,
        h * dh
    )


def parse_annotation(xml_path, label_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find('size')
    img_w = int(size.find('width').text)
    img_h = int(size.find('height').text)

    with open(label_path, 'w') as f:
        for obj in root.iter('object'):
            cls_name = obj.find('name').text
            if cls_name not in CLASSES:
                continue

            cls_id = CLASSES.index(cls_name)
            box = obj.find('bndbox')

            xmin = float(box.find('xmin').text)
            xmax = float(box.find('xmax').text)
            ymin = float(box.find('ymin').text)
            ymax = float(box.find('ymax').text)

            bb = convert_box((img_w, img_h), (xmin, xmax, ymin, ymax))
            f.write(f"{cls_id} {' '.join(map(str, bb))}\n")


def prepare_dirs():
    for s in ['train', 'val']:
        os.makedirs(os.path.join(YOLO_ROOT, 'images', s), exist_ok=True)
        os.makedirs(os.path.join(YOLO_ROOT, 'labels', s), exist_ok=True)


def main():
    random.seed(RANDOM_SEED)
    prepare_dirs()

    img_dir = os.path.join(VOC_ROOT, 'JPEGImages')
    ann_dir = os.path.join(VOC_ROOT, 'Annotations')

    # 1️⃣ 直接从 JPEGImages 读取所有图片 ID
    image_ids = [
        os.path.splitext(f)[0]
        for f in os.listdir(img_dir)
        if f.endswith('.jpg')
    ]

    # 2️⃣ 打乱并划分
    random.shuffle(image_ids)
    split_idx = int(len(image_ids) * TRAIN_RATIO)
    train_ids = image_ids[:split_idx]
    val_ids = image_ids[split_idx:]

    dataset = {
        'train': train_ids,
        'val': val_ids
    }

    # 3️⃣ 转换标注 + 拷贝图片
    for split, ids in dataset.items():
        for image_id in ids:
            xml_path = os.path.join(ann_dir, f'{image_id}.xml')
            img_path = os.path.join(img_dir, f'{image_id}.jpg')

            # 极少数图片可能没有标注，直接跳过
            if not os.path.exists(xml_path):
                continue

            label_path = os.path.join(
                YOLO_ROOT, 'labels', split, f'{image_id}.txt'
            )
            parse_annotation(xml_path, label_path)

            dst_img = os.path.join(
                YOLO_ROOT, 'images', split, f'{image_id}.jpg'
            )
            shutil.copy(img_path, dst_img)

    print('VOC → YOLO 转换完成')
    print(f'训练集：{len(train_ids)} 张')
    print(f'验证集：{len(val_ids)} 张')


if __name__ == '__main__':
    main()

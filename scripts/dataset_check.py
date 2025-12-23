import os
import cv2
import random
from config import YOLO_ROOT, CLASSES




def visualize_sample(split='train', num=5):
    img_dir = os.path.join(YOLO_ROOT, 'images', split)
    label_dir = os.path.join(YOLO_ROOT, 'labels', split)


    images = random.sample(os.listdir(img_dir), num)


    for img_name in images:
        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(label_dir, img_name.replace('.jpg', '.txt'))


        img = cv2.imread(img_path)
        h, w, _ = img.shape


        with open(label_path) as f:
            for line in f:
                cls_id, x, y, bw, bh = map(float, line.split())
                x1 = int((x - bw / 2) * w)
                y1 = int((y - bh / 2) * h)
                x2 = int((x + bw / 2) * w)
                y2 = int((y + bh / 2) * h)


                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, CLASSES[int(cls_id)], (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


        cv2.imshow('sample', img)
        cv2.waitKey(0)




if __name__ == '__main__':
    visualize_sample()
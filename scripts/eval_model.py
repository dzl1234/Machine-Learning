from ultralytics import YOLO




def evaluate():
    model = YOLO('runs/detect/train/weights/best.pt')
    metrics = model.val(data='data/voc_yolo/voc.yaml')
    print(metrics)




def predict():
    model = YOLO('runs/detect/train/weights/best.pt')
    model.predict(
        source='data/voc_yolo/images/val',
        save=True
    )




if __name__ == '__main__':
    evaluate()
    predict()
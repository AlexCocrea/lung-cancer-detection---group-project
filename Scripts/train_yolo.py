from ultralytics import YOLO
from pathlib import Path

def train_yolo(data_yaml_path, epochs=100, imgsz=512):
    weights_path = Path('runs/train_dataset_new_v2/weights/best.pt')
    if weights_path.exists():
        print(f"[INFO] Found existing weights at {weights_path}. Skipping training.")
        return str(weights_path)

    model = YOLO('yolov8n.pt')
    model.train(data=data_yaml_path, epochs=epochs, imgsz=imgsz, workers=2, batch=4)
    print("[INFO] Training completed.")
    return str(weights_path)

if __name__ == '__main__':
    yaml_file = 'dataset/data.yaml'
    train_yolo(yaml_file, epochs=100)

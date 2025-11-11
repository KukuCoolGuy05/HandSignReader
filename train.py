from ultralytics import YOLO
import yaml
import os

def create_dataset_yaml():
    dataset_config = {
        'path': os.path.abspath('data'),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {
            0: 'rock',
            1: 'paper',
            2: 'scissors'
        }
    }
    with open('data/rps_dataset.yaml', 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    return 'data/rps_dataset.yaml'

def train_model(epochs=50, img_size=640, batch_size=16):
    data_yaml = create_dataset_yaml()
    model = YOLO('yolov8n.pt')
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        name='rps_detector',
        patience=10,
        save=True,
        plots=True
    )
    
    print("\nTraining complete!")
    print(f"Best model saved to: runs/detect/rps_detector/weights/best.pt")
    
    return results

def validate_model(model_path):
    model = YOLO(model_path)
    results = model.val()
    return results

if __name__ == "__main__":
    print("=== Rock Paper Scissors Model Training ===\n")
    train_model(epochs=50, img_size=640, batch_size=16)
    validate_model('runs/detect/rps_detector/weights/best.pt')
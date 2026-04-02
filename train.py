from ultralytics import YOLO
import yaml, os, shutil

ASL_CLASSES = {
    0: 'A',  1: 'B',  2: 'C',  3: 'D',  4: 'E',
    5: 'F',  6: 'G',  7: 'H',  8: 'I',  9: 'J',
   10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O',
   15: 'P', 16: 'Q', 17: 'R', 18: 'S', 19: 'T',
   20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y',
   25: 'Z', 26: 'del', 27: 'nothing', 28: 'space'
}


def create_dataset_yaml(out_path='data/asl_dataset.yaml'):
    abs_data = os.path.abspath('data').replace('\\', '/')
    cfg = {
        'path':  abs_data,
        'train': 'images/train',
        'val':   'images/val',
        'nc':    len(ASL_CLASSES),
        'names': ASL_CLASSES,
    }
    os.makedirs('data', exist_ok=True)
    with open(out_path, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    return out_path


def train_model(
    base_model  = 'yolov8n.pt',
    epochs      = 50,
    img_size    = 640,
    batch_size  = 8,
    run_name    = 'asl_detector',
    freeze_backbone = False,
):
    data_yaml = create_dataset_yaml()

    model = YOLO(base_model)

    train_args = dict(
        data      = data_yaml,
        epochs    = epochs,
        imgsz     = img_size,
        batch     = batch_size,
        name      = run_name,
        patience  = 15,
        save      = True,
        plots     = True,
        hsv_h     = 0.015,
        hsv_s     = 0.7,
        hsv_v     = 0.4,
        flipud    = 0.0,
        fliplr    = 0.5,
        mosaic    = 1.0,
        degrees   = 10,
        translate = 0.1,
        scale     = 0.3,
    )

    if freeze_backbone:
        train_args['freeze'] = 10
    print(f"\n[train] Starting training: {epochs} epochs, batch={batch_size}, img={img_size}")
    results = model.train(**train_args)
    best_path = f'runs/detect/{run_name}/weights/best.pt'
    print(f"\n[train] Done!  Best weights → {best_path}")
    return results, best_path


def validate_model(model_path, data_yaml='data/asl_dataset.yaml'):
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml)
    return metrics


def export_model(model_path, fmt='onnx'):
    model = YOLO(model_path)
    model.export(format=fmt)

if __name__ == "__main__":
    for split in ('train', 'val'):
        img_dir = f'data/images/{split}'
        lbl_dir = f'data/labels/{split}'
        if not os.path.isdir(img_dir):
            print(f"\nMissing folder: {img_dir}")
            raise SystemExit(1)

    results, best_pt = train_model(
        base_model = 'yolov8n.pt',
        epochs     = 50,
        img_size   = 640,
        batch_size = 8,
    )

    validate_model(best_pt)
    print(f"python main.py {best_pt}")
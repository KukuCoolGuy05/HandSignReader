# replace debug.py contents with this
from ultralytics import YOLO
import cv2, os, yaml

# ── 1. Check which weights file is actually being used ────────────────────────
for weights in ['runs/detect/asl_detector/weights/best.pt',
                'runs/detect/asl_detector/weights/last.pt']:
    size = os.path.getsize(weights) / 1e6 if os.path.exists(weights) else 0
    print(f"{weights}: {size:.1f} MB")

# ── 2. Check the YAML the model was actually trained with ─────────────────────
yaml_path = 'data/asl_dataset.yaml'
with open(yaml_path) as f:
    print(f"\nYAML contents:\n{f.read()}")

# ── 3. Try last.pt instead of best.pt ─────────────────────────────────────────
model = YOLO('runs/detect/asl_detector/weights/last.pt')

# ── 4. Try with very low confidence ───────────────────────────────────────────
img_path = 'data/images/val/' + os.listdir('data/images/val')[0]
img = cv2.imread(img_path)
print(f"\nImage shape: {img.shape}")

results = model(img, conf=0.01, verbose=True)  # extremely low threshold
print(f"Detections at conf=0.01: {len(results[0].boxes)}")
for box in results[0].boxes:
    cls  = int(box.cls[0])
    conf = float(box.conf[0])
    print(f"  → {model.names[cls]}  {conf:.2%}")

# ── 5. Check training args to see what data path was actually used ────────────
args_path = 'runs/detect/asl_detector/args.yaml'
if os.path.exists(args_path):
    with open(args_path) as f:
        content = f.read()
    # just print the data line
    for line in content.split('\n'):
        if 'data' in line or 'imgsz' in line or 'epochs' in line or 'batch' in line:
            print(line)
from ultralytics import YOLO
import glob, os

model = YOLO("yolov8n.pt")   # downloads ~6 MB the first time
os.makedirs("test_out", exist_ok=True)

for f in sorted(glob.glob("test_imgs/*")):
    r = model(f, verbose=False)[0]
    labels = [model.names[int(c)] for c in r.boxes.cls]
    print(os.path.basename(f), "->", labels if labels else "nothing detected")
    r.save(filename=f"test_out/{os.path.basename(f)}")

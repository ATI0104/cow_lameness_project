from ultralytics import YOLO
from pathlib import Path

model = YOLO("yolo26x-pose.pt")

data_path = Path("pose_v1/data.yaml")
if not data_path.is_file():
    raise FileNotFoundError(f"Dataset config not found: {data_path}")

EPOCHS = 300
IMGSZ = 640
BATCH = 16
PATIENCE = 50


model.train(
    data=str(data_path),
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    patience=PATIENCE,
    plots=True,
)

best = Path(model.trainer.save_dir) / "weights" / "best.pt"
 

from ultralytics import YOLO
import os

save_path = r'C:\ultralytics-segment\ultralytics-segment\runs\segment\predict'
os.makedirs(save_path, exist_ok=True)

# Load a model
model = YOLO("yolo11n-seg.pt")  # load an official model
model = YOLO("C:/ultralytics-segment/ultralytics-segment/runs/segment/train_EDW-C3k2_200/weights/best.pt")  # load a custom model

# Predict with the model
results = model.predict(
    "C:/ultralytics-segment/ultralytics-segment/ultralytics/mydata/test/images/122.jpg",
    save=True,
    save_dir=save_path,
    exist_ok=True,
    line_width=2)  # predict on an image

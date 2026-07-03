from ultralytics import YOLO

# Load a model
model = YOLO("ultralytics/cfg/models/11/yolo11-seg-EDW_C3k2.yaml")
model = YOLO("ultralytics-segment/yolo11n-seg.pt")
model = YOLO("yolo11-seg-EDW_C3k2.yaml").load("yolo11n.pt")

# Train the model
model.train(data='C:/ultralytics-segment/ultralytics-segment/ultralytics/cfg/datasets/mydata.yaml', epochs=50, imgsz=640, workers=0)


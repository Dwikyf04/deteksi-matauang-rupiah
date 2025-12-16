
import cv2
from ultralytics import YOLO

money_model = YOLO('yolov8n.pt')

money_model.train(
    data=r'C:\Users\dwiky\Downloads\Uang rupiah.v2i.yolov8\data.yaml', 
    epochs=50, 
    imgsz=640,
    batch=8, name='uang_rupiah_model') 
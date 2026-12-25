from ultralytics import YOLO

# 加载训练得到的最佳模型
model = YOLO("hand_pose_training/exp12/weights/best.pt")
results = model.track(source=0, show=True)  

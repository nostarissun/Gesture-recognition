from ultralytics import YOLO

# 加载训练得到的最佳模型
model = YOLO("C:/Users/联想/Desktop/opencv/hand_pose_training/exp12/weights/best.pt")
results = model.track(source=0, show=True)  

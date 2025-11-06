from ultralytics import YOLO
import os

def main():
    model = YOLO('yolov8n-pose.pt')
    # 参数
    results = model.train(
        data=r"C:\Users\联想\Desktop\opencv\hand_dataset.yaml",
        epochs=100,
        batch=16,
        imgsz=224,           
        device=0,
        
        project='hand_pose_training', 
        name='exp1',
        
        lr0=0.001,
        patience=10,
        single_cls=True,     
        
        # 损失权重配置
        box=7.5,
        cls=0.5,
        pose=12.0,           
        kobj=1.0,
    )

if __name__ == '__main__':
    main()


    
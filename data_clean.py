import json
import os
from pathlib import Path

# 加载train.json文件
with open('C://Users//联想//Desktop//opencv//FreiHAND_pub_v2//annotations//freihand_train.json', 'r') as f:
    data = json.load(f)


os.makedirs('labels/train', exist_ok=True)
os.makedirs('images/train', exist_ok=True)

# 映射图像ID到图像信息
images_info = {img['id']: img for img in data['images']}

# 处理每个标注
for ann in data['annotations']:
    image_id = ann['image_id']
    img_info = images_info[image_id]
    img_width = img_info['width']
    img_height = img_info['height']
    file_name = img_info['file_name']
    
    # 获取边界框 [x, y, width, height]
    bbox = ann['bbox']
    x_center = bbox[0] + bbox[2] / 2
    y_center = bbox[1] + bbox[3] / 2
    width = bbox[2]
    height = bbox[3]
    
    # 归一化边界框坐标
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = width / img_width
    height_norm = height / img_height
    
    # 处理关键点：每3个值一组 [x, y, visibility]
    keypoints = ann['keypoints']
    kpt_list = []
    for i in range(0, len(keypoints), 3):
        x = keypoints[i] / img_width
        y = keypoints[i+1] / img_height
        v = keypoints[i+2]
        kpt_list.extend([x, y, v])
    
    # 构建YOLO格式的行
    line = f"0 {x_center_norm} {y_center_norm} {width_norm} {height_norm} " + " ".join(map(str, kpt_list)) + "\n"
    
#txt格式保存
    txt_file_name = Path(file_name).stem + '.txt'
    txt_path = os.path.join('labels/train', txt_file_name)
    with open(txt_path, 'w') as f_txt:
        f_txt.write(line)
    

    src_image_path = file_name  
    dst_image_path = os.path.join('images/train', os.path.basename(file_name))


print("转换完成！")

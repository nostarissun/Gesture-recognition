# 手势 21 关键点检测（YOLOv8-pose + FreiHAND）

本科课程设计：用 YOLOv8n-pose 在 FreiHAND 数据集上微调，检测单只手的 21 个关键点。
`Untitled-1.py` 另附一个基于 MediaPipe 的零训练 Demo（摄像头实时手部关键点）。

## 目录

| 路径 | 说明 |
|---|---|
| `data_clean.py` | 把 FreiHAND 标注（JSON）转成 YOLO-pose 格式的 labels 并复制图片 |
| `hand_dataset.yaml` | YOLO 数据集配置（1 类 hand，21 个关键点） |
| `train.py` | 训练脚本（ultralytics） |
| `show.py` | 加载 `best.pt` 摄像头实时检测 |
| `Untitled-1.py` | MediaPipe 手部关键点演示 |
| `hand_pose_training/exp12/` | 最终一次训练产物：日志、曲线、batch 可视化、权重 |
| `yolov8n-pose.pt` | 预训练权重（本地留存，ultralytics 也会自动下载） |

`exp12/weights/last.pt`、`yolov8n.pt`、`yolo11n.pt` 已从仓库移除（未使用 / 体积大，ultralytics 会自动下载）。

## 数据准备

1. 下载 [FreiHAND v2](https://github.com/lmb-freiburg/freihand) 解压到本目录下的 `FreiHAND_pub_v2/`（包含 `annotations/freihand_train.json` 和 `training/rgb/`）
2. 生成 YOLO 格式标签并复制图片：
   ```bash
   python data_clean.py
   ```
   输出：`labels/train/*.txt`、`images/train/*.jpg`

## 训练与运行

```bash
pip install ultralytics opencv-python
python train.py     # yolov8n-pose，imgsz=224，batch=16，epochs=100，patience=10，lr0=0.001
python show.py      # 摄像头实时检测
```

## 结果（exp12，第 48 轮，见 `hand_pose_training/exp12/results.csv`）

| 指标 | Bounding Box | Pose (关键点) |
|---|---|---|
| Precision | 0.799 | 0.730 |
| Recall | 0.999 | 0.909 |
| mAP50 | 0.834 | 0.761 |
| mAP50-95 | 0.720 | 0.405 |

**注意**：`hand_dataset.yaml` 里 `val` 与 `train` 指向同一批图片（FreiHAND 的原始训练集），所以上述指标偏乐观；应划分独立验证集后再评估，这也是后续要改的地方。

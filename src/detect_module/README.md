# Detect Module

这是一个基于 YOLO (Ultralytics) 的多功能目标检测 ROS 1 功能包。它集成了多种检测任务，并支持 OCR 辅助识别。

## 功能

- **多任务检测**: 支持火焰、行人、垃圾桶、交通标志、红绿灯、车牌等多种目标的检测。
- **OCR 集成**: 
  - 火灾检测时识别楼宇名称。
  - 车牌检测时识别车牌号。
- **红绿灯分析**: 识别红绿灯颜色并判断通行状态 (Go/Stop)。
- **ROS Topic 支持**: 可以直接从 ROS 图像话题获取图像进行检测。

## 依赖

- Python 3
- `ultralytics` (YOLO)
- `opencv-python`
- `ocr_module` (可选，用于文字识别)

## 模型文件

模型文件应放置在 workspace 的 `models/` 目录下：
- `cp.pt` (车牌)
- `fire.pt` (火焰)
- `person.pt` (行人)
- `rubbish_bin.pt` (垃圾桶)
- `stop.pt` (交通标志)
- `trafficlight.pt` (红绿灯)

## 接口

### Python API

```python
from detect_module import (
    detect_fire,
    detect_person,
    detect_rubbish_bin,
    detect_sign_board,
    detect_license_plate,
    detect_traffic_light
)

# 示例：检测火焰 (支持传入图片路径、OpenCV图像或 ROS Topic 名称)
result = detect_fire(image_input="camera_topic_name") 
# 或者 result = detect_fire(image_input="/path/to/image.jpg")

print(result)
```

### 返回值

函数返回一个字典：

```python
{
    "success": bool,        # 是否成功
    "data": {               # 检测数据
        "detected": bool,   # 是否检测到目标
        "count": int,       # 检测到的目标数量
        "results": [        # 详细结果列表
            {
                "box": [x1, y1, x2, y2],
                "confidence": float,
                "label": str,
                "ocr_text": str, # (可选) OCR 识别结果
                "action": str    # (可选) 红绿灯动作 (go/stop)
            },
            ...
        ]
    },
    "message": str          # 状态信息或错误描述
}
```

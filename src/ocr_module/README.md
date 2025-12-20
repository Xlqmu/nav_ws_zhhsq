# OCR Module

这是一个基于 PaddleOCR 的中文文字识别 ROS 1 功能包。

## 功能

- 识别图像中的中文和英文文字。
- 支持置信度过滤。
- 支持图像路径或 OpenCV 图像数据作为输入。

## 依赖

- Python 3
- `paddlepaddle`
- `paddleocr`
- `opencv-python`

## 安装依赖

```bash
pip3 install paddlepaddle paddleocr
```

## 接口

### Python API

```python
from ocr_module import recognize_text

# 识别图像文件
result = recognize_text("/path/to/image.jpg")

# 或者识别 OpenCV 图像对象
# import cv2
# img = cv2.imread("/path/to/image.jpg")
# result = recognize_text(img)

print(result)
```

### 返回值

函数返回一个字典：

```python
{
    "success": bool,        # 是否成功
    "data": [               # 识别结果列表
        {
            "text": str,    # 识别到的文本
            "confidence": float, # 置信度
            "box": list     # 坐标框 [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
        },
        ...
    ],
    "message": str          # 状态信息或错误描述
}
```

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import cv2
import numpy as np

# 尝试导入 PaddleOCR，如果未安装则给出提示
try:
    from paddleocr import PaddleOCR
except ImportError:
    print("❌ 错误: 未找到 paddleocr 模块。请运行: pip3 install paddlepaddle paddleocr")
    PaddleOCR = None

class ChineseOCR:
    def __init__(self, use_gpu=False):
        if PaddleOCR is None:
            raise ImportError("PaddleOCR not installed")
            
        print("正在初始化 OCR 模型，请稍候...")
        # 初始化 PaddleOCR
        # use_angle_cls=True: 启用方向分类器，支持识别旋转的文字
        # lang='ch': 设置语言为中文
        self.ocr = PaddleOCR(use_angle_cls=True, lang='ch')
        print("✅ OCR 模型初始化完成")

    def recognize(self, image_input, conf_threshold=0.7):
        """
        识别图像中的文字
        :param image_input: 图像路径(str) 或 OpenCV 图像数据(numpy.ndarray)
        :param conf_threshold: 置信度阈值，低于此值的识别结果将被过滤
        :return: 字典 {'success': bool, 'data': list, 'message': str}
        """
        result_dict = {
            "success": False,
            "data": [],
            "message": ""
        }

        if image_input is None:
            result_dict["message"] = "Input image is None"
            return result_dict

        # 如果是路径，PaddleOCR 会自己处理，如果是 numpy array 也可以直接传
        try:
            # result = self.ocr.ocr(image_input, cls=True)
            # 新版 API 可能不支持 cls 参数或者方法名变了，尝试不传 cls
            result = self.ocr.ocr(image_input)
        except Exception as e:
            print(f"❌ OCR 识别出错: {e}")
            result_dict["message"] = f"OCR Error: {str(e)}"
            return result_dict

        detected_texts = []
        
        if not result:
            result_dict["success"] = True
            result_dict["message"] = "No result from OCR"
            return result_dict

        # 处理新版 API 返回结果 (list of dicts)
        if isinstance(result[0], dict):
            for res in result:
                if 'rec_texts' in res and 'rec_scores' in res:
                    texts = res['rec_texts']
                    scores = res['rec_scores']
                    for text, score in zip(texts, scores):
                        if score >= conf_threshold:
                            detected_texts.append(text)
        
        # 处理旧版 API 返回结果 (list of lists)
        elif isinstance(result[0], list):
            for line in result[0]:
                # line: [box, (text, score)]
                if len(line) >= 2:
                    text_info = line[1]
                    if isinstance(text_info, tuple) or isinstance(text_info, list):
                        text = text_info[0]
                        confidence = text_info[1]
                        if confidence >= conf_threshold:
                            detected_texts.append(text)
        
        result_dict["success"] = True
        result_dict["data"] = detected_texts
        if detected_texts:
            result_dict["message"] = "Success"
        else:
            result_dict["message"] = "No text passed confidence threshold"
            
        return result_dict

# 全局单例
_global_ocr = None

def get_ocr_instance():
    global _global_ocr
    if _global_ocr is None:
        # 默认不使用 GPU，因为在某些嵌入式设备上配置 GPU 环境较麻烦
        # 如果你有 NVIDIA 显卡并配置好了 CUDA，可以改为 use_gpu=True
        _global_ocr = ChineseOCR(use_gpu=False)
    return _global_ocr

def recognize_text(image, conf_threshold=0.7):
    """
    模块级便捷函数
    """
    try:
        instance = get_ocr_instance()
        return instance.recognize(image, conf_threshold=conf_threshold)
    except Exception as e:
        print(f"OCR 调用失败: {e}")
        return {
            "success": False,
            "data": [],
            "message": f"Module call failed: {e}"
        }

if __name__ == "__main__":
    # 简单的测试代码
    import sys
    
    # 创建一个简单的测试图像（如果有的话）或者提示用户
    print("OCR 模块测试...")
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        print(f"正在识别: {img_path}")
        texts = recognize_text(img_path)
        print("识别结果:", texts)
    else:
        print("请提供图片路径进行测试，例如: python3 ocr.py test.jpg")

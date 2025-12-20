#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import cv2
import numpy as np

# 这一步很关键：确保能导入同级目录的 ocr.py
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

try:
    import ocr
except ImportError as e:
    print(f"❌ 依然无法导入 ocr 模块: {e}")
    print(f"当前 Python 搜索路径: {sys.path}")
    sys.exit(1)

def main():
    print("=" * 40)
    print("🚀 在 ocr_module 内部进行测试")
    print("=" * 40)

    # 1. 检查命令行是否提供了图片路径
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        print(f"📂 使用图片: {img_path}")
    else:
        # 如果没提供，生成一张临时图片
        img_path = "temp_test.jpg"
        print(f"⚠️ 未提供图片，生成临时测试图: {img_path}")
        image = np.zeros((300, 600, 3), dtype=np.uint8) + 255
        cv2.putText(image, "HELLO_WORLD", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
        cv2.imwrite(img_path, image)

    # 2. 调用识别
    if not os.path.exists(img_path):
        print(f"❌ 图片不存在: {img_path}")
        return

    try:
        print("⚡ 正在调用 recognize_text...")
        result = ocr.recognize_text(img_path)
        
        if result['success']:
            print(f"✅ 识别成功: {result['data']}")
        else:
            print(f"❌ 识别失败: {result['message']}")
            
    except Exception as e:
        print(f"❌ 运行异常: {e}")

    # 3. 清理临时文件
    if len(sys.argv) <= 1 and os.path.exists("temp_test.jpg"):
        os.remove("temp_test.jpg")
        print("🧹 清理临时文件完成")

if __name__ == "__main__":
    main()

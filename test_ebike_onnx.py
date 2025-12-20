#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电动车 ONNX 模型测试脚本
使用 onnxruntime 进行推理
"""

import cv2
import numpy as np
import onnxruntime as ort
import os
from pathlib import Path

class EbikeONNXDetector:
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.4):
        """
        初始化 ONNX 检测器
        :param model_path: ONNX 模型路径
        :param conf_threshold: 置信度阈值
        :param iou_threshold: NMS IOU 阈值
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # 加载 ONNX 模型
        print(f"Loading ONNX model from: {model_path}")
        self.session = ort.InferenceSession(model_path)
        
        # 获取输入输出信息
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"Input name: {self.input_name}")
        print(f"Output name: {self.output_name}")
        print(f"Input shape: {self.session.get_inputs()[0].shape}")
        print(f"Output shape: {self.session.get_outputs()[0].shape}")
        
        # 输入尺寸
        self.input_width = 640
        self.input_height = 640
        
        # 类别名称 (根据实际模型调整)
        # YOLOv11训练时的类别顺序
        self.class_names = [
            'ebike_normal',      # 0: 正常电动车
            'ebike_fallen',      # 1: 倒伏电动车
            'ebike_illegal',     # 2: 违停电动车
            'class_3',           # 3: 未知类别3
            'class_4',           # 4: 未知类别4
            'class_5',           # 5: 未知类别5
            'class_6',           # 6: 未知类别6
        ]
    
    def preprocess(self, image):
        """
        预处理图像
        :param image: OpenCV BGR 图像
        :return: 预处理后的张量 [1, 3, 640, 640]
        """
        # 保存原始尺寸用于后处理
        self.orig_height, self.orig_width = image.shape[:2]
        
        # Resize 到模型输入尺寸 (保持宽高比，letterbox)
        img_resized = self.letterbox(image, (self.input_width, self.input_height))
        
        # BGR -> RGB
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # HWC -> CHW
        img_chw = img_rgb.transpose(2, 0, 1)
        
        # 归一化到 [0, 1]
        img_normalized = img_chw.astype(np.float32) / 255.0
        
        # 添加 batch 维度 [1, 3, 640, 640]
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        return img_batch
    
    def letterbox(self, image, new_shape=(640, 640), color=(114, 114, 114)):
        """
        Letterbox resize (保持宽高比)
        """
        shape = image.shape[:2]  # current shape [height, width]
        
        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        
        # Compute padding
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
        
        dw /= 2  # divide padding into 2 sides
        dh /= 2
        
        if shape[::-1] != new_unpad:  # resize
            image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        
        # 保存缩放比例用于后处理
        self.scale_ratio = r
        self.pad_w = dw
        self.pad_h = dh
        
        return image
    
    def postprocess(self, output):
        """
        后处理模型输出 (YOLOv11格式)
        :param output: 模型输出 [1, 11, 8400]
        :return: 检测结果列表
        """
        # YOLOv11-pose 输出格式: [batch, 4_bbox + num_classes, anchors]
        # 注意: 11 = 4(bbox) + 7(classes),不包含关键点(关键点在另一个输出)
        
        output = output[0]  # 去掉 batch 维度 -> [11, 8400]
        
        # 分离 bbox 和 类别分数
        bboxes = output[:4, :]  # [4, 8400] - xywh格式(中心点+宽高)
        class_scores = output[4:, :]  # [7, 8400] - 类别置信度
        
        # 转置以便逐个处理
        bboxes = bboxes.T  # [8400, 4]
        class_scores = class_scores.T  # [8400, 7]
        
        detections = []
        
        filter_stats = {'total': len(bboxes), 'out_of_range': 0, 'too_small': 0, 'low_conf': 0, 'passed': 0}
        
        for i in range(len(bboxes)):
            # 找到最大置信度的类别
            class_id = np.argmax(class_scores[i])
            confidence = class_scores[i][class_id]
            
            # 提取bbox (xywh格式: 中心点+宽高)
            x_center, y_center, width, height = bboxes[i]
            
            # ===== 关键过滤 =====
            # 1. 过滤中心点超出640x640范围的检测(无效anchor)
            if x_center < 0 or x_center > 640 or y_center < 0 or y_center > 640:
                filter_stats['out_of_range'] += 1
                continue
            
            # 2. 过滤面积过小的框
            if width < 10 or height < 10:
                filter_stats['too_small'] += 1
                continue
            
            # 3. 过滤bbox完全超出640x640范围的检测
            x1 = x_center - width / 2
            y1 = y_center - height / 2
            x2 = x_center + width / 2
            y2 = y_center + height / 2
            
            if x2 < 0 or x1 > 640 or y2 < 0 or y1 > 640:
                filter_stats['out_of_range'] += 1
                continue
            
            # 4. 过滤低置信度(对于logits,阈值设为1.0即可)
            if confidence < self.conf_threshold:
                filter_stats['low_conf'] += 1
                continue
            
            filter_stats['passed'] += 1
            
            # 映射回原图坐标 (考虑 letterbox 的缩放和padding)
            x1 = (x1 - self.pad_w) / self.scale_ratio
            y1 = (y1 - self.pad_h) / self.scale_ratio
            x2 = (x2 - self.pad_w) / self.scale_ratio
            y2 = (y2 - self.pad_h) / self.scale_ratio
            
            # 裁剪到图像边界
            x1 = max(0, min(x1, self.orig_width))
            y1 = max(0, min(y1, self.orig_height))
            x2 = max(0, min(x2, self.orig_width))
            y2 = max(0, min(y2, self.orig_height))
            
            # 过滤映射回原图后面积过小的框
            if (x2 - x1) < 20 or (y2 - y1) < 20:
                continue
            
            detections.append({
                'class_id': int(class_id),
                'class_name': self.class_names[class_id] if class_id < len(self.class_names) else f'class_{class_id}',
                'confidence': float(confidence),
                'bbox': [int(x1), int(y1), int(x2), int(y2)]
            })
        
        print(f"过滤统计: 总数={filter_stats['total']}, 超范围={filter_stats['out_of_range']}, "
              f"太小={filter_stats['too_small']}, 低置信度={filter_stats['low_conf']}, 通过={filter_stats['passed']}")
        print(f"NMS前检测数量: {len(detections)}")
        
        # NMS (非极大值抑制)
        detections = self.non_max_suppression(detections)
        
        print(f"NMS后检测数量: {len(detections)}")
        
        return detections
    
    def non_max_suppression(self, detections):
        """
        非极大值抑制 - 按类别分别进行
        """
        if len(detections) == 0:
            return []
        
        # 按类别分组
        class_detections = {}
        for det in detections:
            class_id = det['class_id']
            if class_id not in class_detections:
                class_detections[class_id] = []
            class_detections[class_id].append(det)
        
        # 对每个类别分别做 NMS
        keep = []
        for class_id, dets in class_detections.items():
            # 按置信度排序
            dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)
            
            while len(dets) > 0:
                # 取置信度最高的
                best = dets.pop(0)
                keep.append(best)
                
                # 过滤与 best 重叠度高的框
                dets = [
                    det for det in dets
                    if self.iou(best['bbox'], det['bbox']) < self.iou_threshold
                ]
        
        # 按置信度排序返回
        keep = sorted(keep, key=lambda x: x['confidence'], reverse=True)
        return keep
    
    def iou(self, box1, box2):
        """
        计算 IoU
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # 交集
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        inter_area = (x2_i - x1_i) * (y2_i - y1_i)
        
        # 并集
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def detect(self, image):
        """
        对图像进行检测
        :param image: OpenCV BGR 图像
        :return: 检测结果列表
        """
        # 预处理
        input_tensor = self.preprocess(image)
        
        # 推理
        output = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        
        # 后处理
        detections = self.postprocess(output)
        
        return detections
    
    def draw_detections(self, image, detections):
        """
        在图像上绘制检测结果
        """
        result_img = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            confidence = det['confidence']
            
            # 根据类别选择颜色
            if 'fallen' in class_name.lower() or '倒' in class_name:
                color = (0, 0, 255)  # 红色 - 倒伏
            elif 'illegal' in class_name.lower() or '违' in class_name:
                color = (0, 165, 255)  # 橙色 - 违停
            else:
                color = (0, 255, 0)  # 绿色 - 正常
            
            # 绘制边界框
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签
            label = f"{class_name} {confidence:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(result_img, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(result_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return result_img


def main():
    # 模型路径
    workspace_path = Path(__file__).parent
    model_path = workspace_path / "models" / "ebike.onnx"
    
    if not model_path.exists():
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    # 初始化检测器
    # YOLOv11 ONNX输出logits,需要较高阈值过滤背景(100对应sigmoid后>0.999...)
    detector = EbikeONNXDetector(str(model_path), conf_threshold=100.0, iou_threshold=0.4)
    
    # 测试图片路径 (请替换为实际图片路径)
    test_image_path = workspace_path / "test_ebike.jpg"
    
    # 如果没有测试图片，从摄像头读取
    if not test_image_path.exists():
        print("⚠️ 未找到测试图片，尝试从摄像头读取...")
        cap = cv2.VideoCapture(0)
        ret, image = cap.read()
        cap.release()
        
        if not ret:
            print("❌ 无法从摄像头读取图像")
            return
    else:
        # 读取测试图片
        image = cv2.imread(str(test_image_path))
        
        if image is None:
            print(f"❌ 无法读取图像: {test_image_path}")
            return
    
    print(f"✅ 图像尺寸: {image.shape}")
    
    # 执行检测
    print("\n🔍 开始检测...")
    detections = detector.detect(image)
    
    # 打印结果
    print(f"\n✅ 检测到 {len(detections)} 个目标:")
    for i, det in enumerate(detections, 1):
        print(f"  [{i}] {det['class_name']} - 置信度: {det['confidence']:.3f} - 位置: {det['bbox']}")
    
    # 绘制结果
    result_img = detector.draw_detections(image, detections)
    
    # 保存结果
    output_path = workspace_path / "ebike_detection_result.jpg"
    cv2.imwrite(str(output_path), result_img)
    print(f"\n📁 结果已保存到: {output_path}")
    
    # 显示结果
    cv2.imshow("Ebike Detection Result", result_img)
    print("\n按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

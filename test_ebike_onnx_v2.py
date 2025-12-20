#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电动车 ONNX 模型测试脚本 v2
YOLOv11-pose模型,输出格式: [1, 11, 8400]
  - 通道0-3: bbox (x_center, y_center, width, height)
  - 通道4: 类别置信度 (已sigmoid, 范围0-1)
  - 通道5-6: 关键点1 (x, y) - 前轮
  - 通道7: 关键点1置信度
  - 通道8-9: 关键点2 (x, y) - 车头
  - 通道10: 关键点2置信度
"""

import cv2
import numpy as np
import onnxruntime as ort
import math
from pathlib import Path
from detect_module import detector_ebike


class EbikeONNXDetector:
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.4):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        print(f"Loading ONNX model: {model_path}")
        self.session = ort.InferenceSession(model_path)
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_size = 640
        
        # 倒伏判断阈值
        self.fallen_angle = 45  # 角度小于45度判定为倒伏
        self.kpt_conf_threshold = 0.3
    
    def preprocess(self, image):
        """Letterbox预处理"""
        self.orig_h, self.orig_w = image.shape[:2]
        
        # 计算缩放比例
        r = min(self.input_size / self.orig_h, self.input_size / self.orig_w)
        new_h, new_w = int(self.orig_h * r), int(self.orig_w * r)
        
        # Resize
        img_resized = cv2.resize(image, (new_w, new_h))
        
        # Padding
        self.dh = (self.input_size - new_h) // 2
        self.dw = (self.input_size - new_w) // 2
        img_pad = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        img_pad[self.dh:self.dh+new_h, self.dw:self.dw+new_w] = img_resized
        
        self.scale = r
        
        # BGR->RGB, HWC->CHW, normalize
        img_input = img_pad[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return img_input[None]  # Add batch dim
    
    def postprocess(self, output):
        """
        后处理YOLOv11-pose输出
        output: [1, 11, 8400]
        """
        output = output[0]  # [11, 8400]
        
        # 解析各通道
        bboxes = output[:4]        # [4, 8400] - xywh
        obj_conf = output[4]       # [8400] - 目标置信度(已sigmoid)
        kpt1_xy = output[5:7]      # [2, 8400] - 关键点1坐标
        kpt1_conf = output[7]      # [8400] - 关键点1置信度
        kpt2_xy = output[8:10]     # [2, 8400] - 关键点2坐标
        kpt2_conf = output[10]     # [8400] - 关键点2置信度
        
        detections = []
        
        for i in range(output.shape[1]):
            conf = obj_conf[i]
            
            # 过滤低置信度
            if conf < self.conf_threshold:
                continue
            
            # 获取bbox
            x_c, y_c, w, h = bboxes[:, i]
            
            # 过滤太小的框
            if w < 10 or h < 10:
                continue
            
            # 转换为xyxy并映射回原图
            x1 = (x_c - w/2 - self.dw) / self.scale
            y1 = (y_c - h/2 - self.dh) / self.scale
            x2 = (x_c + w/2 - self.dw) / self.scale
            y2 = (y_c + h/2 - self.dh) / self.scale
            
            # 裁剪到图像边界
            x1 = max(0, min(x1, self.orig_w))
            y1 = max(0, min(y1, self.orig_h))
            x2 = max(0, min(x2, self.orig_w))
            y2 = max(0, min(y2, self.orig_h))
            
            # 过滤太小
            if (x2 - x1) < 20 or (y2 - y1) < 20:
                continue
            
            # 获取关键点并映射回原图
            kpt1_x = (kpt1_xy[0, i] - self.dw) / self.scale
            kpt1_y = (kpt1_xy[1, i] - self.dh) / self.scale
            kpt2_x = (kpt2_xy[0, i] - self.dw) / self.scale
            kpt2_y = (kpt2_xy[1, i] - self.dh) / self.scale
            
            # 判断倒伏状态
            status = self._classify_status(
                kpt1_x, kpt1_y, kpt1_conf[i],
                kpt2_x, kpt2_y, kpt2_conf[i]
            )
            
            detections.append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': float(conf),
                'status': status,
                'keypoints': [
                    (kpt1_x, kpt1_y, kpt1_conf[i]),
                    (kpt2_x, kpt2_y, kpt2_conf[i])
                ]
            })
        
        # NMS
        detections = self.nms(detections)
        return detections
    
    def _classify_status(self, x1, y1, c1, x2, y2, c2):
        """根据关键点角度判断状态，置信度不足也算normal"""
        if c1 < self.kpt_conf_threshold or c2 < self.kpt_conf_threshold:
            return "normal"
        dx = x2 - x1
        dy = y1 - y2  # 注意y轴向下
        angle = math.degrees(math.atan2(abs(dy), abs(dx)))
        return "normal" if angle >= self.fallen_angle else "fallen"
    
    def nms(self, detections):
        """NMS"""
        if len(detections) == 0:
            return []
        
        # 按置信度排序
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        while detections:
            best = detections.pop(0)
            keep.append(best)
            detections = [d for d in detections if self.iou(best['bbox'], d['bbox']) < self.iou_threshold]
        
        return keep
    
    def iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        inter = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        return inter / (area1 + area2 - inter) if (area1 + area2 - inter) > 0 else 0
    
    def detect(self, image, mode="ebike"):
        """
        mode: "ebike" - 区分normal/fallen，"person" - 全部映射为violation
        """
        input_tensor = self.preprocess(image)
        output = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        dets = self.postprocess(output)
        if mode == "person":
            for d in dets:
                d['status'] = 'violation'
        return dets
    
    def draw(self, image, detections):
        result = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            status = det['status']
            conf = det['confidence']
            
            # 颜色: 红色=倒伏, 绿色=正常, 黄色=未知
            if status == 'fallen':
                color = (0, 0, 255)
            elif status == 'normal':
                color = (0, 255, 0)
            else:
                color = (0, 255, 255)
            
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            
            label = f"{status} {conf:.2f}"
            cv2.putText(result, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # 绘制关键点
            for kpt in det['keypoints']:
                kx, ky, kc = kpt
                if kc > self.kpt_conf_threshold:
                    cv2.circle(result, (int(kx), int(ky)), 5, (255, 0, 0), -1)
        
        return result


def main():
    model_path = Path(__file__).parent / "models" / "ebike.onnx"
    
    if not model_path.exists():
        print(f"模型不存在: {model_path}")
        return
    
    detector = EbikeONNXDetector(str(model_path), conf_threshold=0.5, iou_threshold=0.4)
    
    # 测试图片
    test_image = Path(__file__).parent / "license_test_1765702816.jpg"
    if not test_image.exists():
        print("测试图片不存在,尝试摄像头")
        cap = cv2.VideoCapture(0)
        ret, image = cap.read()
        cap.release()
        if not ret:
            print("无法获取图像")
            return
    else:
        image = cv2.imread(str(test_image))
    
    print(f"图像尺寸: {image.shape}")
    
    # 检测
    # 普通电动车监测点
    # detections = detector.detect(image, mode="ebike")
    ebike_result=detector_ebike.detect(image, mode="ebike")
    if ebike_result['success']:
        illegal_parking_count = ebike_result['data'].get('illegal_parking_count', 0)
        print(f"检测到违停电动车数量: {illegal_parking_count}")
    else:
        print("电动车检测失败")
        return
    if result['success']:
        detections = result['detections']
    # # 如果是识别人时调用：
    # detections = detector.detect(image, mode="person")
    
    # 统计
    normal_count = sum(1 for d in detections if d['status'] == 'normal')
    fallen_count = sum(1 for d in detections if d['status'] == 'fallen')
    unknown_count = sum(1 for d in detections if d['status'] == 'unknown')
    
    print(f"\n检测到 {len(detections)} 辆电动车:")
    print(f"  正常: {normal_count}")
    print(f"  倒伏: {fallen_count}")
    print(f"  未知: {unknown_count}")
    
    for i, det in enumerate(detections, 1):
        print(f"  [{i}] {det['status']} conf={det['confidence']:.2f} bbox={det['bbox']}")
    
    # 绘制并保存
    result = detector.draw(image, detections)
    output_path = Path(__file__).parent / "ebike_result_v2.jpg"
    cv2.imwrite(str(output_path), result)
    print(f"\n结果保存到: {output_path}")
    
    cv2.imshow("Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

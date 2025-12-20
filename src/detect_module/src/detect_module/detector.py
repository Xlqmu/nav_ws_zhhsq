#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
from ultralytics import YOLO
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from datetime import datetime
import onnxruntime

# 尝试导入 ocr_module，如果失败则不使用 OCR 功能
try:
    from ocr_module import recognize_text
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("⚠️ Warning: ocr_module not found. License plate recognition text might be unavailable.")

class UnifiedDetector:
    def __init__(self):
        # 自动检测工作空间路径
        self.workspace_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
        self.models_dir = os.path.join(self.workspace_path, "models")
        self.loaded_models = {}
        
        # 结果保存目录
        self.results_base_dir = self.workspace_path
        self.save_results = True  # 是否保存检测结果图片
        
        # 模型文件名映射
        self.model_files = {
            'license_plate': 'cp.pt',
            'fire': 'fire.pt',
            'person': 'person.pt',
            'rubbish_bin': 'rubbish_bin.pt',
            'sign_board': 'stop.pt',
            'traffic_light': 'trafficlight.pt',
            'ebike': 'ebike.onnx'  # 电动车检测模型
        }
        self.bridge = CvBridge()
        
        # 创建结果保存目录
        self._init_result_dirs()

        self.ebike_session = None
        self._init_ebike_model()


    def _init_ebike_model(self):
            """专门加载电动车 ONNX 模型"""
            try:
                model_path = os.path.join(self.models_dir, self.model_files['ebike'])
                if os.path.exists(model_path):
                    print(f"Loading ONNX model from {model_path}...")
                    self.ebike_session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
                    self.ebike_input_name = self.ebike_session.get_inputs()[0].name
                    self.ebike_output_name = self.ebike_session.get_outputs()[0].name
                else:
                    print(f"⚠️ Ebike model not found at {model_path}")
            except Exception as e:
                print(f"❌ Failed to load ebike model: {e}")

    def _init_result_dirs(self):
        """初始化结果保存目录"""
        dirs = [
            'fire_results',
            'person_results', 
            'rubbish_bin_results',
            'sign_results',
            'license_plate_results',
            'traffic_results',
            'ebike_results'
        ]
        for d in dirs:
            path = os.path.join(self.results_base_dir, d)
            if not os.path.exists(path):
                os.makedirs(path)
                
    def _save_result_image(self, image, detections, task_name, extra_info=None):
        """
        保存检测结果图片（带标注框）
        :param image: 原始图像
        :param detections: 检测结果列表
        :param task_name: 任务名称（用于确定保存目录）
        :param extra_info: 额外信息（显示在图片上）
        :return: 保存的文件路径
        """
        if not self.save_results or image is None:
            return None
            
        # 复制图像用于绘制
        result_img = image.copy()
        
        # 颜色映射
        colors = {
            'fire': (0, 0, 255),      # 红色
            'person': (0, 255, 0),     # 绿色
            'rubbish_bin': (255, 165, 0),  # 橙色
            'sign_board': (255, 0, 255),   # 紫色
            'license_plate': (255, 255, 0), # 青色
            'traffic_light': (0, 255, 255), # 黄色
            'ebike': (128, 0, 128)     # 深紫色
        }
        color = colors.get(task_name, (0, 255, 0))
        
        # 绘制检测框
        for det in detections:
            box = det.get('box', [])
            label = det.get('label', '')
            conf = det.get('conf', 0)
            
            if len(box) == 4:
                x1, y1, x2, y2 = box
                cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
                
                # 标签文本
                text = f"{label} {conf:.2f}" if label else f"{conf:.2f}"
                cv2.putText(result_img, text, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 添加额外信息
        if extra_info:
            cv2.putText(result_img, extra_info, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # 生成文件名（时间戳）
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{task_name}_{timestamp}.jpg"
        
        # 目录映射
        dir_map = {
            'fire': 'fire_results',
            'person': 'person_results',
            'rubbish_bin': 'rubbish_bin_results',
            'sign_board': 'sign_results',
            'license_plate': 'license_plate_results',
            'traffic_light': 'traffic_results',
            'ebike': 'ebike_results'
        }
        save_dir = os.path.join(self.results_base_dir, dir_map.get(task_name, 'results'))
        save_path = os.path.join(save_dir, filename)
        
        # 保存图片
        cv2.imwrite(save_path, result_img)
        rospy.loginfo(f"📁 检测结果已保存: {save_path}")
        
        return save_path

    def _capture_from_topic(self, topic, timeout=5.0):
        """从 ROS topic 抓取一张图片"""
        try:
            rospy.loginfo(f"📷 Waiting for image from {topic}...")
            msg = rospy.wait_for_message(topic, Image, timeout=timeout)
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            return cv_image
        except Exception as e:
            rospy.logerr(f"❌ Capture failed: {e}")
            return None

    def _load_model(self, task_name):
        """懒加载模型"""
        if task_name in self.loaded_models:
            return self.loaded_models[task_name]
        
        if task_name not in self.model_files:
            raise ValueError(f"Unknown task: {task_name}")
            
        model_path = os.path.join(self.models_dir, self.model_files[task_name])
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
            
        print(f"Loading model for {task_name} from {model_path}...")
        try:
            model = YOLO(model_path)
            self.loaded_models[task_name] = model
            return model
        except Exception as e:
            print(f"Failed to load model {task_name}: {e}")
            return None

    def _format_result(self, success, data=None, message="Success"):
        return {
            "success": success,
            "data": data,
            "message": message
        }

    def detect_fire(self, image=None, topic=None, conf_threshold=0.4):
        """
        火灾检测
        :param image: OpenCV 图像 (numpy array)
        :param topic: ROS 图像话题名称 (str)，如果提供则优先从话题抓取
        :return: {'count': int, 'boxes': list}
        """
        try:
            if topic:
                image = self._capture_from_topic(topic)
            
            if image is None:
                return self._format_result(False, message="No image provided or capture failed")

            model = self._load_model('fire')
            if not model: return self._format_result(False, message="Model load failed")
            
            results = model(image, verbose=False)
            fire_count = 0
            detections = []
            
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    if conf < conf_threshold: continue
                    
                    fire_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append({
                        'label': 'fire',
                        'box': [x1, y1, x2, y2],
                        'conf': conf
                    })
            
            # OCR 识别楼宇名称
            building_name = "Unknown"
            if OCR_AVAILABLE:
                ocr_res = recognize_text(image)
                if ocr_res['success'] and ocr_res['data']:
                    building_name = " ".join(ocr_res['data'])
            
            # 保存检测结果图片
            extra_info = f"Fire: {fire_count}, Building: {building_name}"
            self._save_result_image(image, detections, 'fire', extra_info)

            return self._format_result(True, {
                'count': fire_count, 
                'detections': detections,
                'building_name': building_name
            })
        except Exception as e:
            return self._format_result(False, message=str(e))

    def detect_person(self, image=None, topic=None, conf_threshold=0.5):
        """
        人员统计（区分社区人员和非社区人员）
        :param image: OpenCV 图像 (numpy array)
        :param topic: ROS 图像话题名称 (str)，如果提供则优先从话题抓取
        :return: {'community_count': int, 'non_community_count': int, 'detections': list}
        """
        try:
            if topic:
                image = self._capture_from_topic(topic)
            
            if image is None:
                return self._format_result(False, message="No image provided or capture failed")

            model = self._load_model('person')
            if not model: return self._format_result(False, message="Model load failed")
            
            results = model(image, verbose=False)
            community_count = 0
            non_community_count = 0
            detections = []
            
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    if conf < conf_threshold: continue
                    
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # 根据类别名称判断社区/非社区人员
                    # person.pt 类别: Resident(社区), Outsider(非社区)
                    is_community = True
                    if 'non' in class_name.lower() or 'outsider' in class_name.lower():
                        non_community_count += 1
                        is_community = False
                    else:
                        # Resident 或其他 -> 社区人员
                        community_count += 1
                        is_community = True
                    
                    detections.append({
                        'label': class_name,
                        'is_community': is_community,
                        'box': [x1, y1, x2, y2],
                        'conf': conf
                    })
            
            # 保存检测结果图片
            extra_info = f"Community: {community_count}, Non-community: {non_community_count}"
            self._save_result_image(image, detections, 'person', extra_info)
            
            return self._format_result(True, {
                'community_count': community_count,
                'non_community_count': non_community_count,
                'total_count': community_count + non_community_count,
                'detections': detections
            })
        except Exception as e:
            return self._format_result(False, message=str(e))

    def detect_rubbish_bin(self, image=None, topic=None, conf_threshold=0.5):
        """
        垃圾桶检测
        :param image: OpenCV 图像 (numpy array)
        :param topic: ROS 图像话题名称 (str)，如果提供则优先从话题抓取
        :return: {'count': int, 'detections': list}
        """
        try:
            if topic:
                image = self._capture_from_topic(topic)
            
            if image is None:
                return self._format_result(False, message="No image provided or capture failed")

            model = self._load_model('rubbish_bin')
            if not model: return self._format_result(False, message="Model load failed")
            
            results = model(image, verbose=False)
            count = 0
            detections = []
            
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    if conf < conf_threshold: continue
                    
                    count += 1
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append({
                        'label': class_name,
                        'box': [x1, y1, x2, y2],
                        'conf': conf
                    })
            
            # 保存检测结果图片
            extra_info = f"Rubbish bins: {count}"
            self._save_result_image(image, detections, 'rubbish_bin', extra_info)
            
            return self._format_result(True, {'count': count, 'detections': detections})
        except Exception as e:
            return self._format_result(False, message=str(e))

    def detect_sign_board(self, image=None, topic=None, conf_threshold=0.5):
        """
        指示牌检测
        :param image: OpenCV 图像 (numpy array)
        :param topic: ROS 图像话题名称 (str)，如果提供则优先从话题抓取
        :return: {'found': bool, 'detections': list}
        """
        try:
            if topic:
                image = self._capture_from_topic(topic)
            
            if image is None:
                return self._format_result(False, message="No image provided or capture failed")

            model = self._load_model('sign_board')
            if not model: return self._format_result(False, message="Model load failed")
            
            results = model(image, verbose=False)
            detections = []
            
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    if conf < conf_threshold: continue
                    
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    detections.append({
                        'label': class_name,
                        'box': [x1, y1, x2, y2],
                        'conf': conf
                    })
            
            # 保存检测结果图片
            extra_info = f"Signs found: {len(detections)}"
            self._save_result_image(image, detections, 'sign_board', extra_info)
            
            return self._format_result(True, {'found': len(detections) > 0, 'detections': detections})
        except Exception as e:
            return self._format_result(False, message=str(e))

    def detect_license_plate(self, image=None, topic=None, conf_threshold=0.5):
        """
        车牌检测与识别
        :param image: OpenCV 图像 (numpy array)
        :param topic: ROS 图像话题名称 (str)，如果提供则优先从话题抓取
        :return: {'found': bool, 'plates': list}
        """
        try:
            if topic:
                image = self._capture_from_topic(topic)
            
            if image is None:
                return self._format_result(False, message="No image provided or capture failed")

            model = self._load_model('license_plate')
            if not model: return self._format_result(False, message="Model load failed")
            
            results = model(image, verbose=False)
            plates = []
            
            for result in results:
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                
                for i, box in enumerate(boxes):
                    if confs[i] < conf_threshold: continue
                    
                    x1, y1, x2, y2 = map(int, box)
                    plate_img = image[y1:y2, x1:x2]
                    
                    plate_text = "Unknown"
                    if OCR_AVAILABLE and plate_img.size > 0:
                        # 调用 ocr_module 识别文字
                        ocr_res = recognize_text(plate_img)
                        if ocr_res['success'] and ocr_res['data']:
                            plate_text = ocr_res['data'][0]
                    
                    plates.append({
                        'text': plate_text,
                        'box': [x1, y1, x2, y2],
                        'conf': float(confs[i])
                    })
            
            # 保存检测结果图片
            plate_texts = [p['text'] for p in plates] if plates else ['None']
            extra_info = f"Plates: {', '.join(plate_texts)}"
            # 将plates转换为detections格式以便画框
            detections = [{'label': p['text'], 'box': p['box'], 'conf': p['conf']} for p in plates]
            self._save_result_image(image, detections, 'license_plate', extra_info)
            
            return self._format_result(True, {'found': len(plates) > 0, 'plates': plates})
        except Exception as e:
            return self._format_result(False, message=str(e))

    def detect_traffic_light(self, image=None, topic=None, conf_threshold=0.5):
        """
        红绿灯检测
        :param image: OpenCV 图像 (numpy array)
        :param topic: ROS 图像话题名称 (str)，如果提供则优先从话题抓取
        :return: {'status': str, 'max_v': float}
        """
        try:
            if topic:
                image = self._capture_from_topic(topic)
            
            if image is None:
                return self._format_result(False, message="No image provided or capture failed")

            model = self._load_model('traffic_light')
            if not model: return self._format_result(False, message="Model load failed")
            
            # 参考 traffic_test.py，使用 imgsz=200 进行推理
            results = model(image, verbose=False, imgsz=200)
            
            best_light = None
            max_conf = 0
            
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    if conf < conf_threshold: continue
                    
                    if conf > max_conf:
                        max_conf = conf
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        # 边界保护
                        h, w = image.shape[:2]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        best_light = image[y1:y2, x1:x2]
            
            if best_light is None:
                return self._format_result(True, {'status': 'none', 'max_v': 0.0})
            
            # 分析颜色 (V通道逻辑)
            status, max_v = self._analyze_traffic_light_color(best_light)
            
            # 统一化输出：颜色和通行状态
            action = "go" if status == "green" else "stop"
            
            # 保存检测结果图片
            extra_info = f"Light: {status}, Action: {action}, V: {max_v:.1f}"
            self._save_result_image(image, [], 'traffic_light', extra_info)
            
            return self._format_result(True, {
                'status': status, 
                'max_v': max_v,
                'action': action
            })
            
        except Exception as e:
            return self._format_result(False, message=str(e))

    def _analyze_traffic_light_color(self, roi_img):
        """
        分析红绿灯颜色 (参考 traffic_test.py 的中心圆 V 值逻辑)
        """
        if roi_img is None or roi_img.size == 0:
            return "unknown", 0.0

        h, w = roi_img.shape[:2]
        width_unit = w // 3
        
        # 分割区域
        r_part = roi_img[:, 0:width_unit]
        y_part = roi_img[:, width_unit:2*width_unit]
        g_part = roi_img[:, 2*width_unit:w]
        
        def get_avg_v_in_circle(img_part):
            h_p, w_p = img_part.shape[:2]
            # 定义中心圆 (取区域最短边 40% 作为半径)
            radius = int(min(h_p, w_p) * 0.4)
            center_x, center_y = w_p // 2, h_p // 2
            
            mask = np.zeros((h_p, w_p), dtype=np.uint8)
            cv2.circle(mask, (center_x, center_y), radius, (255), -1)
            
            hsv = cv2.cvtColor(img_part, cv2.COLOR_BGR2HSV)
            v_channel = hsv[:, :, 2]
            
            # 过滤：只看 V > 50 且在圆内的像素
            v_in_circle = v_channel[mask == 255]
            valid_pixels = v_in_circle[v_in_circle > 50]
            
            if valid_pixels.size == 0:
                return 0.0
            return np.mean(valid_pixels)

        v_r = get_avg_v_in_circle(r_part)
        v_y = get_avg_v_in_circle(y_part)
        v_g = get_avg_v_in_circle(g_part)
        
        scores = {'red': v_r, 'yellow': v_y, 'green': v_g}
        status = max(scores, key=scores.get)
        max_v = scores[status]
        
        # 阈值判断 (参考原脚本 130)
        if max_v < 130:
            return "red", max_v # 默认红灯
            
        return status, max_v

    def detect_ebike(self, image=None, topic=None, conf_threshold=0.5, mode="ebike"):
            """
            电动车检测 (v3)
            逻辑更新:
            1. 区分 Normal, Fallen, Unknown (关键点不清)
            2. ebike模式下: Unknown 算作 Normal
            3. person模式下: 全部算作 Violation
            """
            try:
                if topic:
                    image = self._capture_from_topic(topic)
                
                if image is None:
                    return self._format_result(False, message="No image provided")

                if self.ebike_session is None:
                    return self._format_result(False, message="Ebike ONNX model not loaded")

                import math
                
                # --- 1. 预处理 ---
                input_size = 640
                fallen_angle = 45
                kpt_conf_threshold = 0.3
                iou_threshold = 0.4

                orig_h, orig_w = image.shape[:2]
                r = min(input_size / orig_h, input_size / orig_w)
                new_h, new_w = int(orig_h * r), int(orig_w * r)
                img_resized = cv2.resize(image, (new_w, new_h))
                dh = (input_size - new_h) // 2
                dw = (input_size - new_w) // 2
                img_pad = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
                img_pad[dh:dh+new_h, dw:dw+new_w] = img_resized
                scale = r
                img_input = img_pad[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
                input_tensor = img_input[None]

                # --- 2. 推理 ---
                output = self.ebike_session.run([self.ebike_output_name], {self.ebike_input_name: input_tensor})[0]
                output = output[0]

                # --- 3. 后处理 ---
                bboxes = output[:4]
                obj_conf = output[4]
                kpt1_xy = output[5:7]
                kpt1_conf = output[7]
                kpt2_xy = output[8:10]
                kpt2_conf = output[10]
                
                detections = []
                for i in range(output.shape[1]):
                    conf = obj_conf[i]
                    if conf < conf_threshold: continue
                    
                    # 尺寸过滤
                    x_c, y_c, w, h = bboxes[:, i]
                    if w < 10 or h < 10: continue
                    
                    # 坐标还原
                    x1 = (x_c - w/2 - dw) / scale
                    y1 = (y_c - h/2 - dh) / scale
                    x2 = (x_c + w/2 - dw) / scale
                    y2 = (y_c + h/2 - dh) / scale
                    
                    x1 = max(0, min(x1, orig_w))
                    y1 = max(0, min(y1, orig_h))
                    x2 = max(0, min(x2, orig_w))
                    y2 = max(0, min(y2, orig_h))
                    
                    if (x2 - x1) < 20 or (y2 - y1) < 20: continue

                    # 关键点
                    kpt1_x = (kpt1_xy[0, i] - dw) / scale
                    kpt1_y = (kpt1_xy[1, i] - dh) / scale
                    kpt2_x = (kpt2_xy[0, i] - dw) / scale
                    kpt2_y = (kpt2_xy[1, i] - dh) / scale
                    c1 = kpt1_conf[i]
                    c2 = kpt2_conf[i]
                    
                    # --- 状态判定逻辑 (Updated) ---
                    if mode == "person":
                        status = "violation"
                    else:
                        # ebike 模式: 细分 unknown
                        if c1 < kpt_conf_threshold or c2 < kpt_conf_threshold:
                            status = "unknown"  # 关键点不清楚，标记为未知
                        else:
                            dx = kpt2_x - kpt1_x
                            dy = kpt1_y - kpt2_y
                            angle = math.degrees(math.atan2(abs(dy), abs(dx)))
                            status = "normal" if angle >= fallen_angle else "fallen"
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(conf),
                        'status': status
                    })

                # --- 4. NMS ---
                detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
                keep = []
                
                def iou(box1, box2):
                    x1 = max(box1[0], box2[0])
                    y1 = max(box1[1], box2[1])
                    x2 = min(box1[2], box2[2])
                    y2 = min(box1[3], box2[3])
                    inter = max(0, x2 - x1) * max(0, y2 - y1)
                    union = (box1[2]-box1[0])*(box1[3]-box1[1]) + (box2[2]-box2[0])*(box2[3]-box2[1]) - inter
                    return inter / union if union > 0 else 0

                while detections:
                    best = detections.pop(0)
                    keep.append(best)
                    detections = [d for d in detections if iou(best['bbox'], d['bbox']) < iou_threshold]

                # --- 5. 统计 (核心修改) ---
                total_count = len(keep)
                
                # 原始计数
                count_normal = sum(1 for d in keep if d['status'] == 'normal')
                count_fallen = sum(1 for d in keep if d['status'] == 'fallen')
                count_unknown = sum(1 for d in keep if d['status'] == 'unknown')
                count_violation = sum(1 for d in keep if d['status'] == 'violation')
                
                # 业务逻辑映射
                if mode == "ebike":
                    # Unknown 算作 Normal (因为看不清是否倒伏，假设它是好的)
                    final_normal_count = count_normal + count_unknown
                    final_fallen_count = count_fallen
                    # 只要是车，就算违停
                    illegal_parking_count = final_normal_count + final_fallen_count
                else:
                    # person 模式
                    illegal_parking_count = total_count
                    final_fallen_count = 0
                    final_normal_count = 0 # person模式下不关心这个

                # 构造输出详细列表
                det_out = []
                for d in keep:
                    # 判断单体是否违规
                    is_illegal_flag = True
                    if mode == "ebike":
                        # ebike模式下，unknown/normal/fallen 都是车，都在违停区，所以都是 illegal
                        is_illegal_flag = True 
                    
                    det_out.append({
                        'label': d['status'],  # 这里保留 'unknown' 字符串，方便前端画黄框
                        'is_illegal': is_illegal_flag,
                        'is_fallen': (d['status'] == 'fallen'),
                        'box': d['bbox'],
                        'conf': d['confidence'],
                        'status': d['status']
                    })

                extra_info = f"Tot:{total_count}, Nor:{count_normal}, Fall:{count_fallen}, Unk:{count_unknown}"
                self._save_result_image(image, det_out, 'ebike', extra_info)

                return self._format_result(True, {
                    'total_count': total_count,
                    'illegal_parking_count': illegal_parking_count,
                    'fallen_count': final_fallen_count,
                    'normal': final_normal_count,     # 包含 normal + unknown
                    'unknown_count': count_unknown,   # 单独返回 unknown 以备不时之需
                    'detections': det_out
                })

            except Exception as e:
                import traceback
                traceback.print_exc()
                return self._format_result(False, message=str(e))

# 全局单例
_global_detector = None

def get_detector():
    global _global_detector
    if _global_detector is None:
        _global_detector = UnifiedDetector()
    return _global_detector

# --- 模块级便捷函数 ---

def detect_fire(image=None, topic=None):
    return get_detector().detect_fire(image, topic)

def detect_person(image=None, topic=None):
    return get_detector().detect_person(image, topic)

def detect_rubbish_bin(image=None, topic=None):
    return get_detector().detect_rubbish_bin(image, topic)

def detect_sign_board(image=None, topic=None):
    return get_detector().detect_sign_board(image, topic)

def detect_license_plate(image=None, topic=None):
    return get_detector().detect_license_plate(image, topic)

def detect_traffic_light(image=None, topic=None):
    return get_detector().detect_traffic_light(image, topic)

def detect_ebike(image=None, topic=None, mode="ebike", conf_threshold=0.5):
    return get_detector().detect_ebike(image, topic, conf_threshold=conf_threshold, mode=mode)
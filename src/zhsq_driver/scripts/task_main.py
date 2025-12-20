#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智慧社区巡逻任务主脚本
根据 waypoint.yaml 定义的路径和任务执行巡逻
"""

import rospy
import yaml
import os
import time
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# 导入封装好的模块
from speak_moudle import speak
from goal_module import goto
from detect_module import (
    detect_fire,
    detect_person,
    detect_rubbish_bin,
    detect_sign_board,
    detect_license_plate,
    detect_traffic_light,
    detect_ebike,
    get_detector
)
from ocr_module import recognize_text


class ZHSQPatrolTask:
    def __init__(self):
        rospy.init_node('zhsq_patrol_task', anonymous=True)
        
        # 加载 waypoint 配置
        # 自动检测工作空间路径
        self.workspace_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self.waypoint_file = os.path.join(self.workspace_path, "waypoint.yaml")
        self.waypoints = self.load_waypoints()
        
        # 相机话题
        self.camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")
        self.bridge = CvBridge()
        
        # A区人员统计
        self.area_a_community = 0      # A区社区人员
        self.area_a_non_community = 0  # A区非社区人员
        self.area_a_illegal_ebike = 0
        
        # B区人员统计
        self.area_b_community = 0      # B区社区人员
        self.area_b_non_community = 0  # B区非社区人员
        self.area_a_illegal_ebike = 0
        
        # 相机状态
        self.camera_ready = False
        
        rospy.loginfo("✅ 智慧社区巡逻任务节点已启动")
        rospy.loginfo(f"📷 使用相机话题: {self.camera_topic}")

    def load_waypoints(self):
        """加载 waypoint.yaml 配置文件"""
        if not os.path.exists(self.waypoint_file):
            rospy.logerr(f"❌ waypoint 文件不存在: {self.waypoint_file}")
            return {}
        
        try:
            with open(self.waypoint_file, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            rospy.loginfo(f"✅ 已加载 {len(data)} 个 waypoint")
            return data if data else {}
        except Exception as e:
            rospy.logerr(f"❌ 加载 waypoint 失败: {e}")
            return {}

    def check_camera(self, timeout=10.0):
        """检查相机是否正常工作"""
        rospy.loginfo(f"📷 正在检查相机 ({self.camera_topic})...")
        try:
            msg = rospy.wait_for_message(self.camera_topic, Image, timeout=timeout)
            if msg:
                self.camera_ready = True
                rospy.loginfo("✅ 相机连接正常，图像采集就绪")
                return True
        except rospy.ROSException:
            rospy.logerr(f"❌ 相机超时：无法从 {self.camera_topic} 获取图像")
            self.camera_ready = False
            return False
        except Exception as e:
            rospy.logerr(f"❌ 相机检查失败: {e}")
            self.camera_ready = False
            return False

    def capture_image(self, timeout=5.0):
        """从相机话题采集一帧图像"""
        try:
            msg = rospy.wait_for_message(self.camera_topic, Image, timeout=timeout)
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            rospy.loginfo("📸 图像采集成功")
            return cv_image
        except Exception as e:
            rospy.logerr(f"❌ 图像采集失败: {e}")
            return None

    def system_init(self):
        """系统初始化：检查各模块状态"""
        rospy.loginfo("=" * 50)
        rospy.loginfo("🚀 开始系统初始化...")
        
        # 1. 播报系统启动
        rospy.loginfo("[初始化] 步骤1: 播报系统启动...")
        # speak("系统正在初始化，请稍候")
        rospy.loginfo("[初始化] 步骤1: 播报完成")
        rospy.sleep(0.5)
        
        # 2. 等待 move_base action server 就绪
        rospy.loginfo("[初始化] 步骤2: 等待导航服务就绪...")
        # speak("正在连接导航服务")
        try:
            import actionlib
            from move_base_msgs.msg import MoveBaseAction
            client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
            rospy.loginfo("[初始化] 等待 move_base action server (最多60秒)...")
            if client.wait_for_server(timeout=rospy.Duration(60)):
                rospy.loginfo("[初始化] ✅ move_base 连接成功")
                # speak("导航服务就绪")
            else:
                rospy.logwarn("[初始化] ⚠️ move_base 连接超时，继续执行")
                # speak("警告，导航服务连接超时")
        except Exception as e:
            rospy.logwarn(f"[初始化] ⚠️ 导航服务检查异常: {e}")
        rospy.loginfo("[初始化] 步骤2: 导航服务检查完成")
        
        # 3. 检查相机（可选，不影响任务执行）
        rospy.loginfo("[初始化] 步骤3: 检查相机...")
        try:
            if not self.check_camera():
                # speak("警告，相机连接异常")
                rospy.logwarn("⚠️ 相机异常，但继续执行任务")
            else:
                # speak("相机启动成功")
                rospy.loginfo("✅ 相机启动成功")
        except Exception as e:
            rospy.logwarn(f"⚠️ 相机检查异常: {e}，继续执行")
        rospy.loginfo("[初始化] 步骤3: 相机检查完成")
        
        # 4. 检查 waypoint 配置
        rospy.loginfo("[初始化] 步骤4: 检查航点配置...")
        if not self.waypoints:
            # speak("警告，航点配置为空")
            rospy.logerr("❌ waypoint 配置为空，任务无法执行")
            return False
        else:
            wp_count = len([k for k, v in self.waypoints.items() if v is not None])
            rospy.loginfo(f"✅ 已加载 {wp_count} 个有效航点")
        rospy.loginfo("[初始化] 步骤4: 航点检查完成")
        
        # 5. 预加载检测模型（可选，加快首次检测速度）
        rospy.loginfo("[初始化] 步骤5: 预加载检测模型...")
        try:
            detector = get_detector()
            rospy.loginfo("✅ 检测模块就绪")
        except Exception as e:
            rospy.logwarn(f"⚠️ 检测模块加载警告: {e}")
        rospy.loginfo("[初始化] 步骤5: 模型加载完成")
        
        # 6. 初始化完成
        rospy.loginfo("[初始化] 步骤6: 播报初始化完成...")
        # speak("系统初始化完成")
        rospy.loginfo("✅ 系统初始化完成")
        rospy.loginfo("=" * 50)
        return True

    def get_waypoint(self, name):
        """获取指定名称的 waypoint 坐标"""
        wp = self.waypoints.get(name)
        if wp is None:
            rospy.logwarn(f"⚠️ waypoint '{name}' 未定义或为空")
            return None
        return wp

    def navigate_to(self, waypoint_name, stop_time=1.5):
        """导航到指定 waypoint
        :param waypoint_name: 航点名称
        :param stop_time: 到达后停顿时间（秒），默认1.5秒
        :return: True 如果到达目标点，False 如果导航失败
        """
        wp = self.get_waypoint(waypoint_name)
        if wp is None:
            rospy.logwarn(f"⚠️ 跳过未定义的 waypoint: {waypoint_name}")
            return False
        
        x = wp.get('x', 0)
        y = wp.get('y', 0)
        yaw = wp.get('yaw', 0)
        
        rospy.loginfo(f"🚗 正在前往 {waypoint_name}: x={x:.3f}, y={y:.3f}, yaw={yaw:.3f}")
        
        result = goto(x, y, yaw)
        
        if result.get('success'):
            rospy.loginfo(f"✅ 已到达 {waypoint_name}")
            # 到达后停顿让相机稳定
            rospy.loginfo(f"⏸️ 停顿 {stop_time} 秒...")
            rospy.sleep(stop_time)
            return True
        else:
            rospy.logwarn(f"❌ 导航失败: {result.get('message')}，跳过此点任务")
            # speak("导航失败，跳过当前任务")
            return False

    # ==================== 检测任务函数 ====================

    def task_traffic_light_green(self, max_retry=30):
        """
        红绿灯识别 - 绿灯通行
        等待绿灯后播报"前方绿灯，请通行"，然后继续下一个导航点
        :param max_retry: 最大重试次数，防止无限等待
        """
        rospy.loginfo("🚦 执行红绿灯识别（绿灯通行）...")
        
        for retry in range(max_retry):
            result = detect_traffic_light(topic=self.camera_topic)
            
            if result['success']:
                status = result['data'].get('status', 'unknown')
                rospy.loginfo(f"🚦 红绿灯状态: {status} (尝试 {retry+1}/{max_retry})")
                
                if status == 'green':
                    speak("前方绿灯，请通行")
                    rospy.loginfo("前方绿灯，请通行")
                    return  # 绿灯，退出函数继续下一个导航点
                else:
                    # 非绿灯，等待后重新检测
                    rospy.loginfo(f"当前灯为{status}，等待绿灯...")
                    rospy.sleep(3)
            else:
                rospy.logwarn(f"红绿灯识别失败: {result['message']}，重试...")
                rospy.sleep(2)
        
        # 超过最大重试次数，强制继续
        rospy.logwarn(f"⚠️ 红绿灯等待超时（{max_retry}次），强制继续")

    def task_traffic_light_red(self, max_retry=30):
        """
        红绿灯识别 - 红灯停车
        检测到红灯播报"前方红灯，请停车等待"，等待绿灯后继续
        :param max_retry: 最大重试次数，防止无限等待
        """
        rospy.loginfo("🚦 执行红绿灯识别（红灯停车）...")
        
        for retry in range(max_retry):
            result = detect_traffic_light(topic=self.camera_topic)
            
            if result['success']:
                status = result['data'].get('status', 'unknown')
                rospy.loginfo(f"🚦 红绿灯状态: {status} (尝试 {retry+1}/{max_retry})")
                
                if status == 'green':
                    # speak("前方绿灯，请通行")
                    rospy.loginfo("前方绿灯，请通行")
                    return  # 绿灯，退出函数继续下一个导航点
                elif status == 'red':
                    if retry == 0:  # 只在第一次检测到红灯时播报
                        # speak("前方红灯，请停车等待")
                        rospy.loginfo("前方红灯，请停车等待")
                    rospy.sleep(3)
                else:
                    # 黄灯或未知，等待
                    rospy.loginfo(f"当前灯为{status}，等待...")
                    rospy.sleep(2)
            else:
                rospy.logwarn(f"红绿灯识别失败: {result['message']}，重试...")
                rospy.sleep(2)
        
        # 超过最大重试次数，强制继续
        rospy.logwarn(f"⚠️ 红绿灯等待超时（{max_retry}次），强制继续")

    def task_person_and_ebike(self, area='A', direction=1, is_last=False):
        """
        人偶+违停电动车识别
        :param area: 区域 'A' 或 'B'
        :param direction: 方向 1, 2, 3
        :param is_last: 是否是该区域最后一个检测点
        """
        rospy.loginfo(f"👥 执行{area}区人偶+违停电动车识别（方向{direction}）...")
        
        # 人员检测 - person.pt 模型类别: Resident(社区), Outsider(非社区)
        person_result = detect_person(topic=self.camera_topic)
        community_count = 0
        non_community_count = 0
        
        if person_result['success']:
            community_count = person_result['data'].get('community_count', 0)
            non_community_count = person_result['data'].get('non_community_count', 0)
            rospy.loginfo(f"👥 检测到社区人员(Resident): {community_count}, 非社区人员(Outsider): {non_community_count}")
        else:
            rospy.logwarn(f"人员检测失败: {person_result['message']}")
        
        # 违停电动车检测 (暂无模型，接口预留)
        # TODO: 等电动车模型训练好后启用
        illegal_parking_count = 0
        ebike_result = detect_ebike(topic=self.camera_topic, conf_threshold=0.7, mode="person")

        if ebike_result['success']:
            illegal_parking_count = ebike_result['data'].get('illegal_parking_count', 0)
            rospy.loginfo(f"🛵 检测到违停电动车: {illegal_parking_count}")
        else:
            rospy.logwarn(f"电动车检测失败: {ebike_result['message']}")
        
        if illegal_parking_count > 0:
            rospy.loginfo(f"前方发现违停电动车{illegal_parking_count}辆")
        
        # 累加到区域统计
        if area == 'A':
            self.area_a_community += community_count
            self.area_a_non_community += non_community_count
            self.area_a_illegal_ebike += illegal_parking_count
            
            # A区最后一个方向，只打日志不播报
            if is_last:
                rospy.loginfo(f"📊 A街统计：社区人员{self.area_a_community}个，非社区人员{self.area_a_non_community}个")
                
        elif area == 'B':
            self.area_b_community += community_count
            self.area_b_non_community += non_community_count
            self.area_b_illegal_ebike += illegal_parking_count
            
            # B区最后一个方向，统一播报汇总
            if is_last:
                rospy.loginfo(f"📊 B街统计：社区人员{self.area_b_community}个，非社区人员{self.area_b_non_community}个")
                
                # 计算总人数（社区人员总数）
                total_community = self.area_a_community + self.area_b_community
                
                # 构建播报内容
                report = f"社区内共有{total_community}人，其中A街人数{self.area_a_community}人，B街人数{self.area_b_community}人"
                
                # 非社区人员信息
                if self.area_a_non_community > 0 and self.area_b_non_community > 0:
                    report += f"，发现{self.area_a_non_community}名非社区人员在A街，{self.area_b_non_community}名非社区人员在B街"
                elif self.area_a_non_community > 0:
                    report += f"，发现{self.area_a_non_community}名非社区人员在A街"
                elif self.area_b_non_community > 0:
                    report += f"，发现{self.area_b_non_community}名非社区人员在B街"
                
                # 图片已保存只在最后说一次
                report += "，图片已保存"
                
                speak(report)
    def task_sign_board(self):
        """
        禁止通行标志识别
        识别到禁止通行标志则播报"前方禁止通行"
        """
        rospy.loginfo("🚫 执行禁止通行标志识别...")
        result = detect_sign_board(topic=self.camera_topic)
        
        if result['success']:
            found = result['data'].get('found', False)
            detections = result['data'].get('detections', [])
            
            for det in detections:
                label = det.get('label', '')
                if '禁止' in label or 'stop' in label.lower():
                    speak("前方是禁止直行指示牌。")
                    break
        else:
            rospy.logwarn(f"标志识别失败: {result['message']}")

    def task_building_fire(self, building_number):
        """
        楼宇火灾识别+OCR识别楼宇名称
        :param building_number: 楼宇编号 1, 2, 3
        """
        rospy.loginfo(f"🔥 执行楼宇{building_number}火灾识别...")
        result = detect_fire(topic=self.camera_topic)
        
        if result['success']:
            fire_count = result['data'].get('count', 0)
            building_name = result['data'].get('building_name', '未知')
            
            # 播报楼宇名称
            rospy.loginfo(f"前方楼宇名称为{building_name}")
            
            # 如果检测到火灾
            if fire_count > 0:
                speak(f"{building_name}发现火灾隐患{fire_count}个。")
        else:
            rospy.loginfo(f"未检测到火灾隐患{result['message']}")
            # rospy.logwarn(f"火灾识别失败: {result['message']}")

    def task_license_plate(self, plate_number):
        """
        车牌识别
        :param plate_number: 车牌识别点编号 1, 2, 3
        """
        rospy.loginfo(f"🚗 执行车牌识别{plate_number}...")
        result = detect_license_plate(topic=self.camera_topic)
        
        if result['success']:
            found = result['data'].get('found', False)
            plates = result['data'].get('plates', [])
            
            if found and plates:
                plate_text = plates[0].get('text', '未知')
                speak(f"{plate_number}号停车场车牌号为{plate_text}")
            else:
                rospy.loginfo("未检测到车牌")
        else:
            rospy.logwarn(f"车牌识别失败: {result['message']}")

    def task_rubbish_bin(self):
        """
        垃圾桶识别
        播报识别到的垃圾桶种类及开闭情况
        格式：(可回收/其他/有害/厨余)垃圾桶状态为(打开/关闭)，垃圾桶里的垃圾为XX，投放(正确/错误)
        """
        rospy.loginfo("🗑️ 执行垃圾桶识别...")
        result = detect_rubbish_bin(topic=self.camera_topic)
        
        # 英文标签到中文的映射
        bin_type_map = {
            'recyclable': '可回收',
            'food': '厨余',
            'residual': '其他',
            'hazardous': '有害'
        }
        
        if result['success']:
            count = result['data'].get('count', 0)
            detections = result['data'].get('detections', [])
            
            if count > 0:
                # 构建播报内容
                report_parts = []
                for det in detections:
                    label = det.get('label', '未知')  # 如 recyclable_open, food_close 等
                    
                    # 解析标签：格式为 type_status (如 recyclable_open)
                    bin_type_cn = '未知'
                    status_cn = '未知'
                    
                    label_lower = label.lower()
                    # 解析垃圾桶类型
                    for en_type, cn_type in bin_type_map.items():
                        if en_type in label_lower:
                            bin_type_cn = cn_type
                            break
                    
                    # 解析开闭状态
                    if 'open' in label_lower:
                        status_cn = '打开'
                    elif 'close' in label_lower:
                        status_cn = '关闭'
                    
                    # 构建单个垃圾桶的播报
                    part = f"{bin_type_cn}垃圾桶状态为{status_cn}"
                    
                    # TODO: 垃圾类型识别接口预留
                    # garbage_type = det.get('garbage_type', None)  # 垃圾类型
                    # is_correct = det.get('is_correct', None)  # 投放是否正确
                    # if garbage_type and is_correct is not None:
                    #     correct_str = "正确" if is_correct else "错误"
                    #     part += f"，垃圾桶里的垃圾为{garbage_type}，投放{correct_str}"
                    
                    report_parts.append(part)
                
                report = "，".join(report_parts)
                speak(report)
            else:
                rospy.loginfo("未检测到垃圾桶")
        else:
            rospy.logwarn(f"垃圾桶识别失败
            else:
                rospy.loginfo("未检测到垃圾桶")
        else:
            rospy.logwarn(f"垃圾桶识别失败: {result['message']}")

    def task_ebike_area(self):
            """
            电动车识别区域: {result['message']}")

    def task_ebike_area(self):
            """
            else:
                rospy.loginfo("未检测到垃圾桶")
        else:
            rospy.logwarn(f"垃圾桶识别失败: {result['message']}")

    def task_ebike_area(self):
            """
            电动车识别区域
            电动车识别区域
            功能：检测停放区状态，并汇总播报 A区违停 + B区违停 + 停放区状态
            """
            rospy.loginfo("🛵 执行电动车区域识别及全场汇总...")
            
            # 使用 ebike 模式：区分 normal/fallen
            result = detect_ebike(topic=self.camera_topic, mode="ebike")
            
            if result['success']:
                data = result['data']
                # 获取当前停放区的数据
                current_fallen = data.get('fallen_count', 0)
                current_normal = data.get('normal', 0) # 包含 unknown
                current_total = data.get('total_count', 0)
                
                rospy.loginfo(f"🛵 停放区检测结果: 总数{current_total}, 正常{current_normal}, 倒伏{current_fallen}")
                
                # --- 核心：构建汇总播报 ---
                
                # 1. 之前累计的违停数据 (A区和B区)
                count_a = self.area_a_illegal_ebike
                count_b = self.area_b_illegal_ebike
                
                # 2. 组合文案
                # 例如："A街区有2辆电动车违停，B街区有1辆电动车违停，停车区内电动车正常5辆，倒伏0辆。"
                msg = (f"A街区有{count_a}辆电动车违停，"
                    f"B街区有{count_b}辆电动车违停，"
                    f"停车区内电动车正常{current_normal}辆，倒伏{current_fallen}辆。")
                
                rospy.loginfo(f"🔊 最终播报: {msg}")
                speak(msg)
                
            else:
                rospy.logwarn(f"电动车检测失败: {result['message']}")
                # 即使当前检测失败，也可以选择播报之前的统计，或者报错
                speak("电动车检测系统异常，无法获取停放区数据。")

    # ==================== 主任务流程 ============
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [3/20] 前往转弯点1")
        self.navigate_to('waypoint3', sto================

    def run(self):
        """执行完整巡逻任务"""
        # ========== 系统初始化 ==========
        if not self.system_init():
            rospy.logerr("❌ 系统初始化失败，任务终止")
            return
        
        rospy.loginfo("系统初始化完成")
        rospy.sleep(1)
        
        # speak("开始任务")
        rospy.loginfo("开始任务")

        rospy.sleep(1)
        
        # ========== waypoint1: 红绿灯识别1 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [1/20] 前往红绿灯识别点1")
        if self.navigate_to('waypoint1'):
            self.task_traffic_light_green()
        
        # ========== waypoint2: A区人偶+违停电动车识别（方向1）==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [2/20] 前往A区人偶识别点（方向1）")
        if self.navigate_to('waypoint2'):
            self.task_person_and_ebike(area='A', direction=1, is_last=False)
        
        # ========== waypoint3: 转弯点1 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [3/20] 前往转弯点1")
        self.navigate_to('waypoint3', stop_time=0.5)  # 转弯点停顿短一些
        
        # ========== waypoint4: A区人偶+违停电动车识别（方向2）==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [4/20] 前往A区人偶识别点（方向2）")
        if self.navigate_to('waypoint4'):
            self.task_person_and_ebike(ar="personea='A', direction=2, is_last=False)
        
        # ========== waypoint5: 禁止通行标志识别（转弯点2）==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [5/20] 前往禁止通行标志识别点")
        if self.navigate_to('waypoint5'):
            self.task_sign_board()
        
        # ========== waypoint6: A区人偶+违停电动车识别（方向3，最后一个）==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [6/20] 前往A区人偶识别点（方向3）")
        if self.navigate_to('waypoint6'):
            self.task_person_and_ebike(area='A', direction=3, is_last=True)
        
        # ========== waypoint7: B区人偶+违停电动车识别（方向1）==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [7/20] 前往B区人偶识别点（方向1）")
        if self.navigate_to('waypoint7'):
            self.task_person_and_ebike(area='B', direction=1, is_last=False)
        
        # ========== waypoint8: 楼宇1火灾识别（转弯点3）==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [8/20] 前往楼宇1火灾识别点")
        if self.navigate_to('waypoint8'):
            self.task_building_fire(building_number=1)
        
        # ========== waypoint9: B区人偶+违停电动车识别（方向2，最后一个）==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [9/20] 前往B区人偶识别点（方向2）")
        if self.navigate_to('waypoint9'):
            self.task_person_and_ebike(area='B', direction=2, is_last=True)
        
        # ========== waypoint10: 楼宇2火灾识别 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [10/20] 前往楼宇2火灾识别点")
        if self.navigate_to('waypoint10'):
            self.task_building_fire(building_number=2)
        
        # ========== waypoint11: 红绿灯识别2 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [11/20] 前往红绿灯识别点2")
        if self.navigate_to('waypoint11'):
            self.task_traffic_light_red()
        
        # ========== waypoint12: 转弯点4 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [12/20] 前往转弯点4")
        self.navigate_to('waypoint12', stop_time=0.5)
        
        # ========== waypoint13: 车牌识别1 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [13/20] 前往车牌识别点1")
        if self.navigate_to('waypoint13'):
            self.task_license_plate(plate_number=1)
        
        # ========== waypoint14: 车牌识别2 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [14/20] 前往车牌识别点2")
        if self.navigate_to('waypoint14'):
            self.task_license_plate(plate_number=2)
        
        # ========== waypoint15: 垃圾桶识别 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [15/20] 前往垃圾桶识别点")
        if self.navigate_to('waypoint15'):
            self.task_rubbish_bin()
        
        # ========== waypoint16: 车牌识别3 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [16/20] 前往车牌识别点3")
        if self.navigate_to('waypoint16'):
            self.task_license_plate(plate_number=3)
        
        # ========== waypoint17: 楼宇3火灾识别 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [17/20] 前往楼宇3火灾识别点")
        if self.navigate_to('waypoint17'):
            self.task_building_fire(building_number=3)
        
        # ========== waypoint18: 电动车识别 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [18/20] 前往电动车识别区")
        if self.navigate_to('waypoint18'):
            self.task_ebike_area()
        
        # ========== waypoint19: 转弯点5 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [19/20] 前往转弯点5")
        self.navigate_to('waypoint19', stop_time=0.5)
        
        # ========== waypoint20: 起始点（倒车入库）==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("▶ [20/20] 返回起始点")
        self.navigate_to('waypoint20')
        
        # ========== 任务完成 ==========
        rospy.loginfo("=" * 50)
        rospy.loginfo("✅ 巡逻任务完成！")


def main():
    try:
        task = ZHSQPatrolTask()
        task.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("任务被中断")
    except Exception as e:
        rospy.logerr(f"任务执行出错: {e}")


if __name__ == '__main__':
    main()

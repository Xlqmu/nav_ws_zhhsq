#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import time
from speak_moudle import speak
from goal_module import goto
from detect_module import detect_fire, detect_person, detect_traffic_light

def main():
    rospy.init_node('zhsq_main_node', anonymous=True)
    rospy.loginfo("ZHSQ Main Node Started")

    # 获取相机话题参数
    camera_topic = rospy.get_param("~camera_topic", "/camera/color/image_raw")
    rospy.loginfo(f"Using camera topic: {camera_topic}")

    # 示例流程
    speak("系统启动，开始巡逻")

    # 1. 前往第一个点
    # goto(1.0, 2.0, 0.0)
    
    # 2. 检测
    # result = detect_fire(camera_topic) 
    
    rospy.spin()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass

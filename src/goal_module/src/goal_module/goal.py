#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import actionlib
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import Quaternion
from tf.transformations import quaternion_from_euler

# GoalStatus 状态码说明
STATUS_TEXT = {
    GoalStatus.PENDING: "等待中",
    GoalStatus.ACTIVE: "正在执行",
    GoalStatus.PREEMPTED: "被抢占",
    GoalStatus.SUCCEEDED: "成功到达",
    GoalStatus.ABORTED: "被中止",
    GoalStatus.REJECTED: "被拒绝",
    GoalStatus.PREEMPTING: "正在抢占",
    GoalStatus.RECALLING: "正在召回",
    GoalStatus.RECALLED: "已召回",
    GoalStatus.LOST: "丢失"
}

class NavigationClient:
    def __init__(self):
        self.client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        print("[goal_module] 正在等待 move_base action server...")
        # 等待服务器启动，设置超时时间防止死锁
        if not self.client.wait_for_server(timeout=rospy.Duration(30)):
            rospy.logerr("[goal_module] move_base action server 连接超时!")
            self.server_available = False
        else:
            print("[goal_module] ✅ move_base action server 已连接")
            self.server_available = True
        
        self.current_status = GoalStatus.PENDING
        self.last_feedback_time = None

    def _feedback_callback(self, feedback):
        """导航过程中的反馈回调"""
        self.last_feedback_time = rospy.Time.now()
        # 可以在这里获取当前位置等信息
        # feedback.base_position.pose.position.x/y

    def send_goal(self, x, y, theta=0.0, frame_id="map", timeout=120.0):
        """
        发送导航目标点并等待结果
        :param x: 目标点 x 坐标
        :param y: 目标点 y 坐标
        :param theta: 目标点朝向 (弧度)
        :param frame_id: 参考坐标系，默认为 map
        :param timeout: 导航超时时间（秒），默认120秒
        :return: 字典 {'success': bool, 'message': str, 'status': int}
        """
        if not self.server_available:
            return {"success": False, "message": "move_base server not connected", "status": -1}

        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = frame_id
        goal.target_pose.header.stamp = rospy.Time.now()

        goal.target_pose.pose.position.x = x
        goal.target_pose.pose.position.y = y
        
        # 将欧拉角转换为四元数
        q = quaternion_from_euler(0, 0, theta)
        goal.target_pose.pose.orientation = Quaternion(*q)

        rospy.loginfo(f"[goal_module] 🎯 发送目标: x={x:.3f}, y={y:.3f}, yaw={theta:.3f}")
        
        # 发送目标并设置反馈回调
        self.client.send_goal(goal, feedback_cb=self._feedback_callback)
        
        # 等待结果，带超时
        start_time = rospy.Time.now()
        rate = rospy.Rate(10)  # 10Hz 检查状态
        
        while not rospy.is_shutdown():
            # 检查是否超时
            elapsed = (rospy.Time.now() - start_time).to_sec()
            if elapsed > timeout:
                self.client.cancel_goal()
                rospy.logwarn(f"[goal_module] ⏰ 导航超时 ({timeout}秒)")
                return {"success": False, "message": f"Navigation timeout after {timeout}s", "status": GoalStatus.ABORTED}
            
            # 获取当前状态
            state = self.client.get_state()
            
            # 判断是否结束
            if state == GoalStatus.SUCCEEDED:
                rospy.loginfo("[goal_module] ✅ 成功到达目标点")
                return {"success": True, "message": "Goal reached", "status": state}
            
            elif state == GoalStatus.ABORTED:
                rospy.logwarn("[goal_module] ❌ 导航被中止（可能路径规划失败）")
                return {"success": False, "message": "Navigation aborted - path planning failed", "status": state}
            
            elif state == GoalStatus.REJECTED:
                rospy.logwarn("[goal_module] ❌ 目标被拒绝")
                return {"success": False, "message": "Goal rejected", "status": state}
            
            elif state == GoalStatus.PREEMPTED:
                rospy.logwarn("[goal_module] ⚠️ 导航被抢占")
                return {"success": False, "message": "Navigation preempted", "status": state}
            
            elif state in [GoalStatus.RECALLED, GoalStatus.LOST]:
                rospy.logwarn(f"[goal_module] ❌ 导航异常: {STATUS_TEXT.get(state, state)}")
                return {"success": False, "message": f"Navigation failed: {STATUS_TEXT.get(state, state)}", "status": state}
            
            # 每10秒打印一次进度
            if int(elapsed) % 10 == 0 and int(elapsed) > 0:
                rospy.loginfo(f"[goal_module] ⏳ 导航中... ({int(elapsed)}秒)")
            
            rate.sleep()
        
        # ROS 关闭
        return {"success": False, "message": "ROS shutdown", "status": -1}

    def cancel(self):
        """取消当前导航"""
        if self.server_available:
            self.client.cancel_all_goals()
            rospy.loginfo("[goal_module] 已取消所有导航目标")

# 全局单例
_global_nav = None

def get_nav_instance():
    global _global_nav
    if _global_nav is None:
        _global_nav = NavigationClient()
    return _global_nav

def goto(x, y, theta=0.0, timeout=120.0):
    """
    模块级便捷函数: 前往指定坐标
    :param x: 目标点 x 坐标
    :param y: 目标点 y 坐标  
    :param theta: 目标点朝向 (弧度)
    :param timeout: 导航超时时间（秒），默认120秒
    :return: 字典 {'success': bool, 'message': str, 'status': int}
    """
    try:
        nav = get_nav_instance()
        return nav.send_goal(x, y, theta, timeout=timeout)
    except Exception as e:
        return {"success": False, "message": f"Exception: {e}", "status": -1}

def cancel_navigation():
    """取消当前导航"""
    try:
        nav = get_nav_instance()
        nav.cancel()
    except Exception as e:
        rospy.logwarn(f"取消导航失败: {e}")

if __name__ == "__main__":
    rospy.init_node('navigation_module_test')
    # 测试代码
    result = goto(0.0, 0.0, 0.0)
    print(f"导航结果: {result}")

#!/usr/bin/env python3
import rospy
import math
from geometry_msgs.msg import PoseStamped, Quaternion
from quadrotor_msgs.msg import PositionCommand

pub = None

def yaw_to_quaternion(yaw):
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q

def position_cmd_cb(msg: PositionCommand):
    pose = PoseStamped()

    # PX4는 stamp 매우 중요
    pose.header.stamp = rospy.Time.now()

    # ⚠️ local_position frame과 맞추기
    # 보통: "map" or "world"
    pose.header.frame_id = "map"

    pose.pose.position.x = msg.position.x
    pose.pose.position.y = msg.position.y
    pose.pose.position.z = msg.position.z

    pose.pose.orientation = yaw_to_quaternion(msg.yaw)

    pub.publish(pose)

def main():
    global pub
    rospy.init_node("position_cmd_to_mavros")

    pub = rospy.Publisher(
        "/mavros/setpoint_position/local",
        PoseStamped,
        queue_size=1
    )

    rospy.Subscriber(
        "/drone0/position_cmd",
        PositionCommand,
        position_cmd_cb,
        queue_size=1
    )

    rospy.loginfo("Bridging PositionCommand → MAVROS setpoint_position/local")
    rospy.spin()

if __name__ == "__main__":
    main()

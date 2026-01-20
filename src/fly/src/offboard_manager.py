#!/usr/bin/env python3
import rospy
from mavros_msgs.srv import SetMode, CommandBool

def main():
    rospy.init_node("offboard_manager")

    rospy.loginfo("Waiting for MAVROS services...")
    rospy.wait_for_service("/mavros/set_mode")
    rospy.wait_for_service("/mavros/cmd/arming")

    set_mode_srv = rospy.ServiceProxy("/mavros/set_mode", SetMode)
    arm_srv      = rospy.ServiceProxy("/mavros/cmd/arming", CommandBool)

    # 🔴 중요: setpoint가 이미 publish 중이어야 함
    rospy.sleep(2.0)

    rospy.loginfo("Setting OFFBOARD mode")
    set_mode_srv(custom_mode="OFFBOARD")
    rospy.sleep(0.2)

    rospy.loginfo("Arming")
    arm_srv(True)

    rospy.loginfo("OFFBOARD + ARM done")

    rospy.spin()

if __name__ == "__main__":
    main()

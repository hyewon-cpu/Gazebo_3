#!/usr/bin/env python3
import rospy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Odometry 

class ToTargetOdom:
    def __init__(self):
        rospy.init_node("personodom")

        self.target_name = rospy.get_param("~target_name", "actor_walking")
        self.frame_id = rospy.get_param("~frame_id", "world")

        self.pub = rospy.Publisher(
            "/person_odom",
            Odometry,
            queue_size=10
        )

        rospy.Subscriber(
            "/gazebo/model_states",
            ModelStates,
            self.cb,
            queue_size=10
        )

        rospy.loginfo(
            "[personodom] tracking target: %s",
            self.target_name
        )

    def cb(self, msg: ModelStates):
        try:
            idx = msg.name.index(self.target_name)
        except ValueError:
            rospy.logwarn_throttle(
                2.0,
                "[personodom]] target '%s' not found",
                self.target_name
            )
            return

        odom = Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = self.frame_id
        odom.pose.pose = msg.pose[idx]
        odom.twist.twist = msg.twist[idx]

        self.pub.publish(odom)

if __name__ == "__main__":
    ToTargetOdom()
    rospy.spin()

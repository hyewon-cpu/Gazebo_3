#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np

def main():
    rospy.init_node("depthfree_node")

    pub = rospy.Publisher(
        "depthfree",   
        Image,
        queue_size=1
    )

    bridge = CvBridge()

    #uav simulator -> local sensing -> params -> camera.yaml
    width  = 640
    height = 480
    
    rate = rospy.Rate(30)  # 10 Hz

    rospy.loginfo("Publishing obstacle-free depth")

    while not rospy.is_shutdown():
        free_depth = np.zeros(
            (height, width), dtype=np.float32)

        msg = bridge.cv2_to_imgmsg(
            free_depth, encoding="32FC1")

        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "map"  

        pub.publish(msg)
        rate.sleep()

if __name__ == "__main__":
    main()

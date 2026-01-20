#!/usr/bin/env python3

import rospy
import cv2
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from cv_bridge import CvBridge
from pathlib import Path
import os
import sys
from rostopic import get_topic_type

from sensor_msgs.msg import Image, CompressedImage
from object_detection_msgs.msg import BoundingBox, BoundingBoxes


# add yolov5 submodule to path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / "yolov8"
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
if str(ROOT.parents[0] / "YOLOv8TensorRT") not in sys.path:
    sys.path.append(str(ROOT.parents[0] / "YOLOv8TensorRT"))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative path

WEIGHTS = ROOT / 'weights'
os.makedirs(WEIGHTS, exist_ok = True)

# import from yolov8 submodules
import logging
#from yolov8.ultralytics.nn.autobackend import AutoBackend
#from yolov8.ultralytics.yolo.data.dataloaders.stream_loaders import LoadImages, LoadStreams
#from yolov8.ultralytics.yolo.data.utils import IMG_FORMATS, VID_FORMATS
#from yolov8.ultralytics.yolo.utils import DEFAULT_CFG, LOGGER, SETTINGS, callbacks, colorstr, ops
from yolov8.ultralytics.yolo.utils.checks import check_file, check_imgsz, check_imshow, print_args, check_requirements
#from yolov8.ultralytics.yolo.utils.files import increment_path
#from yolov8.ultralytics.yolo.utils.torch_utils import select_device, letterbox # letterbox from yolov5/augmentation
from yolov8.ultralytics.yolo.utils.ops import Profile, non_max_suppression, scale_boxes, process_mask, process_mask_native
from yolov8.ultralytics.yolo.utils.plotting import Annotator, colors, save_one_box

# import from YOLOv8-TensorRT
from YOLOv8TensorRT.models import TRTModule

from YOLOv8TensorRT.config import CLASSES_DET, COLORS
from YOLOv8TensorRT.models.torch_utils import det_postprocess
from YOLOv8TensorRT.models.utils import blob, letterbox, path_to_list

@torch.no_grad()
class Yolov8Detector:
    def __init__(self):

        ## YOLO track configs
        self.imgsz=(rospy.get_param("~inference_size_h"), rospy.get_param("~inference_size_w"))  # inference size (height, width)
        self.classes=rospy.get_param("~classes", 0)  # filter by class: --class 0, or --class 0 2 3
        self.augment=False,  # augmented inference
        self.line_thickness=rospy.get_param("~line_thickness")  # bounding box thickness (pixels)
        
        self.device = "cuda:0"
        
        engine = WEIGHTS /  rospy.get_param("~weights")
        
        print("Loading TensorRT engine : {}".format(rospy.get_param("~weights")))
        self.Engine = TRTModule(engine, "cuda:0")
        self.H, self.W= self.Engine.inp_info[0].shape[-2:]
        # set desired output names order
        self.Engine.set_desired(['num_dets', 'bboxes', 'scores', 'labels'])
        
        print("Done!")
        ## hj manual configs
        self.view_image = rospy.get_param("~view_image")
        self.reversed_img = rospy.get_param("~reversed_img")
        
        # Warmup
        
        # Initialize subscriber to Image/CompressedImage topic
        input_image_type, input_image_topic, _ = get_topic_type(rospy.get_param("~input_image_topic"), blocking = True)
        self.compressed_input = input_image_type == "sensor_msgs/CompressedImage"

        if self.compressed_input:
            self.image_sub = rospy.Subscriber(
                input_image_topic, CompressedImage, self.callback, queue_size=1
            )
        else:
            self.image_sub = rospy.Subscriber(
                input_image_topic, Image, self.callback, queue_size=1
            )

        # Initialize prediction publisher
        self.pred_pub = rospy.Publisher(
            rospy.get_param("~output_topic"), BoundingBoxes, queue_size=10
        )
        # Initialize image publisher
        self.publish_image = rospy.get_param("~publish_image")
        if self.publish_image:
            self.image_pub = rospy.Publisher(
                rospy.get_param("~output_image_topic"), Image, queue_size=10
            )
        
        # Initialize CV_Bridge
        self.bridge = CvBridge()
        
        

    def callback(self, data):
        """adapted from yolov5/detect.py"""
        # hj time check
        profilers = (
                Profile(),
                Profile(),
                Profile(),
            )

        # print(data.header)
        if self.compressed_input:
            im = self.bridge.compressed_imgmsg_to_cv2(data, desired_encoding="bgr8")
        else:
            im = self.bridge.imgmsg_to_cv2(data, desired_encoding="bgr8")
        
        with profilers[0]:
            im, im0, ratio, dwdh = self.preprocess(im)
        # print(im.shape)
        # print(img0.shape)
        # print(img.shape)

        with profilers[1]:
            pred = self.Engine(im)
        with profilers[2]:
            bboxes, scores, labels = det_postprocess(pred)
        
        # print(pred)

        ### To-do move pred to CPU and fill BoundingBox messages
        
        # Process predictions 
        bounding_boxes = BoundingBoxes()
        bounding_boxes.header = data.header
        bounding_boxes.image_header = data.header
        
        annotator = Annotator(im0, line_width=self.line_thickness, example=str(CLASSES_DET))
        
        exist_human = False

        if bboxes.numel() != 0:
            # rescale bbox 
            bboxes -= dwdh
            bboxes /= ratio

            # Write results
            for (xyxy, score, lab) in zip(bboxes, scores, labels):
                bounding_box = BoundingBox()
                c = int(lab)
                if CLASSES_DET[c] != "person": continue
                exist_human = True

                # Fill in bounding box message
                bounding_box.Class = CLASSES_DET[c]
                bounding_box.probability = score 
                bounding_box.xmin = int(xyxy[0])
                bounding_box.ymin = int(xyxy[1])
                bounding_box.xmax = int(xyxy[2])
                bounding_box.ymax = int(xyxy[3])
                
                # print(bounding_box)

                bounding_boxes.bounding_boxes.append(bounding_box)

                # Annotate the image
                if self.publish_image or self.view_image:  # Add bbox to image
                      # integer class
                    label = f"{CLASSES_DET[c]} {score:.2f}"
                    annotator.box_label(xyxy, label, color=colors(c, True))       
                
                ### POPULATE THE DETECTION MESSAGE HERE

            # Stream results
            im0 = annotator.result()

            bounding_boxes.header.stamp = rospy.Time.now()
        
            if exist_human:
                self.pred_pub.publish(bounding_boxes)

        # Publish & visualize images
        if self.view_image:
            cv2.imshow(str(0), im0)
            cv2.waitKey(1)  # 1 millisecond
        if self.publish_image:
            self.image_pub.publish(self.bridge.cv2_to_imgmsg(im0, "bgr8"))

        print("preprocess : {:.2f}ms / inference : {:.2f}ms / postprocess : {:.2f}ms".format( profilers[0].dt * 1e3,
                        profilers[1].dt * 1e3, profilers[2].dt * 1e3 ))
        

    def preprocess(self, bgr):
        """
        Adapted from yolov5/utils/datasets.py LoadStreams class
        """
        if self.reversed_img:
            ## rotate 180' since the realsense camera is upsided-down
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)

        img0 = bgr.copy()

        bgr, ratio, dwdh = letterbox(bgr, (self.W, self.H))
        # bgr to rgb
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        
        # np to tensor
        tensor = blob(rgb, return_seg=False)
        dwdh = torch.asarray(dwdh * 2, dtype=torch.float32, device=self.device)
        tensor = torch.asarray(tensor, device=self.device)

        return tensor, img0, ratio, dwdh 


if __name__ == "__main__":
    

    # check_requirements(requirements=ROOT / 'requirements.txt', exclude=('tensorboard', 'thop'))
    rospy.init_node("yolov8", anonymous=True)
    print("YOLOv8 node initialized")
    detector = Yolov8Detector()
    
    rospy.spin()

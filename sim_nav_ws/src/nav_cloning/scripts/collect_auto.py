#!/usr/bin/env python3

import numpy as np
import roslib
roslib.load_manifest('nav_cloning')
import rospy
from net import *
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from skimage.transform import resize
import os
import sys
from std_msgs.msg import Bool
from geometry_msgs.msg import Twist
import yaml

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "..", "config", filename)  # configディレクトリ内を想定
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
config = load_config()

speed = config["speed"]
mode = config["mode"]

def simulate_yaw_rotation(image, yaw_angle_degrees, camera_fov):
    height, width = image.shape[:2]
    f = (width / 2) / np.tan(np.radians(camera_fov / 2))
    yaw_rad = np.radians(yaw_angle_degrees)
    horizontal_shift = f * np.tan(yaw_rad)
    y, x = np.indices((height, width))
    map_x = x - horizontal_shift
    map_y = y.astype(np.float32)
    warped_image = cv2.remap(image, map_x.astype(np.float32), map_y, 
                          interpolation=cv2.INTER_LINEAR, 
                          borderMode=cv2.BORDER_CONSTANT)
    return warped_image


class nav_cloning_node:
    def __init__(self):
        rospy.init_node('nav_cloning_node', anonymous=True)
        self.num = int(rospy.get_param("/nav_cloning_node/num", "1"))
        self.speed = float(speed)
        self.mode = mode
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber("/camera/rgb/image_raw", Image, self.callback)
        # self.image_left_sub = rospy.Subscriber("/camera_left/rgb/image_raw", Image, self.callback_left_camera)
        # self.image_right_sub = rospy.Subscriber("/camera_right/rgb/image_raw", Image, self.callback_right_camera)
        
        self.vel = Twist()
        self.vel_sub = rospy.Subscriber("/nav_vel", Twist, self.callback_vel)
        self.nav_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.action_num = 1
        self.dl = deep_learning(n_action = self.action_num)
        self.is_started = False
        self.action = 0.0
        self.episode = 0
        self.cv_image = np.zeros((480,640,3), np.uint8)
        # self.cv_left_image = np.zeros((480,640,3), np.uint8)
        # self.cv_right_image = np.zeros((480,640,3), np.uint8)
        self.camera_angle = 12
        self.camera_fov = 120
        self.waypoint_sub = rospy.Subscriber("/waypoint_manager/waypoint/is_reached", Bool, self.callback_reached)
        self.waypoint_reach_flg = False
        self.waypoint_count = 0
        self.exit_flg = False

        self.public_path = roslib.packages.get_pkg_dir('nav_cloning') + '/data'
        self.speed_path = self.public_path + "/" + str(self.speed)
        self.mode_path =  self.speed_path + "/" + self.mode
        self.dataset_path = self.mode_path + "/" + "dataset"
        self.num_try_path = self.dataset_path + "/" + str(self.num)
        self.tensor_store_path = self.num_try_path + "/" + "tensor"
        self.trajectory_store_path = self.num_try_path + "/" + "trajectory"

        os.makedirs(self.public_path, exist_ok=True)
        os.makedirs(self.speed_path, exist_ok=True)
        os.makedirs(self.mode_path, exist_ok=True)
        os.makedirs(self.dataset_path, exist_ok=True)
        os.makedirs(self.num_try_path, exist_ok=True)
        os.makedirs(self.tensor_store_path, exist_ok=True)
        os.makedirs(self.trajectory_store_path, exist_ok=True)
        

    def callback(self, data):
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            print(e)

# ----------------------------------3台のカメラ使うのならこれも必要------------------------------
    # def callback_left_camera(self, data):
    #     try:
    #         self.cv_left_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
    #     except CvBridgeError as e:
    #         print(e)

    # def callback_right_camera(self, data):
    #     try:
    #         self.cv_right_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
    #     except CvBridgeError as e:
    #         print(e)
#------------------------------------------------------------------------------------------------- 

    def callback_vel(self, data):
        self.vel = data
        self.action = self.vel.angular.z

    def callback_reached(self, data):
        self.waypoint_reach_flg = data.data
        if self.waypoint_reach_flg:
            self.waypoint_count += 1
        if self.waypoint_count == 10:
            self.exit_flg = True

    def loop(self):
        if self.cv_image.size != 640 * 480 * 3:
            return
        # if self.cv_left_image.size != 640 * 480 * 3:
        #     return
        # if self.cv_right_image.size != 640 * 480 * 3:
        #     return

        if self.vel.linear.x != 0:
            self.is_started = True
        if self.is_started == False:
            return
        
        if self.exit_flg:
            self.dl.save_dataset(self.tensor_store_path)
            os.system('killall roslaunch')
            sys.exit()
        
        cv_left_image = simulate_yaw_rotation(self.cv_image, self.camera_angle, self.camera_fov)
        cv_right_image = simulate_yaw_rotation(self.cv_image, -self.camera_angle, self.camera_fov)

        img = resize(self.cv_image, (48, 64), mode='constant')
        # img_left = resize(self.cv_left_image, (48, 64), mode='constant') #3台のカメラ使うならこっちを
        # img_right = resize(self.cv_right_image, (48, 64), mode='constant') #3台のカメラ使うならこっちを
        img_left = resize(cv_left_image, (48, 64), mode='constant') #1台のカメラだけならこっちを
        img_right = resize(cv_right_image, (48, 64), mode='constant') #1台のカメラだけならこっちを

        target_action = self.action

        self.dl.make_dataset(img, target_action)
        self.dl.make_dataset(img_left, target_action - 0.2)
        self.dl.make_dataset(img_right, target_action + 0.2)
        
        self.vel.linear.x = self.speed
        self.vel.angular.z = target_action
        self.nav_pub.publish(self.vel)
        self.episode += 1
        print(self.episode)

        #---------------------確認用----------------------------
        # cv2.imshow("cv_image", self.cv_image)
        # cv2.imshow("cv_left_image", cv_left_image)
        # cv2.imshow("cv_right_image", cv_right_image)
        # cv2.imshow("img", img)
        # cv2.imshow("img_left", img_left)
        # cv2.imshow("img_right", img_right)
        # cv2.waitKey(1)

      
if __name__ == '__main__':
    rg = nav_cloning_node()
    DURATION = 0.2 #周期[m/s]
    r = rospy.Rate(1 / DURATION)
    while not rospy.is_shutdown():
        rg.loop()
        r.sleep()
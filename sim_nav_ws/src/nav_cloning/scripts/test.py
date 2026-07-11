#!/usr/bin/env python3
from __future__ import print_function

import numpy as np
import roslib
roslib.load_manifest('nav_cloning')
import rospy
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from net import *
from skimage.transform import resize
from geometry_msgs.msg import Twist
import csv
import os
import sys
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelStates
import yaml

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "..", "config", filename)  # configディレクトリ内を想定
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
config = load_config()

speed = config["speed"]
mode = config["mode"]
learning_method = config["learning_method"]




class nav_cloning_node:
    def __init__(self):
        rospy.init_node('nav_cloning_node', anonymous=True)
        self.num = int(rospy.get_param("/nav_cloning_node/num", "1"))
        self.epoch = int(rospy.get_param("/nav_cloning_node/epoch", "10"))
        self.speed = float(speed)
        self.mode = mode
        self.learning_method = learning_method
        self.action_num = 1
        self.dl = deep_learning(n_action = self.action_num)
        self.bridge = CvBridge()
        self.image_sub = rospy.Subscriber("/camera/rgb/image_raw", Image, self.callback)
        self.nav_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.episode = 0
        self.vel = Twist()
        self.cv_image = np.zeros((480,640,3), np.uint8)
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.is_started = False
        self.tracker_sub = rospy.Subscriber("/tracker", Odometry, self.callback_tracker)
        self.gazebo_pos_sub = rospy.Subscriber("/gazebo/model_states", ModelStates, self.callback_gazebo_pos, queue_size = 2)
        self.collision_list = [[],[]]
        self.gazebo_pos_x = 0.0
        self.gazebo_pos_y = 0.0
        self.public_path = roslib.packages.get_pkg_dir('nav_cloning') + '/data'
        self.speed_path = self.public_path + "/" + str(self.speed)
        self.mode_path =  self.speed_path + "/" + self.mode
        self.load_model_path = self.mode_path + "/" + "model" + "/" + self.learning_method + "/" + str(self.num) + "/" + str(self.epoch)
        self.result_path = self.mode_path + "/" + "result" + "/" + self.learning_method + "/" + str(self.num) + "/" + str(self.epoch) + "/" + "trajectory"
        
        try:
            os.makedirs(self.result_path)
        except FileExistsError:
            pass


    def callback(self, data):
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            print(e)


    def callback_tracker(self, data):
        self.pos_x = data.pose.pose.position.x
        self.pos_y = data.pose.pose.position.y

    def callback_gazebo_pos(self, data):
        self.gazebo_pos_x = data.pose[2].position.x
        self.gazebo_pos_y = data.pose[2].position.y

    def collision(self):
        collision_flag = False
        self.collision_list[0].append(self.gazebo_pos_x)
        self.collision_list[1].append(self.gazebo_pos_y)
        if len(self.collision_list[0]) == 10:
            average_x = sum(self.collision_list[0]) / len(self.collision_list[0])
            average_y = sum(self.collision_list[1]) / len(self.collision_list[1])
            distance = np.sqrt(abs((self.gazebo_pos_x - average_x)**2 + (self.gazebo_pos_y - average_y)**2))
            self.collision_list[0] = self.collision_list[0][1:]
            self.collision_list[1] = self.collision_list[1][1:]

            if distance < 0.1:
                collision_flag = True
                print("collision")

        return collision_flag


    def loop(self):
        if self.cv_image.size != 640 * 480 * 3:
            return
       
        img = resize(self.cv_image, (48, 64), mode='constant')

        if self.episode == 0:
            try:
                self.dl.load(self.load_model_path + "/" + "model_gpu.pt")
                print("--------------------------------------")
                print(self.mode, self.learning_method)
                print("--------------------------------------")
            except FileNotFoundError as e:
                os.system('killall roslaunch')
                sys.exit()

        # if self.episode == 2000:
        #     os.system('killall roslaunch')
        #     sys.exit()

        if self.speed == 0.4:
            if self.episode == 1000:
                os.system('killall roslaunch')
                sys.exit()
        elif self.speed == 0.2:
            if self.episode == 2000:
                os.system('killall roslaunch')
                sys.exit()

        if self.episode > 5:
            collision_flag = self.collision()
            if collision_flag:
                os.system('killall roslaunch')
                sys.exit()


        target_action = self.dl.act(img)
        self.vel.linear.x = self.speed
        self.vel.angular.z = target_action
        self.nav_pub.publish(self.vel)
        self.episode += 1
        print(str(self.episode) + ", test, angle:" + str(target_action))

        line = [str(self.episode), "test", str(self.pos_x), str(self.pos_y)]
        with open(self.result_path + '/' + 'trajectory.csv', 'a') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(line)

        

if __name__ == '__main__':
    rg = nav_cloning_node()
    DURATION = 0.2
    r = rospy.Rate(1 / DURATION)
    while not rospy.is_shutdown():
        rg.loop()
        r.sleep()
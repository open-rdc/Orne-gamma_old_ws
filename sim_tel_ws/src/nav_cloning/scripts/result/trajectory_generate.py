import os
import sys
import csv
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
import yaml

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir,"..", "..", "config", filename)  # configディレクトリ内を想定
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
config = load_config()

pc_user_name = config["pc_user_name"]
ws_name = config["ws_name"]
speed = config["speed"]
mode = config["mode"]
learning_method = config["learning_method"]

try_num = sys.argv[1]
ep = sys.argv[2]

map_path = "/home/" + pc_user_name + "/ws/" +  ws_name + "/src/nav_cloning/maps"
public_path = "/home/" + pc_user_name + "/ws/" +  ws_name + "/src/nav_cloning/data"
input_data_path = os.path.join(public_path, speed, mode, "result", learning_method, try_num, ep, "trajectory")
trajectory_data = input_data_path + "/" + "trajectory.csv"
output_dir = os.path.join(public_path, f"trajectory_successes_{speed}_{mode}", learning_method, "png")
output_data_path = os.path.join(output_dir, f"{try_num}_{ep}.png")

image = Image.open(map_path +'/map.png').convert("L")
arr = np.asarray(image)
fig = plt.figure()
ax = fig.add_subplot(111)
ax.imshow(arr, cmap='gray', extent=[-10,50,-10,50])

os.makedirs(output_dir, exist_ok=True)


with open(trajectory_data) as f:
    for row in csv.reader(f):
        str_step, str_phase, str_x, str_y = row
        if int(str_step) < 820:
            x, y = float(str_x), float(str_y)
            patch = Circle(xy=(x, y), radius=0.08, facecolor="red") 
            ax.add_patch(patch)
        else:
            pass

    ax.set_xlim([-5, 30])
    ax.set_ylim([-5, 15])
    # plt.show(block=False)
    plt.savefig(output_data_path) 
    # plt.pause(1)
    # plt.close()


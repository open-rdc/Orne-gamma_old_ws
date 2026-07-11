import os
import glob
from PIL import Image
import numpy as np
import yaml
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
import csv

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir,"..", "..", "..", "config", filename)  # configディレクトリ内を想定
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
config = load_config()

pc_user_name = config["pc_user_name"]
ws_name = config["ws_name"]
speed = config["speed"]
mode = config["mode"]
learning_method = config["learning_method"]

map_path = "/home/" + pc_user_name + "/ws/" +  ws_name + "/src/nav_cloning/maps"
public_path = "/home/" + pc_user_name + "/ws/" +  ws_name + "/src/nav_cloning/data"
input_data_path = os.path.join(public_path, speed, mode, "result", learning_method)
output_dir = os.path.join(public_path, f"trajectory_successes_{speed}_{mode}", learning_method, "png_all")
output_data_path = os.path.join(output_dir, "all_trajectories.png")
os.makedirs(output_dir, exist_ok=True)


image = Image.open(map_path +'/map.png').convert("L")
arr = np.asarray(image)
fig = plt.figure()
ax = fig.add_subplot(111)
ax.imshow(arr, cmap='gray', extent=[-10,50,-10,50])
count = 0

for filename in glob.glob(os.path.join(input_data_path, '*','*','trajectory')):
    count += 1
    print(filename, count)

    with open(filename + '/trajectory.csv', 'r') as f:
        for row in csv.reader(f):
            str_step, str_phase, str_x, str_y = row
            if int(str_step) < 820:
                x, y = float(str_x), float(str_y)
                patch = Circle(xy=(x, y), radius=0.03, facecolor="red") 
                ax.add_patch(patch)
            else:
                pass
        
ax.set_xlim([-5, 30])
ax.set_ylim([-5, 15])
plt.savefig(output_data_path) 
# plt.show()

import os
import sys
import csv
import math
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

public_path = "/home/" + pc_user_name + "/ws/" +  ws_name + "/src/nav_cloning/data"
input_data_path = os.path.join(public_path, speed, mode, "result", learning_method, try_num, ep, "trajectory")
trajectory_data = input_data_path + "/" + "trajectory.csv"
output_dir = os.path.join(public_path, f"trajectory_successes_{speed}_{mode}", learning_method)
output_data_path = os.path.join(output_dir, "successes_all.csv")

try:
    os.makedirs(output_dir)
except FileExistsError:
    pass


success_flg = False
lap_flg = False
one_step_point = []

try:
    with open(trajectory_data) as f:
        for row in csv.reader(f):
            str_step, str_phase, str_x, str_y = row
            x, y = float(str_x), float(str_y)
            if int(str_step) == 1:
                one_step_point = x, y
            
            if int(str_step) > 1600 / 2 and not lap_flg:
                if math.sqrt((x - one_step_point[0]) ** 2 + (y - one_step_point[1]) ** 2) < 2.0:
                    lap_flg = True
                    # print(one_step_point[0], x, one_step_point[1], y)
            else:
                pass  

        if int(str_step) == 2000 / 2:
            if lap_flg:
                success_flg = True
            else:
                success_flg = False
        else:
            success_flg = False
        
        with open(output_data_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([f"{try_num}_{ep}", str(success_flg)])

        if success_flg:
            print("✨成功✨")
        else:
            print("💧失敗💧")
except FileNotFoundError:
    pass


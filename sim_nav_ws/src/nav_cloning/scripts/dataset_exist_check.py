import os
import sys
import yaml

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "..", "config", filename)  # configディレクトリ内を想定
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
config = load_config()

pc_user_name = config["pc_user_name"]
ws_name = config["ws_name"]
speed = config["speed"]
mode = config["mode"]


try_num = sys.argv[1]
public_path = "/home/" + pc_user_name + "/ws/" + ws_name + "/src/nav_cloning/data"
input_dataset_path = os.path.join(public_path, speed, mode, "dataset", try_num, "tensor")
dataset_file = os.path.join(input_dataset_path, "dataset.pt")

# dataset.pt の存在確認
if os.path.exists(dataset_file):
    pass
else:
    print("dataset.pt does not exist.")
    sys.exit(1)
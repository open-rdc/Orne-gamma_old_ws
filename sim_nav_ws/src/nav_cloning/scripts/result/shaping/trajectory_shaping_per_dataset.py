import os
import shutil
import glob
import yaml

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

public_path = "/home/" + pc_user_name + "/ws/" +  ws_name + "/src/nav_cloning/data"
input_data_path = os.path.join(public_path, f"trajectory_successes_{speed}_{mode}", learning_method, "png")
output_dir = os.path.join(public_path, f"trajectory_successes_{speed}_{mode}", learning_method, "png_per_dataset")

# 100個のフォルダを作成
for i in range(1, 11):
    folder_name = os.path.join(output_dir, str(i))
    os.makedirs(folder_name, exist_ok=True)

# 入力ディレクトリ内のPNGファイルを取得
png_files = sorted(glob.glob(os.path.join(input_data_path, "*.png")))

# ファイルを各フォルダへコピー
for src_file in png_files:
    file_name = os.path.basename(src_file)  # 例: "45_20.png"
    
    try:
        folder_number = int(file_name.split("_")[0])  # 例: "45"
    except ValueError:
        print(f"スキップ: {file_name} (フォーマット不正)")
        continue  # 予期しないファイル名はスキップ
    
    dest_folder = os.path.join(output_dir, str(folder_number))

    if os.path.exists(dest_folder):  # 該当フォルダがある場合のみコピー
        dest_file = os.path.join(dest_folder, file_name)
        shutil.copy(src_file, dest_file)
    else:
        print(f"警告: {file_name} のフォルダ {dest_folder} が存在しません")

print("フォルダ作成と画像コピーが完了しました。")

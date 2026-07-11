import os
import shutil
import glob
from PIL import Image
import numpy as np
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
output_dir = os.path.join(public_path, f"trajectory_successes_{speed}_{mode}", learning_method, "png_per_epoch")
blend_dir = os.path.join(output_dir, "blended")
os.makedirs(blend_dir, exist_ok=True)

# ===== ステップ1: フォルダ作成 =====
for j in range(10, 101, 10):
    folder_name = os.path.join(output_dir, str(j))
    os.makedirs(folder_name, exist_ok=True)

# ===== ステップ2: PNGをsuffixごとにコピー =====
png_files = sorted(glob.glob(os.path.join(input_data_path, "*.png")))

for src_file in png_files:
    file_name = os.path.basename(src_file)  # 例: "5_10.png"

    try:
        suffix_number = int(file_name.split("_")[1].split(".")[0])  # 10 の部分
    except (ValueError, IndexError):
        print(f"⚠️ スキップ: {file_name}（ファイル名形式が不正）")
        continue

    dest_folder = os.path.join(output_dir, str(suffix_number))
    if os.path.exists(dest_folder):
        dest_path = os.path.join(dest_folder, file_name)
        shutil.copy(src_file, dest_path)
    else:
        print(f"⚠️ 宛先フォルダが存在しません: {dest_folder}")

print("✅ 画像のフォルダ振り分け完了")

# ===== ステップ3: 平均合成して保存 =====
for suffix in range(10, 101, 10):
    folder = os.path.join(output_dir, str(suffix))
    image_paths = sorted(glob.glob(os.path.join(folder, "*.png")))

    if not image_paths:
        print(f"⚠️ スキップ: {folder} に画像がありません")
        continue

    # 最初の画像でサイズ確認 & 空の配列作成
    base_pil = Image.open(image_paths[0]).convert("RGBA")
    w, h = base_pil.size
    acc_array = np.zeros((h, w, 4), dtype=np.float32)

    # 全画像を読み込んで加算
    for img_path in image_paths:
        img = Image.open(img_path).convert("RGBA")
        img_array = np.array(img, dtype=np.float32)
        acc_array += img_array

    # 平均化して画像に戻す
    acc_array /= len(image_paths)
    acc_array = np.clip(acc_array, 0, 255).astype(np.uint8)
    blended_img = Image.fromarray(acc_array, mode="RGBA")

    # 保存
    save_path = os.path.join(blend_dir, f"{suffix}.png")
    blended_img.save(save_path)
    print(f"🖼 平均合成画像保存: {save_path}")

print("🎉 すべての処理が完了しました。")

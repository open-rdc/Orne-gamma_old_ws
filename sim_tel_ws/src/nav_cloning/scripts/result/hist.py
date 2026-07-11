# import os
# import sys
# import torch
# import numpy as np
# from torch.utils.data import DataLoader
# import matplotlib.pyplot as plt
# import yaml

# def load_config(filename="config.yaml"):
#     script_dir = os.path.dirname(os.path.abspath(__file__))
#     config_path = os.path.join(script_dir, "..", "..", "config", filename)  # configディレクトリ内を想定
#     with open(config_path, 'r') as file:
#         return yaml.safe_load(file)
    
# config = load_config()


# BIN = 10
# BATCH_SIZE = 128

# pc_user_name = config["pc_user_name"]
# ws_name = config["ws_name"]
# speed = config["speed"]
# mode = config["mode"]

# try_num = "2"
# # try_num = sys.argv[1]
# # ep = sys.argv[2]

# public_path = "/home/" + pc_user_name + "/ws/" + ws_name + "/src/nav_cloning/data"
# input_dataset_path = os.path.join(public_path, speed, mode, "dataset", try_num, "tensor")

# # output_model_path = os.path.join(public_path, speed, mode, "model", "surprise", try_num, ep)
# # try:
# #     os.makedirs(output_model_path)
# # except FileExistsError:
# #     pass

# tensor_data = torch.load(input_dataset_path + "/" + "dataset.pt")
# print(f"The dataset contains {len(tensor_data)} samples.")

# # result_path = os.path.join(public_path, speed, mode, "result", "surprise", try_num, ep)
# # try:
# #     os.makedirs(result_path)
# # except FileExistsError:
# #     pass

# tensor_dataloader = DataLoader(tensor_data, batch_size=BATCH_SIZE, shuffle=True)

# # データセット全体から最大値と最小値を事前に計算
# all_angles = torch.cat([targets[:, 0] for _, targets in tensor_dataloader], dim=0)

# # ヒストグラムを描画するためのコード
# all_angles = all_angles.cpu().numpy()

# # まず統計情報を出力
# print(f"\nデータの総数: {len(all_angles)}")
# print(f"角度の最小値: {np.min(all_angles):.4f}")
# print(f"角度の最大値: {np.max(all_angles):.4f}")
# print(f"角度の平均値: {np.mean(all_angles):.4f}")
# print(f"角度の標準偏差: {np.std(all_angles):.4f}")

# # ヒストグラムの各ビンの値を取得
# counts, bins = np.histogram(all_angles, bins=BIN)
# print("\n各範囲のデータ数:")
# for i in range(len(counts)):
#     if counts[i] > 0:  # データが存在する範囲のみ表示
#         print(f"範囲 [{bins[i]:.4f}, {bins[i+1]:.4f}]: {counts[i]}個")

# # グラフの描画は最後に（必要な場合）
# plt.hist(all_angles, bins=BIN, density=True, alpha=1, color='b')
# plt.title('Histogram of Angles')
# plt.xlabel('Angle')
# plt.ylabel('Density')

# # plt.savefig("/home/" + pc_user_name + "/Downloads/histogram_dataset_" + str(try_num) + ".png")  # 保存する場合
# plt.show()  # コメントアウトまたは削除


import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import yaml

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "..", "..", "config", filename)  # configディレクトリ内を想定
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
config = load_config()

BIN = 5
BATCH_SIZE = 128

pc_user_name = config["pc_user_name"]
ws_name = config["ws_name"]
speed = config["speed"]
mode = config["mode"]

try_num = "2"
public_path = "/home/" + pc_user_name + "/ws/" + ws_name + "/src/nav_cloning/data"
input_dataset_path = os.path.join(public_path, speed, mode, "dataset", try_num, "tensor")

tensor_data = torch.load(input_dataset_path + "/" + "dataset.pt")
print(f"The dataset contains {len(tensor_data)} samples.")

tensor_dataloader = DataLoader(tensor_data, batch_size=BATCH_SIZE, shuffle=False)

# ★ データセット全体から角度だけをすべて集めて tensor として取得
all_angles_tensor = torch.cat([targets[:, 0] for _, targets in tensor_dataloader], dim=0)
all_angles = all_angles_tensor.cpu().numpy()

# ★ PyTorch 方式の bin を作成（学習側と一致させる）
global_min_val, global_max_val = all_angles_tensor.min(), all_angles_tensor.max()
shared_bins = torch.linspace(global_min_val, global_max_val, BIN + 1).cpu().numpy()  # NumPyに変換

# 統計情報
print(f"\nデータの総数: {len(all_angles)}")
print(f"角度の最小値: {np.min(all_angles):.4f}")
print(f"角度の最大値: {np.max(all_angles):.4f}")
print(f"角度の平均値: {np.mean(all_angles):.4f}")
print(f"角度の標準偏差: {np.std(all_angles):.4f}")

# ★ PyTorch と一致する bin を使ってヒストグラムを描画
counts, bins = np.histogram(all_angles, bins=shared_bins)
print("\n各範囲のデータ数:")
for i in range(len(counts)):
    if counts[i] > 0:
        print(f"範囲 [{bins[i]:.4f}, {bins[i+1]:.4f}]: {counts[i]}個")

plt.hist(all_angles, bins=shared_bins, density=True, alpha=1, color='b')
plt.title('Histogram of Angles (shared bin with training)')
plt.xlabel('Angle')
plt.ylabel('Density')
plt.grid(True)
plt.show()

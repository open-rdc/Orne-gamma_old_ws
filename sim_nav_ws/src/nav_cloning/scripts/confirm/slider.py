import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import os
import yaml

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "..", "..", "config", filename)
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

# 設定の読み込み
config = load_config()
pc_user_name = config["pc_user_name"]
ws_name = config["ws_name"]
speed = config["speed"]
mode = config["mode"]
try_num = "1"

# データパス
public_path = f"/home/{pc_user_name}/ws/{ws_name}/src/nav_cloning/data"
input_dataset_path = os.path.join(public_path, speed, mode, "dataset", try_num, "tensor")
dataset_path = os.path.join(input_dataset_path, "dataset.pt")

# .ptファイル読み込み
dataset = torch.load(dataset_path)
images, angles = dataset.tensors

# データ変換
img_list = []
angle_list = []
for i in range(len(dataset)):
    img_np = images[i].permute(1, 2, 0).cpu().numpy()
    img_np = img_np[..., [2, 1, 0]]
    img_list.append(img_np)
    angle_list.append(angles[i].item())

# 初期インデックス
index = [0]  # リストにしておくことでクロージャ内で書き換え可能にする

# インタラクティブ表示
fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.3)

img_disp = ax.imshow((np.clip(img_list[0], 0, 1) * 255).astype(np.uint8))
title = ax.set_title(f"Angle: {angle_list[0]:.4f}")
ax.axis("off")

# スライダー
ax_slider = plt.axes([0.2, 0.15, 0.6, 0.03])
slider = Slider(ax_slider, 'Index', 0, len(img_list) - 1, valinit=0, valstep=1)

# ボタン
axprev = plt.axes([0.1, 0.05, 0.1, 0.075])
axnext = plt.axes([0.8, 0.05, 0.1, 0.075])
btn_prev = Button(axprev, 'Previous')
btn_next = Button(axnext, 'Next')

# 更新処理
def update_display(idx):
    img = (np.clip(img_list[idx], 0, 1) * 255).astype(np.uint8)
    img_disp.set_data(img)
    title.set_text(f"Angle: {angle_list[idx]:.4f}")
    slider.set_val(idx)
    fig.canvas.draw_idle()

# スライダーイベント
def on_slider_change(val):
    index[0] = int(val)
    update_display(index[0])

# ボタンイベント
def on_prev(event):
    if index[0] > 0:
        index[0] -= 1
        update_display(index[0])

def on_next(event):
    if index[0] < len(img_list) - 1:
        index[0] += 1
        update_display(index[0])

# イベント登録
slider.on_changed(on_slider_change)
btn_prev.on_clicked(on_prev)
btn_next.on_clicked(on_next)

plt.show()

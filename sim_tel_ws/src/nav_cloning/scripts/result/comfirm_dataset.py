import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import os
import yaml

def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "..", "..", "config", filename)  # configディレクトリ内を想定
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
config = load_config()


pc_user_name = config["pc_user_name"]
ws_name = config["ws_name"]
speed = config["speed"]
mode = config["mode"]

public_path = f"/home/{pc_user_name}/ws/{ws_name}/src/nav_cloning/data/{speed}/{mode}"
dataset_path = os.path.join(public_path, "dataset", "1", "tensor", "dataset.pt")


# データセット読み込み
dataset = torch.load(dataset_path)

# 全データ長
dataset_len = len(dataset)
print(f"The dataset contains {dataset_len} samples.")

# インデックスを保持するリスト
index = [0]

fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.3)

def load_sample(i):
    # dataset[i]でTensorDatasetの (image, angle) を取得
    img_tensor, angle_tensor = dataset[i]

    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
    # matplotlibでの表示用にRGB順に調整
    img_np = img_np[..., [2,1,0]]
    return img_np, angle_tensor.item()

# 最初の画像と角度を読み込み表示
img_np, angle = load_sample(0)
img_disp = ax.imshow((np.clip(img_np, 0, 1)*255).astype(np.uint8))
title = ax.set_title(f"Angle: {angle:.4f}")
ax.axis("off")

ax_slider = plt.axes([0.2, 0.15, 0.6, 0.03])
slider = Slider(ax_slider, 'Index', 0, dataset_len - 1, valinit=0, valstep=1)

axprev = plt.axes([0.1, 0.05, 0.1, 0.075])
axnext = plt.axes([0.8, 0.05, 0.1, 0.075])
btn_prev = Button(axprev, 'Previous')
btn_next = Button(axnext, 'Next')

def update_display(idx):
    img_np, angle = load_sample(idx)
    img_disp.set_data((np.clip(img_np, 0, 1)*255).astype(np.uint8))
    title.set_text(f"Angle: {angle:.4f}")

    if slider.val != idx:
        slider.set_val(idx)
    fig.canvas.draw_idle()

def on_slider_change(val):
    idx = int(val)
    index[0] = idx
    update_display(idx)

def on_prev(event):
    if index[0] > 0:
        index[0] -= 1
        update_display(index[0])

def on_next(event):
    if index[0] < dataset_len - 1:
        index[0] += 1
        update_display(index[0])

slider.on_changed(on_slider_change)
btn_prev.on_clicked(on_prev)
btn_next.on_clicked(on_next)

plt.show()
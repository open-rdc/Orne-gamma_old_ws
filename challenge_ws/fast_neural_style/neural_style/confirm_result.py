import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import pandas as pd
import torch
from transformer_net import TransformerNet  # fast_neural_style のモデルをインポート


# ======== 設定 ========
DIR = "/home/orne/data/tukuba_challenge"
TIME = "20250920_14:17:23"
DATE = TIME[4:8]
INPUT_CONFIRM_DATASET_IMG = "img"
INPUT_CONFIRM_DATASET_VEL = "vel"
MODEL_PATH = "/home/orne/fast_neural_style/saved_models/cloudy_20ep1.model"  # 曇天モデル

input_dataset_path = os.path.join(DIR, DATE, TIME, "dataset")
img_dir = os.path.join(input_dataset_path, INPUT_CONFIRM_DATASET_IMG)
csv_path = os.path.join(input_dataset_path, INPUT_CONFIRM_DATASET_VEL, "data.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# TransformerNet のロード
style_model = TransformerNet()
state_dict = torch.load(MODEL_PATH, map_location=device)
style_model.load_state_dict(state_dict, strict=False)
style_model.to(device).eval()

# ======== データ準備 ========
df = pd.read_csv(csv_path)
episodes = df['episode'].unique()
views = ['left', 'center', 'right']
num_episodes = len(episodes)
index = [0]
apply_style = [False]  # ← スタイル変換モードのトグル状態

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
plt.subplots_adjust(bottom=0.3)

img_disps = []
titles = []


# ======== 関数 ========
def apply_style_transfer(img):
    """fast_neural_style モデルを1枚に適用"""
    x = torch.from_numpy(img[..., ::-1].astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        y = style_model(x).cpu().squeeze(0).permute(1, 2, 0).numpy()
    y = np.clip(y / 255.0, 0, 1)
    y = (y * 255).astype(np.uint8)
    return y


def load_images_and_angles(ep):
    images = {}
    angles = {}
    for v in views:
        path = os.path.join(img_dir, f"{ep}_{v}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Not found: {path}")
        img = np.load(path)
        img = np.clip(img, 0, 1)
        if apply_style[0]:
            img = apply_style_transfer(img)
        else:
            img = img[..., ::-1]  # BGR→RGB
        images[v] = img
        angles[v] = df.loc[df['episode'] == ep, v].values[0]
    return images, angles


def update_display(idx):
    ep = episodes[idx]
    images, angles = load_images_and_angles(ep)
    for i, v in enumerate(views):
        img_disps[i].set_data(images[v])
        mode = "Stylized" if apply_style[0] else "Original"
        titles[i].set_text(f"{v}: {angles[v]:.4f}\n{ep}_{v}.npy [{mode}]")
    if slider.val != idx:
        slider.set_val(idx)
    fig.canvas.draw_idle()


# ======== 初期描画 ========
images, angles = load_images_and_angles(episodes[0])
for ax, v in zip(axes, views):
    img_disp = ax.imshow(images[v])
    ax.axis('off')
    title = ax.set_title(f"{v}: {angles[v]:.4f}\n{episodes[0]}_{v}.npy [Original]")
    img_disps.append(img_disp)
    titles.append(title)

# ======== スライダーとボタン ========
ax_slider = plt.axes([0.2, 0.15, 0.6, 0.03])
slider = Slider(ax_slider, 'Episode', 0, num_episodes - 1, valinit=0, valstep=1)

axprev = plt.axes([0.1, 0.05, 0.1, 0.075])
axnext = plt.axes([0.8, 0.05, 0.1, 0.075])
btn_prev = Button(axprev, 'Previous')
btn_next = Button(axnext, 'Next')


def on_slider_change(val):
    idx = int(val)
    index[0] = idx
    update_display(idx)


def on_prev(event):
    if index[0] > 0:
        index[0] -= 1
        update_display(index[0])


def on_next(event):
    if index[0] < num_episodes - 1:
        index[0] += 1
        update_display(index[0])


slider.on_changed(on_slider_change)
btn_prev.on_clicked(on_prev)
btn_next.on_clicked(on_next)


# ======== キーイベントでトグル ========
def on_key(event):
    if event.key.lower() == 't':
        apply_style[0] = not apply_style[0]
        print(f"T pressed → Style {'ON' if apply_style[0] else 'OFF'}")
        update_display(index[0])


fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()

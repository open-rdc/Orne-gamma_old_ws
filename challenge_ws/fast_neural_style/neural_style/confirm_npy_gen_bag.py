import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

dir_path = "../data_256_192"

# --- 数字順ソート ---
def extract_num(filename):
    m = re.match(r"(\d+)_center\.npy", filename)
    return int(m.group(1)) if m else -1

files = sorted(
    [f for f in os.listdir(dir_path) if f.endswith("_center.npy")],
    key=extract_num
)

if not files:
    raise RuntimeError(f"No *_center.npy files found in {dir_path}")

# --- 初期画像 (BGR→RGB) ---
fig, ax = plt.subplots(figsize=(6, 4))
plt.subplots_adjust(bottom=0.25)

idx = 0
img = np.load(os.path.join(dir_path, files[idx]))[..., ::-1]  # ✅ BGR→RGB
disp = ax.imshow(img)
ax.set_title(files[idx])
ax.axis("off")

# --- スライダー ---
ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])
slider = Slider(ax_slider, 'Index', 0, len(files) - 1, valinit=0, valstep=1)

def update(val):
    idx = int(slider.val)
    img = np.load(os.path.join(dir_path, files[idx]))[..., ::-1]  # ✅ BGR→RGB
    disp.set_data(img)
    ax.set_title(files[idx])
    fig.canvas.draw_idle()

slider.on_changed(update)
plt.show()

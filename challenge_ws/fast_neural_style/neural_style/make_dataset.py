#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformer_net import TransformerNet  # fast_neural_style のモデルをインポート

# ======== 設定 ========
DIR = "/home/orne/ws/challenge_ws/src/nav_cloning/data"
TIME = "20251205_10:29:15"
# DATE = TIME[4:8]
INPUT_CONFIRM_DATASET_IMG = "img"
INPUT_CONFIRM_DATASET_VEL = "vel"
MODEL_PATH = "/home/orne/ws/challenge_ws/fast_neural_style/saved_models/cloudy_20ep1.model"  # 曇天モデル

input_dataset_path = os.path.join(DIR, TIME, "dataset")
# input_dataset_path = os.path.join(DIR, DATE, TIME, "dataset")
img_dir = os.path.join(input_dataset_path, INPUT_CONFIRM_DATASET_IMG)
csv_path = os.path.join(input_dataset_path, INPUT_CONFIRM_DATASET_VEL, "data.csv")

# 出力先（既存フォルダを残して新しく作成）
output_dataset_path = os.path.join(DIR, TIME, "dataset_stylized")
# output_dataset_path = os.path.join(DIR, DATE, TIME, "dataset_stylized")
out_img_dir = os.path.join(output_dataset_path, INPUT_CONFIRM_DATASET_IMG)
out_vel_dir = os.path.join(output_dataset_path, INPUT_CONFIRM_DATASET_VEL)
os.makedirs(out_img_dir, exist_ok=True)
os.makedirs(out_vel_dir, exist_ok=True)

# ======== TransformerNet ロード ========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
style_model = TransformerNet()
state_dict = torch.load(MODEL_PATH, map_location=device)
style_model.load_state_dict(state_dict, strict=False)
style_model.to(device).eval()

# ======== データ準備 ========
df = pd.read_csv(csv_path)
episodes = df['episode'].unique()
views = ['left', 'center', 'right']

# ======== スタイル変換関数 ========
def apply_style_transfer(img_bgr):
    """fast_neural_style モデルを1枚に適用"""
    # 入力: BGR(0–1) → RGB(0–255)
    img_rgb = (img_bgr[..., ::-1] * 255.0).astype(np.float32)
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        y = style_model(x).clamp(0, 255).cpu().squeeze(0).permute(1, 2, 0).numpy()
    y = np.clip(y / 255.0, 0, 1).astype(np.float32)
    # 出力: RGB(0–1) → BGR(0–1)
    return y[..., ::-1]

# ======== メイン処理 ========
print(f"🚀 Applying style transfer to dataset: {TIME}")
for ep in tqdm(episodes):
    for v in views:
        src_path = os.path.join(img_dir, f"{ep}_{v}.npy")
        dst_path = os.path.join(out_img_dir, f"{ep}_{v}.npy")

        if not os.path.exists(src_path):
            print(f"⚠️ Missing: {src_path}")
            continue

        img = np.load(src_path)
        img = np.clip(img, 0, 1)

        styled = apply_style_transfer(img)

        np.save(dst_path, styled.astype(np.float32))

# ======== ラベルCSVをコピー ========
df.to_csv(os.path.join(out_vel_dir, "data.csv"), index=False)

print(f"\n✅ Done! Stylized dataset created at:\n  {output_dataset_path}")

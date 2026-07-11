#!/usr/bin/env python3
import rosbag
import cv2
import numpy as np
import os
from cv_bridge import CvBridge

# ========= 設定 =========
bag_path = "/home/orne/Downloads/2025-10-05-14-52-31.bag"  # 入力 rosbag
topic_name = "/camera_center/usb_cam/image_raw"           # 読み込む画像トピック
save_dir = "../data_256_192"                    # 保存先ディレクトリ
resize_w, resize_h = 256, 192              # 出力サイズ（W,H）
file_prefix = "center"                     # ファイル名に使う suffix
start_index = 0                            # 番号スタート
# ========================

os.makedirs(save_dir, exist_ok=True)
bridge = CvBridge()
bag = rosbag.Bag(bag_path)

count = start_index
print(f"📦 {bag_path} 読み込み中...")

for topic, msg, t in bag.read_messages(topics=[topic_name]):
    try:
        # ROS Image → OpenCV (BGR, uint8)
        cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        # リサイズ（アスペクト比維持）
        resized = cv2.resize(cv_img, (resize_w, resize_h), interpolation=cv2.INTER_AREA)

        # 0〜1正規化して float32 に変換
        arr = resized.astype(np.float32) / 255.0

        # 保存
        out_path = os.path.join(save_dir, f"{count:05d}_{file_prefix}.npy")
        np.save(out_path, arr)

        if count % 100 == 0:
            print(f"  → saved {count:05d}_{file_prefix}.npy")

        count += 1

    except Exception as e:
        print(f"⚠️ {count}: error - {e}")

bag.close()
print(f"✅ 完了: {count - start_index} 枚を保存しました → {save_dir}")

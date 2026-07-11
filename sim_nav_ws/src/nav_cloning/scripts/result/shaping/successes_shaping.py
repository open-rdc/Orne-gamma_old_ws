import os
import pandas as pd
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
input_data_path = os.path.join(public_path, f"trajectory_successes_{speed}_{mode}", learning_method)
csv_data = input_data_path + "/" + "successes_all.csv"
output_dir = os.path.join(public_path, f"trajectory_successes_{speed}_{mode}", learning_method)

try:
    os.makedirs(output_dir)
except FileExistsError:
    pass

# CSVファイルの読み込み
df = pd.read_csv(csv_data, header=None, names=["trial", "success"])

# trial列から前半部分を抽出して新しい"dataset"列を作成
df["dataset"] = df["trial"].str.split("_").str[0].astype(int)  # datasetを整数型に変換

# epoch番号を取得（"_"の後ろの部分）
df["epoch"] = df["trial"].str.split("_").str[1].astype(int)

# datasetごとの成功数と成功率を計算
dataset_success = df.groupby("dataset")["success"].sum()
dataset_count = df.groupby("dataset")["success"].count()
dataset_success_rate = dataset_success / dataset_count

# epochごとの成功数と成功率を計算
epoch_success = df.groupby("epoch")["success"].sum()
epoch_count = df.groupby("epoch")["success"].count()
epoch_success_rate = epoch_success / epoch_count

# datasetごとの結果を保存（成功数と成功率）
dataset_result = pd.DataFrame({
    "total_success": dataset_success,
    "success_rate": dataset_success_rate
})

# datasetを昇順で並べ替え
dataset_result = dataset_result.sort_index()

dataset_result.index.name = 'dataset'
dataset_result.to_csv(os.path.join(output_dir, "successes_per_dataset.csv"))

# epochごとの結果を保存（成功数と成功率）
epoch_result = pd.DataFrame({
    "total_success": epoch_success,
    "success_rate": epoch_success_rate
})
epoch_result.index.name = 'epoch'
epoch_result.to_csv(os.path.join(output_dir, "successes_per_epoch.csv"))

# ここから全体の成功数と成功率を計算
total_success = df["success"].sum()  # 全体の成功数
total_trials = len(df)  # 全体の試行回数

# 全体の成功率を計算
total_success_rate = total_success / total_trials

# 全体の結果を保存
total_result = pd.DataFrame({
    "total_success": [total_success],
    "success_rate": [total_success_rate]
})

total_result.to_csv(os.path.join(output_dir, "total_successes.csv"), index=False)

# 結果を表示（オプション）
print("Datasetごとの成功数と成功率:")
print(dataset_result)

print("\nEpochごとの成功数と成功率:")
print(epoch_result)

print("\n全体の成功数と成功率:")
print(total_result)

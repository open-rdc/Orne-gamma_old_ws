import os
import sys
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR
import yaml

BATCH_SIZE = 64
BIN = 5

class Net(nn.Module):
    def __init__(self, n_channel, n_out):
        super().__init__()
    #<Network CNN 3 + FC 2> 
        self.conv1 = nn.Conv2d(n_channel, 32,kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32,64,kernel_size=3, stride=2)
        self.conv3 = nn.Conv2d(64,64, kernel_size=3, stride=1)
        self.fc4 = nn.Linear(960, 512)
        self.fc5 = nn.Linear(512,n_out)
        self.relu = nn.ReLU(inplace=True)
    #<Weight set>
        torch.nn.init.kaiming_normal_(self.conv1.weight)
        torch.nn.init.kaiming_normal_(self.conv2.weight)
        torch.nn.init.kaiming_normal_(self.conv3.weight)
        torch.nn.init.kaiming_normal_(self.fc4.weight)
        torch.nn.init.kaiming_normal_(self.fc5.weight)
        self.flatten = nn.Flatten()
    #<CNN layer>   
        self.cnn_layer = nn.Sequential(
            self.conv1,
            self.relu,
            self.conv2,
            self.relu,
            self.conv3,
            self.relu,
            self.flatten
        )
    #<FC layer (output)>
        self.fc_layer = nn.Sequential(
            self.fc4,
            self.relu,
            self.fc5,
        )

    #<forward layer>
    def forward(self,x):
        x1 = self.cnn_layer(x)
        x2 = self.fc_layer(x1)
        return x2



def load_config(filename="config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "..", "config", filename)  # configディレクトリ内を想定
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
config = load_config()

pc_user_name = config["pc_user_name"]
ws_name = config["ws_name"]
speed = config["speed"]
mode = config["mode"]

try_num = sys.argv[1]
ep = sys.argv[2]

public_path = "/home/" + pc_user_name + "/ws/" + ws_name + "/src/nav_cloning/data"
input_dataset_path = os.path.join(public_path, speed, mode, "dataset", try_num, "tensor")
output_model_path = os.path.join(public_path, speed, mode, "model", "surprise", try_num, ep)
try:
    os.makedirs(output_model_path)
except FileExistsError:
    pass

tensor_data = torch.load(input_dataset_path + "/" + "dataset.pt")
print(f"The dataset contains {len(tensor_data)} samples.")

result_path = os.path.join(public_path, speed, mode, "result", "surprise", try_num, ep)
try:
    os.makedirs(result_path)
except FileExistsError:
    pass

writer = SummaryWriter(log_dir = result_path + "/" + "run")
tensor_dataloader = DataLoader(tensor_data, batch_size=BATCH_SIZE, shuffle=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Net(n_channel=3, n_out=1).to(device)
criterion = nn.MSELoss(reduction='none')  # 各サンプルの損失を計算するために'reduction'を'none'に設定
optimizer = optim.Adam(model.parameters(), eps=1e-8, weight_decay=5e-4) #5e-4(1e-4)
num_epoch = int(sys.argv[2])
scheduler = CosineAnnealingLR(optimizer, T_max=num_epoch, eta_min=1e-6)  #1e-6


# 事前に全データの分布を計算
all_angles = torch.cat([angles for _, angles in tensor_dataloader], dim=0)
global_min_val, global_max_val = all_angles.min(), all_angles.max()
num_bins = BIN
global_bins = torch.linspace(global_min_val, global_max_val, num_bins + 1, device=device)
all_angles_binned = torch.bucketize(all_angles, global_bins) - 1
all_angles_binned = all_angles_binned.clamp(min=0).flatten().to(dtype=torch.long)
global_bin_counts = torch.bincount(all_angles_binned, minlength=num_bins).float()
global_bin_probs = global_bin_counts / (global_bin_counts.sum() + 1e-6)


def calculate_weighted_shannon_surprise(angles, bins=global_bins, bin_probs=global_bin_probs, eps=1e-6):
    angles_binned = torch.bucketize(angles, bins) - 1
    angles_binned = angles_binned.clamp(min=0)
    return -torch.log(bin_probs[angles_binned] + eps)


for epoch in range(num_epoch):
    model.train()
    running_loss = 0.0

    for images, angles in tensor_dataloader:
        images, angles = images.to(device), angles.to(device)
        angles = angles.squeeze(1)
        shannon_weights = calculate_weighted_shannon_surprise(angles)
        optimizer.zero_grad()
        outputs = model(images).squeeze(1)
        loss = criterion(outputs, angles)
        weighted_loss = loss * shannon_weights
        weighted_loss = weighted_loss.sum()
        weighted_loss.backward()
        optimizer.step()
        running_loss += weighted_loss.item()

    current_lr = optimizer.param_groups[0]['lr']
    scheduler.step()  # 学習率の更新
    writer.add_scalar('loss', running_loss / len(tensor_dataloader), epoch)
    print(f'epoch [{epoch+1}/{num_epoch}], loss: {running_loss/len(tensor_dataloader):.4f}, lr: {current_lr:.6f}')

torch.save(model.state_dict(), output_model_path + '/model_gpu.pt')

# Xuyang Gao 2026.3.23
# DNN with Adam optimizer

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import numpy as np
import time
import csv

# CSV文件名设置
csv_filename = 'DNN_results.csv'

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Current Device: {device}")

################################################### DNN Model ###########################################################
class FCNet(nn.Module):
    def __init__(self, input_dim, output_dim, width, hidden, use_bias=True):
        super(FCNet, self).__init__()
        self.width = width
        self.hidden = hidden
        self.use_bias = use_bias
        self.activation = torch.tanh

        # all linear layers
        fc_all = [nn.Linear(in_features=input_dim, out_features=width, bias=use_bias)]
        for i in range(self.hidden - 1):
            fc_all.append(nn.Linear(in_features=width, out_features=width, bias=use_bias))
        fc_all.append(nn.Linear(in_features=width, out_features=output_dim, bias=use_bias))
        self.fc_all = nn.ModuleList(fc_all)

    def forward(self, x_in):
        # input
        t = self.fc_all[0](x_in)
        # FC
        for i in range(self.hidden):
            t = self.activation(t)
            t = self.fc_all[i+1](t)
        return t


def train_dnn(model, x_train, y_exact, epochs, lr, step_size, gamma, device):
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    lr_scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        y_pred = model(x_train)
        loss = criterion(y_pred, y_exact)
        loss.backward()
        optimizer.step()
        lr_scheduler.step()

    return model


######################################################### main #########################################################
# ===================== functions =====================
def exact_y(x_np):
    """分段函数。输入: 1D numpy array，输出: 1D numpy array"""
    y = np.zeros_like(x_np)
    mask1 = (x_np >= -1) & (x_np < 0)
    mask2 = (x_np >= 0) & (x_np <= 1)
    y[mask1] = np.sin(x_np[mask1]) + np.sin(3 * x_np[mask1])
    y[mask2] = np.sin(23 * x_np[mask2]) + np.sin(137 * x_np[mask2]) + np.sin(203 * x_np[mask2])
    return y

# ===================== parameters =====================
Xi, Xf = -1, 1
N_train = 1001
N_test = 8000
# DNN parameters
x_dim = 1
basis_num_range = np.arange(16100, 16101, 100)
hidden = 1  # number of hidden layers
epochs = 10000  # training epochs
lr = 0.001  # learning rate
gamma = 0.7  # learning rate decay factor
step_size = 2000  # learning rate decay step

# ===================== training data =====================
x_train_np = np.linspace(Xi, Xf, N_train)
y_train_all_np = exact_y(x_train_np)  # 1D numpy array

x_train_left_mask = x_train_np < 0
x_train_right_mask = x_train_np >= 0

x_train_left_np = x_train_np[x_train_left_mask]
x_train_right_np = x_train_np[x_train_right_mask]

x_train_left = torch.from_numpy(x_train_left_np).unsqueeze(1).to(device)
x_train_right = torch.from_numpy(x_train_right_np).unsqueeze(1).to(device)

y_train_left = torch.from_numpy(y_train_all_np[x_train_left_mask]).unsqueeze(1).to(device)
y_train_right = torch.from_numpy(y_train_all_np[x_train_right_mask]).unsqueeze(1).to(device)

# ===================== testing data =====================
x_test_np = np.linspace(Xi, Xf, N_test)
y_test_exact_np = exact_y(x_test_np)  # 1D numpy array

x_test = torch.from_numpy(x_test_np).unsqueeze(1).to(device)

x_test_left_mask = x_test_np < 0
x_test_right_mask = x_test_np >= 0
x_test_left_indices = np.where(x_test_left_mask)[0]
x_test_right_indices = np.where(x_test_right_mask)[0]

x_train_left_indices = np.where(x_train_left_mask)[0]
x_train_right_indices = np.where(x_train_right_mask)[0]

# ===================== main program =====================
results_list = []  # 存储所有basis_num的结果

print(f'\n开始遍历basis_num: {basis_num_range}\n')

for basis_num_val in basis_num_range:
    # 创建左右两个模型
    model_left = FCNet(input_dim=x_dim, output_dim=1, width=basis_num_val, hidden=hidden, use_bias=True)
    model_left = model_left.double()
    model_right = FCNet(input_dim=x_dim, output_dim=1, width=basis_num_val, hidden=hidden, use_bias=True)
    model_right = model_right.double()

    # 训练左侧模型
    train_time_left_start = time.time()
    model_left = train_dnn(model_left, x_train_left, y_train_left, epochs, lr, step_size, gamma, device)
    train_time_left = time.time() - train_time_left_start

    # 训练右侧模型
    train_time_right_start = time.time()
    model_right = train_dnn(model_right, x_train_right, y_train_right, epochs, lr, step_size, gamma, device)
    train_time_right = time.time() - train_time_right_start

    # 单侧/双侧训练时间统计
    train_time_both = train_time_left + train_time_right
    train_time_single_max = max(train_time_left, train_time_right)

    # 训练误差计算（全域）
    model_left.eval()
    model_right.eval()
    with torch.no_grad():
        y_pred_train_np = np.zeros_like(x_train_np)
        y_pred_train_np[x_train_left_indices] = model_left(x_train_left).detach().cpu().numpy().squeeze()
        y_pred_train_np[x_train_right_indices] = model_right(x_train_right).detach().cpu().numpy().squeeze()
        e1_train = y_train_all_np - y_pred_train_np
        mse1_train = np.mean(e1_train ** 2)
        L2_rel_error_train = np.linalg.norm(e1_train) / np.linalg.norm(y_train_all_np)

        # 测试误差计算（全域）
        y_pred_test_np = np.zeros_like(x_test_np)
        y_pred_test_np[x_test_left_indices] = model_left(x_test[x_test_left_mask]).detach().cpu().numpy().squeeze()
        y_pred_test_np[x_test_right_indices] = model_right(x_test[x_test_right_mask]).detach().cpu().numpy().squeeze()
        e1_test = y_test_exact_np - y_pred_test_np
        mse1_test = np.mean(e1_test ** 2)
        L2_rel_error_test = np.linalg.norm(e1_test) / np.linalg.norm(y_test_exact_np)

    # 保存结果
    results_list.append([
        x_dim,
        basis_num_val,
        mse1_train, L2_rel_error_train,
        mse1_test, L2_rel_error_test,
        train_time_left, train_time_right,
        train_time_both, train_time_single_max
    ])

    print(f'basis_num={basis_num_val:4d}, test_rel_l2={L2_rel_error_test:.6e}, train_time_left={train_time_left:.2f}s, train_time_right={train_time_right:.2f}s, train_time_both={train_time_both:.2f}s, train_time_single_max={train_time_single_max:.2f}s')

# 保存结果到CSV
with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test',
                     'train_time_left(s)', 'train_time_right(s)', 'train_time_both(s)', 'train_time_single_max(s)'])
    writer.writerows(results_list)

print(f'\n结果已保存到: {csv_filename}')
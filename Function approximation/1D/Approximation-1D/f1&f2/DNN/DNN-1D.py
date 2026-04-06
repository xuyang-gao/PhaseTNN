# Xuyang Gao  2026.4.5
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
def exact_y(x):
    return (1 - 0.5 * (x**2)) * np.cos(30 * (x + 0.5 * (x**3)))
    # return np.sin(2*x+1) + 0.2 * np.exp(1.3 * x)
    # return x * np.sin(100 * x)

# ===================== parameters =====================
Xi, Xf = -1, 1
N_train = 1001
N_test = 8000
# DNN parameters
x_dim = 1
basis_num_range = np.arange(10100, 10101, 100)
hidden = 1  # number of hidden layers
epochs = 10000  # training epochs
lr = 0.001  # learning rate
gamma = 0.7  # learning rate decay factor
step_size = 2000  # learning rate decay step

# ===================== training data =====================
x_train_np = np.linspace(Xi, Xf, N_train)
x_train = torch.from_numpy(x_train_np).unsqueeze(1).to(device)
y_exact = torch.from_numpy(exact_y(x_train_np)).unsqueeze(1).to(device)

# ===================== testing data =====================
x_test_np = np.linspace(Xi, Xf, N_test)
x_test = torch.from_numpy(x_test_np).unsqueeze(1).to(device)
y_test = torch.from_numpy(exact_y(x_test_np)).unsqueeze(1).to(device)

# ===================== main program =====================
results_list = []  # 存储所有basis_num的结果

print(f'\n开始遍历basis_num: {basis_num_range}\n')

for basis_num_val in basis_num_range:
    # 创建模型
    model = FCNet(input_dim=x_dim, output_dim=1, width=basis_num_val, hidden=hidden, use_bias=True)
    model = model.double()
    
    # 训练模型
    train_start = time.time()
    model = train_dnn(model, x_train, y_exact, epochs, lr, step_size, gamma, device)
    train_end = time.time()
    train_time = train_end - train_start
    
    # 训练误差计算
    model.eval()
    with torch.no_grad():
        y_pred_train = model(x_train)
        y_true_train_np = exact_y(x_train_np)
        y_pred_train_np = y_pred_train.detach().cpu().numpy().squeeze()
        e1_train = y_true_train_np - y_pred_train_np
        mse1_train = np.mean(e1_train ** 2)
        L2_rel_error_train = np.linalg.norm(e1_train) / np.linalg.norm(y_true_train_np)

        # 测试误差计算
        y_pred_test = model(x_test)
        y_true_test_np = exact_y(x_test_np)
        y_pred_test_np = y_pred_test.detach().cpu().numpy().squeeze()
        e1_test = y_true_test_np - y_pred_test_np
        mse1_test = np.mean(e1_test ** 2)
        L2_rel_error_test = np.linalg.norm(e1_test) / np.linalg.norm(y_true_test_np)

    # 保存结果
    results_list.append([
        x_dim,  # 维度
        basis_num_val,
        mse1_train, L2_rel_error_train,  # 训练误差
        mse1_test, L2_rel_error_test,    # 测试误差
        train_time                       # 训练时间（秒）
    ])

    print(f'basis_num={basis_num_val:4d}, test_rel_l2={L2_rel_error_test:.6e}, train_time={train_time:.2f}s')

# 保存结果到CSV
with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test', 'train_time'])
    writer.writerows(results_list)

print(f'\n结果已保存到: {csv_filename}')
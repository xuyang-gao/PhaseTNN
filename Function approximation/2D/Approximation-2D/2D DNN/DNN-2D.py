# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import numpy as np
import time
import csv

# CSV文件名设置
csv_filename = 'DNN-2D-results.csv'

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


def train_dnn(model, x_train, y_exact, epochs, lr, step_size, gamma, device, batch_size=10101):
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    lr_scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

    model.train()
    n_samples = len(x_train)
    
    for epoch in range(epochs):
        # 分批训练
        indices = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            batch_indices = indices[i:i + batch_size]
            x_batch = x_train[batch_indices]
            y_batch = y_exact[batch_indices]
            
            optimizer.zero_grad()
            y_pred = model(x_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
        
        lr_scheduler.step()
        
        # 每1000步打印一次结果
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item()}, LR: {lr_scheduler.get_last_lr()[0]}")

    return model


def predict_in_batches(model, data_tensor, batch_size=10101):
    """分批推理，避免一次性送入过多样本导致内存溢出。"""
    outputs = []
    model.eval()
    with torch.no_grad():
        for idx in range(0, len(data_tensor), batch_size):
            batch = data_tensor[idx:idx + batch_size]
            batch_pred = model(batch).detach().cpu().numpy().squeeze()
            outputs.append(batch_pred)
    return np.concatenate(outputs)


######################################################### main #########################################################
# ===================== functions =====================
def exact_y(x):
    """二元函数 x1 + x2"""
    x1, x2 = x[:, 0], x[:, 1]
    return ((1 - 0.5 * (x1**2)) * np.cos(20 * (x1 + 0.5 * (x1 ** 3)))) * ((1 - 0.5 * (x2**2)) * np.cos(20 * (x2 + 0.5 * (x2 ** 3))))
    # return x1 * np.cos(2 * np.pi * 5 * (x1 + x2)) + (x1 * x2) ** 3 + np.exp(np.sin(7 * x1 * x2))

# ===================== parameters =====================
Xi, Xf = -1, 1
N_train = 40401
N_test = 90000
# DNN parameters
x_dim = 2
basis_num_range = [100000]
hidden = 1  # number of hidden layers
epochs = 10000  # training epochs
lr = 0.001  # learning rate
gamma = 0.7  # learning rate decay factor
step_size = 2000  # learning rate decay step

# ===================== training data =====================
x1 = np.linspace(Xi, Xf, int(np.sqrt(N_train)))
x2 = np.linspace(Xi, Xf, int(np.sqrt(N_train)))
X1, X2 = np.meshgrid(x1, x2)
x_train_np = np.column_stack([X1.ravel(), X2.ravel()])
x_train = torch.from_numpy(x_train_np).to(device)
y_exact = torch.from_numpy(exact_y(x_train_np)).unsqueeze(1).to(device)

# ===================== testing data =====================
x1_test = np.linspace(Xi, Xf, int(np.sqrt(N_test)))
x2_test = np.linspace(Xi, Xf, int(np.sqrt(N_test)))
X1_test, X2_test = np.meshgrid(x1_test, x2_test)
x_test_np = np.column_stack([X1_test.ravel(), X2_test.ravel()])
x_test = torch.from_numpy(x_test_np).to(device)
y_test_exact = torch.from_numpy(exact_y(x_test_np)).unsqueeze(1).to(device)

# ===================== main program =====================
results_list = []  # 存储所有basis_num的结果

print(f'\n开始遍历basis_num: {basis_num_range}\n')

for basis_num_val in basis_num_range:
    # 创建模型
    model = FCNet(input_dim=x_dim, output_dim=1, width=basis_num_val, hidden=hidden, use_bias=True)
    model = model.double()
    
    # 训练模型
    train_start = time.time()
    model = train_dnn(model, x_train, y_exact, epochs, lr, step_size, gamma, device, batch_size=10101)
    train_end = time.time()
    train_time = train_end - train_start
    
    # 训练误差计算
    model.eval()
    y_true_train_np = exact_y(x_train_np)
    y_pred_train_np = predict_in_batches(model, x_train, batch_size=10101)
    e1_train = y_true_train_np - y_pred_train_np
    mse1_train = np.mean(e1_train ** 2)
    L2_rel_error_train = np.linalg.norm(e1_train) / np.linalg.norm(y_true_train_np)

    # 测试误差计算
    y_true_test_np = exact_y(x_test_np)
    y_pred_test_np = predict_in_batches(model, x_test, batch_size=10101)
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

    print(f"\nSingle DNN of 2D problem：")
    print(f"维度: {x_dim}, basis_num={basis_num_val}")
    print("=== 训练误差 ===")
    print(f"MSE_DNN_train: {mse1_train}")
    print(f"相对L2误差_DNN_train: {L2_rel_error_train}")
    print("=== 测试误差 ===")
    print(f"MSE_DNN_test: {mse1_test}")
    print(f"相对L2误差_DNN_test: {L2_rel_error_test}")
    print(f"训练时间: {train_time:.2f}秒")

# 保存结果到CSV
with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test', 'train_time'])
    writer.writerows(results_list)

print(f'\n结果已保存到: {csv_filename}')
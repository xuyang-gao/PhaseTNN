# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.integrate import trapz
import csv
csv_filename = 'TNN-2D-20260207.csv'

torch.set_default_dtype(torch.float64)
device = torch.device('cpu')
print(f"Current Device: {device}")

################################################### Transnet ###########################################################
class TransNet(nn.Module):
    def __init__(self, x_dim, basis_num):
        super(TransNet, self).__init__()
        self.basis_num = basis_num
        self.net = torch.nn.Sequential(nn.Linear(x_dim, basis_num, bias=True), nn.Tanh(),
                                       nn.Linear(basis_num, 1, bias=True))
        self.grad_false()

    def forward(self, x):
        return self.net(x)

    def init_wb(self, weight, b):
        self.net[0].weight.data = torch.from_numpy(weight)
        self.net[0].bias.data = torch.from_numpy(b)

    def apply_sol(self, coef_sol):
        self.net[2].weight.data = torch.tensor(coef_sol[1:].reshape(1, self.basis_num))
        self.net[2].bias.data = torch.tensor(coef_sol[0]).unsqueeze(0)

    def grad_false(self):
        self.net[0].weight.requires_grad = False
        self.net[0].bias.requires_grad = False
        self.net[2].weight.requires_grad = False
        self.net[2].bias.requires_grad = False

class PreBasis():
    def __init__(self, x_dim, basis_num, radius, shape, loc=0, scale=1):
        self.basis_num = basis_num
        self.x_dim = x_dim
        self.radius = radius
        self.shape = shape
        self.m = loc
        self.d = scale
        self.weight, self.b = self.get_basis()
        # self.acc = lambda x: np.maximum(x, 0)
        self.acc = np.tanh
        self.coef_sol = None

    def assemble_A(self, inp):
        # inp: (x_dim,N)
        # weight: (basis_num, x_dim)
        A1 = self.weight @ inp + self.b.reshape(-1, 1)
        A1 = self.acc(A1)
        A = np.concatenate((np.ones((1, inp.shape[1])), A1), axis=0)
        return A.T

    def get_basis(self):
        np.random.seed(0)
        # nd random unit vectors
        weight = np.random.normal(self.m, self.d, size=(self.basis_num, self.x_dim))
        weight = weight / np.sqrt(np.sum(weight ** 2, axis=1, keepdims=True))
        # random loc in [-1,1]^n
        # b = np.linspace(0, 1, basis_num)*radius
        b = np.random.rand(self.basis_num) * self.radius
        return weight * self.shape, b * self.shape

    def slover(self, inp, target):
        A = self.assemble_A(inp)
        coef_sol, res = np.linalg.lstsq(A, target, rcond=None)[:2]
        self.coef_sol = coef_sol


########################################################################################################################
def predict_in_batches(model, data_tensor, batch_size=10000):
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
    # return x1 * np.cos(2 * np.pi * 5 * (x1 + x2)) + (x1 * x2) ** 3 + np.exp(np.sin(7 * x1 * x2))
    return ((1 - 0.5 * (x1**2)) * np.cos(20 * (x1 + 0.5 * (x1 ** 3)))) * ((1 - 0.5 * (x2**2)) * np.cos(20 * (x2 + 0.5 * (x2 ** 3))))

# ===================== parameters =====================
Xi, Xf = -1, 1
N_train = 40401
N_test = 90000
# transnet parameters
x_dim     = 2
locs = [0,0,0,0]
scales = [1,1,1,1]
iters = 1
num_shape = 1
radius = [1.5]
basis_num_range = [100000]
shape_range = np.arange(6, 31, 4)
s = 1
USE_NN = True
# USE_NN = False

# ===================== data =====================
x1 = np.linspace(Xi, Xf, int(np.sqrt(N_train)))
x2 = np.linspace(Xi, Xf, int(np.sqrt(N_train)))
X1, X2 = np.meshgrid(x1, x2)
x_train_np = np.column_stack([X1.ravel(), X2.ravel()])
x_train = torch.from_numpy(x_train_np).to(device)
y_exact = torch.from_numpy(exact_y(x_train_np)).unsqueeze(1).to(device)

# 测试集数据
x1_test = np.linspace(Xi, Xf, int(np.sqrt(N_test)))
x2_test = np.linspace(Xi, Xf, int(np.sqrt(N_test)))
X1_test, X2_test = np.meshgrid(x1_test, x2_test)
x_test_np = np.column_stack([X1_test.ravel(), X2_test.ravel()])
x_test = torch.from_numpy(x_test_np).to(device)
y_test_exact = torch.from_numpy(exact_y(x_test_np)).unsqueeze(1).to(device)


# ===================== main program =====================
time_begin = time.time()
results_list = []

for basis_num_val in basis_num_range:
    for shape_val in shape_range:

        x_train_trans = x_train.cpu().numpy().T  # (2, N)
        y_train_trans = y_exact.cpu().numpy().squeeze()  # (N,)

        Basis = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_val, loc=locs[0], scale=scales[0])
        Basis.slover(x_train_trans, y_train_trans)
        model_trans = TransNet(x_dim, basis_num_val)
        model_trans.init_wb(Basis.weight, Basis.b)
        model_trans.apply_sol(Basis.coef_sol)
        model_trans = model_trans.double().to(device)

        # 训练误差计算
        y_true_train_np = exact_y(x_train_np)
        y_pred_train_np = predict_in_batches(model_trans, x_train, batch_size=10000)
        e1_train_trans = y_true_train_np - y_pred_train_np
        mse1_train_trans = np.mean(e1_train_trans ** 2)
        rmse1_train_trans = np.sqrt(mse1_train_trans)
        L2_rel_error_train_trans = np.linalg.norm(e1_train_trans) / np.linalg.norm(y_true_train_np)

        # 测试误差计算
        y_true_test_np = exact_y(x_test_np)
        y_pred_test_np = predict_in_batches(model_trans, x_test, batch_size=10000)
        e1_test_trans = y_true_test_np - y_pred_test_np
        mse1_test_trans = np.mean(e1_test_trans ** 2)
        rmse1_test_trans = np.sqrt(mse1_test_trans)
        L2_rel_error_test_trans = np.linalg.norm(e1_test_trans) / np.linalg.norm(y_true_test_np)

        print("\nSingle Transnet of 2D problem：")
        print(f"维度: {x_dim}, shape={shape_val}, basis_num={basis_num_val}")
        print("=== 训练误差 ===")
        print(f"MSE_Transnet_train: {mse1_train_trans}")
        print(f"RMSE_Transnet_train: {rmse1_train_trans}")
        print(f"相对L2误差_Transnet_train: {L2_rel_error_train_trans}")
        print("=== 测试误差 ===")
        print(f"MSE_Transnet_test: {mse1_test_trans}")
        print(f"RMSE_Transnet_test: {rmse1_test_trans}")
        print(f"相对L2误差_Transnet_test: {L2_rel_error_test_trans}")

        results_list.append([
            x_dim,  # 新增维度
            basis_num_val, shape_val,
            mse1_train_trans, L2_rel_error_train_trans,  # 训练误差
            mse1_test_trans, L2_rel_error_test_trans     # 测试误差
        ])


with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'shape', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test'])
    writer.writerows(results_list)

time_end = time.time()
print(f"运行时间：{time_end - time_begin:.2f}秒")
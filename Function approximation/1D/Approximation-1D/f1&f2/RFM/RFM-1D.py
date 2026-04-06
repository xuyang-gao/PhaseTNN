# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import numpy as np
import time
import csv

csv_filename = 'RFM_results.csv'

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
    def __init__(self, x_dim, basis_num, a=1, b=1):
        self.basis_num = basis_num
        self.x_dim = x_dim
        self.a = a
        self.b = b
        self.weight, self.bias = self.get_basis()
        self.acc = np.tanh
        self.coef_sol = None

    def assemble_A(self, inp):
        # inp: (x_dim,N)
        # weight: (basis_num, x_dim)
        A1 = self.weight @ inp + self.bias.reshape(-1, 1)
        A1 = self.acc(A1)
        A = np.concatenate((np.ones((1, inp.shape[1])), A1), axis=0)
        return A.T

    def get_basis(self):
        # 使用均匀分布的初始化方式
        # weight:   (basis_num, x_dim)
        # bias:     (basis_num)
        basis_num = self.basis_num
        x_dim = self.x_dim
        W0 = (np.random.rand(basis_num, x_dim) * 2 - 1) * self.a
        b0 = (np.random.rand(basis_num) * 2 - 1) * self.b
        return W0, b0

    def slover(self, inp, target):
        A = self.assemble_A(inp)
        coef_sol, res = np.linalg.lstsq(A, target, rcond=None)[:2]
        self.coef_sol = coef_sol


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
# transnet parameters
x_dim = 1
basis_num = 100000
ab_range = np.arange(2, 201, 2)

# ===================== training data =====================
x_train_np = np.linspace(Xi, Xf, N_train)
x_train = torch.from_numpy(x_train_np).unsqueeze(1).to(device)
y_exact = torch.from_numpy(exact_y(x_train_np)).unsqueeze(1).to(device)

# ===================== testing data =====================
x_test_np = np.linspace(Xi, Xf, N_test)
x_test = torch.from_numpy(x_test_np).unsqueeze(1).to(device)
y_test = torch.from_numpy(exact_y(x_test_np)).unsqueeze(1).to(device)

# ===================== main program =====================
time_begin = time.time()
time_tuning_start = time.time()
results_list = []

print(f'\n开始遍历范围参数a=b: {ab_range}\n')

for ab_val in ab_range:
    time_start_ab = time.time()

    x_train_trans = x_train.cpu().numpy().T  # (x_dim, N)
    y_train_trans = y_exact.cpu().numpy().squeeze()  # (N,)

    Basis = PreBasis(x_dim, basis_num, a=ab_val, b=ab_val)
    Basis.slover(x_train_trans, y_train_trans)
    model_trans = TransNet(x_dim, basis_num)
    model_trans.init_wb(Basis.weight, Basis.bias)
    model_trans.apply_sol(Basis.coef_sol)
    model_trans = model_trans.double().to(device)

    # 训练误差计算
    y_true_train_np = exact_y(x_train_np)
    y_pred_train_np = model_trans(x_train).detach().cpu().numpy().squeeze()
    e1_train_trans = y_true_train_np - y_pred_train_np
    mse1_train_trans = np.mean(e1_train_trans ** 2)
    L2_rel_error_train_trans = np.linalg.norm(e1_train_trans) / np.linalg.norm(y_true_train_np)

    # 测试误差计算
    y_true_test_np = exact_y(x_test_np)
    y_pred_test_np = model_trans(x_test).detach().cpu().numpy().squeeze()
    e1_test_trans = y_true_test_np - y_pred_test_np
    mse1_test_trans = np.mean(e1_test_trans ** 2)
    L2_rel_error_test_trans = np.linalg.norm(e1_test_trans) / np.linalg.norm(y_true_test_np)

    # 计算当前ab值的运行时间
    time_end_ab = time.time()
    time_elapsed = time_end_ab - time_start_ab

    # 保存结果
    results_list.append([
        x_dim,
        basis_num,
        ab_val,
        mse1_train_trans, L2_rel_error_train_trans,
        mse1_test_trans, L2_rel_error_test_trans,
        time_elapsed
    ])
    
    print(f'a=b={ab_val:3d}, test_rel_l2={L2_rel_error_test_trans:.6e}, time={time_elapsed:.4f}s')

time_tuning_end = time.time()
time_tuning_total = time_tuning_end - time_tuning_start

for row in results_list:
    row.append(time_tuning_total)

best_result = min(results_list, key=lambda x: x[6])

print('\n' + '=' * 80)
print('最优结果（最小test_rel_l2）:')
print('=' * 80)
print(f'最优a=b值: {best_result[2]}')
print(f'MSE_train: {best_result[3]:.6e}')
print(f'L2_rel_error_train: {best_result[4]:.6e}')
print(f'MSE_test: {best_result[5]:.6e}')
print(f'L2_rel_error_test: {best_result[6]:.6e}')
print(f'单次时间: {best_result[7]:.4f}s')
print(f'调参总时间: {time_tuning_total:.2f}s')

with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'a=b', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test', 'time(s)', 'tuning_time(s)'])
    writer.writerows(results_list)

print(f'\n所有结果已保存到: {csv_filename}')

time_end = time.time()
print(f"\n总运行时间：{time_end - time_begin:.2f}秒")
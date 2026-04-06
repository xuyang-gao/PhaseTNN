# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import numpy as np
import time
import csv
csv_filename = 'CPTNN7-2.csv'

torch.set_default_dtype(torch.float64)
device = torch.device('cpu')
print(f"Current Device: {device}")


################################################### Transnet ###########################################################
class TransNet(nn.Module):
    def __init__(self, x_dim, basis_num, m_groups, frequencies):
        super(TransNet, self).__init__()
        self.x_dim = x_dim
        self.basis_num = basis_num  # 每组神经元数 n
        self.m_groups = m_groups  # 组数 m
        self.total_basis_num = basis_num * m_groups  # 总神经元数
        self.frequencies = frequencies  # 频率列表 f_j
        # 保持原始网络结构：第一层 + Tanh + 第二层线性层
        self.net = torch.nn.Sequential(nn.Linear(x_dim, self.total_basis_num, bias=True), nn.Tanh(),
                                       nn.Linear(self.total_basis_num, 1, bias=True))
        self.grad_false()

    def forward(self, x):
        # x: (N, x_dim)
        # 计算隐藏层输出: σ(w_i x + b_i)
        hidden = self.net[0](x)  # (N, total_basis_num)
        hidden = self.net[1](hidden)  # Tanh: (N, total_basis_num)
        
        # 将隐藏层分成 m 组，每组一半乘以cos，另一半乘以sin
        trig_features = []
        
        for j in range(self.m_groups):
            start_idx = j * self.basis_num
            end_idx = (j + 1) * self.basis_num
            group_hidden = hidden[:, start_idx:end_idx]  # (N, basis_num)
            
            # 计算 x 值
            x_squeezed = x.squeeze(1) if self.x_dim == 1 else x  # (N,) or (N, x_dim)
            x_vals = x_squeezed  # (N,)

            # 计算 cos(2π * f_j * x) 和 sin(2π * f_j * x)
            cos_val = torch.cos(2 * np.pi * self.frequencies[j] * x_vals)  # (N,)
            sin_val = torch.sin(2 * np.pi * self.frequencies[j] * x_vals)  # (N,)
            
            # 将基函数分成两半：前一半乘以cos，后一半乘以sin
            half_num = self.basis_num // 2
            cos_hidden = cos_val.unsqueeze(1) * group_hidden[:, :half_num]  # (N, half_num)
            sin_hidden = sin_val.unsqueeze(1) * group_hidden[:, half_num:]  # (N, basis_num - half_num)
            
            # 拼接cos和sin部分
            trig_features.append(torch.cat([cos_hidden, sin_hidden], dim=1))  # (N, basis_num)
        
        # 拼接所有组的特征
        trig_features = torch.cat(trig_features, dim=1)  # (N, total_basis_num)
        
        # 通过最后一层线性层得到输出
        output = self.net[2](trig_features)  # (N, 1)
        return output

    def init_wb(self, weight, b):
        self.net[0].weight.data = torch.from_numpy(weight)
        self.net[0].bias.data = torch.from_numpy(b)

    def apply_sol(self, coef_sol):
        # 将最小二乘求解的系数设置到最后一层线性层
        # coef_sol[0] 是偏置项，coef_sol[1:] 是权重
        self.net[2].weight.data = torch.tensor(coef_sol[1:].reshape(1, self.total_basis_num))
        self.net[2].bias.data = torch.tensor(coef_sol[0]).unsqueeze(0)

    def grad_false(self):
        self.net[0].weight.requires_grad = False
        self.net[0].bias.requires_grad = False
        self.net[2].weight.requires_grad = False
        self.net[2].bias.requires_grad = False

class PreBasis():
    def __init__(self, x_dim, basis_num, radius, shape, m_groups, frequencies, loc=0, scale=1):
        self.basis_num = basis_num  # 每组神经元数 n
        self.x_dim = x_dim
        self.radius = radius
        self.shape = shape
        self.m = loc
        self.d = scale
        self.m_groups = m_groups  # 组数 m
        self.total_basis_num = basis_num * m_groups  # 总神经元数
        self.frequencies = frequencies  # 频率列表 f_j
        self.weight, self.b = self.get_basis()
        # self.acc = lambda x: np.maximum(x, 0)
        self.acc = np.tanh
        self.coef_sol = None

    def assemble_A(self, inp):
        # inp: (x_dim, N)
        # weight: (total_basis_num, x_dim)
        N = inp.shape[1]
        A1 = self.weight @ inp + self.b.reshape(-1, 1)  # (total_basis_num, N)
        A1 = self.acc(A1)  # σ(w_i x + b_i)
        
        # 将神经元分成 m 组，每组一半乘以cos，另一半乘以sin
        A_list = [np.ones((1, N))]  # 偏置项
        
        for j in range(self.m_groups):
            start_idx = j * self.basis_num
            end_idx = (j + 1) * self.basis_num
            group_A1 = A1[start_idx:end_idx, :]  # (basis_num, N)

            x_vals = inp[0, :]  # (N,)

            # 计算 cos(2π * f_j * x) 和 sin(2π * f_j * x)
            cos_val = np.cos(2 * np.pi * self.frequencies[j] * x_vals)  # (N,)
            sin_val = np.sin(2 * np.pi * self.frequencies[j] * x_vals)  # (N,)
            
            # 将基函数分成两半：前一半乘以cos，后一半乘以sin
            half_num = self.basis_num // 2
            for i in range(half_num):
                # 前一半：cos(2π * f_j * x) * σ(w_i x + b_i)
                basis_func = cos_val * group_A1[i, :]  # (N,)
                A_list.append(basis_func.reshape(1, -1))  # reshape为(1, N)
            
            for i in range(half_num, self.basis_num):
                # 后一半：sin(2π * f_j * x) * σ(w_i x + b_i)
                basis_func = sin_val * group_A1[i, :]  # (N,)
                A_list.append(basis_func.reshape(1, -1))  # reshape为(1, N)
        
        A = np.concatenate(A_list, axis=0)  # (1 + total_basis_num, N)
        return A.T  # (N, 1 + total_basis_num)

    def get_basis(self):
        np.random.seed(0)
        # nd random unit vectors
        weight = np.random.normal(self.m, self.d, size=(self.total_basis_num, self.x_dim))
        weight = weight / np.sqrt(np.sum(weight ** 2, axis=1, keepdims=True))
        b = np.random.rand(self.total_basis_num) * self.radius
        return weight * self.shape, b * self.shape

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
x_dim     = 1
locs = [0,0,0,0]
scales = [1,1,1,1]
iters = 1
num_shape = 1
radius = [1.5]
basis_num_range = [4]  # 每组神经元的个数必须为偶数，一半乘cos，一半乘sin。    基函数总数为 basis_num * m_groups
shape_range = np.arange(2, 3, 2)
m_groups_range = np.arange(250, 251, 25)

# ===================== data =====================
x_train_np = np.linspace(Xi, Xf, N_train)
x_train = torch.from_numpy(x_train_np).unsqueeze(1).to(device)
y_exact = torch.from_numpy(exact_y(x_train_np)).unsqueeze(1).to(device)

# ===================== data =====================
x_test_np = np.linspace(Xi, Xf, N_test)
x_test = torch.from_numpy(x_test_np).unsqueeze(1).to(device)
y_test = torch.from_numpy(exact_y(x_test_np)).unsqueeze(1).to(device)

# ===================== main program =====================
time_begin = time.time()
results_list = []

for basis_num_val in basis_num_range:
    for m_groups_val in m_groups_range:
        # 记录当前basis的开始时间
        time_start_basis = time.time()
        
        # 为每个组数计算对应的频率
        frequencies = np.linspace(0, 20, m_groups_val)
        print(f'\nbasis_num={basis_num_val}, m_groups={m_groups_val}, frequencies: {frequencies}')
        
        for shape_val in shape_range:

            x_train_trans = x_train.cpu().numpy().T  # (x_dim, N)
            y_train_trans = y_exact.cpu().numpy().squeeze()  # (N,)

            Basis = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_val, 
                            m_groups=m_groups_val, frequencies=frequencies,
                            loc=locs[0], scale=scales[0])
            Basis.slover(x_train_trans, y_train_trans)
            model_trans = TransNet(x_dim, basis_num_val, m_groups_val, frequencies)
            model_trans.init_wb(Basis.weight, Basis.b)
            model_trans.apply_sol(Basis.coef_sol)
            model_trans = model_trans.double().to(device)

            # 训练误差计算
            y_true_train_np = exact_y(x_train_np)
            y_pred_train_np = model_trans(x_train).detach().cpu().numpy().squeeze()
            e1_train_trans = y_true_train_np - y_pred_train_np
            mse1_train_trans = np.mean(e1_train_trans ** 2)
            rmse1_train_trans = np.sqrt(mse1_train_trans)
            L2_rel_error_train_trans = np.linalg.norm(e1_train_trans) / np.linalg.norm(y_true_train_np)

            # 测试误差计算
            y_true_test_np = exact_y(x_test_np)
            y_pred_test_np = model_trans(x_test).detach().cpu().numpy().squeeze()
            e1_test_trans = y_true_test_np - y_pred_test_np
            mse1_test_trans = np.mean(e1_test_trans ** 2)
            rmse1_test_trans = np.sqrt(mse1_test_trans)
            L2_rel_error_test_trans = np.linalg.norm(e1_test_trans) / np.linalg.norm(y_true_test_np)

            # 计算当前basis的运行时间
            time_end_basis = time.time()
            time_elapsed = time_end_basis - time_start_basis

            print("\nCoupled Phase TNN (with sin/cos)：")
            print(f"维度: {x_dim}, shape={shape_val}, basis_num_per_group={basis_num_val}, m_groups={m_groups_val}, total_basis_num={basis_num_val * m_groups_val}")
            print("=== 训练误差 ===")
            print(f"MSE_Transnet_train: {mse1_train_trans}")
            print(f"RMSE_Transnet_train: {rmse1_train_trans}")
            print(f"相对L2误差_Transnet_train: {L2_rel_error_train_trans}")
            print("=== 测试误差 ===")
            print(f"MSE_Transnet_test: {mse1_test_trans}")
            print(f"RMSE_Transnet_test: {rmse1_test_trans}")
            print(f"相对L2误差_Transnet_test: {L2_rel_error_test_trans}")
            print(f"运行时间: {time_elapsed:.4f}秒")

            results_list.append([
                x_dim,
                basis_num_val, m_groups_val, shape_val,
                L2_rel_error_train_trans,  # 训练误差
                L2_rel_error_test_trans,    # 测试误差
                time_elapsed  # 运行时间（秒）
            ])


with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'm_groups', 'shape', 'L2_rel_error_train', 'L2_rel_error_test', 'time(s)'])
    writer.writerows(results_list)

time_end = time.time()
print(f"总运行时间：{time_end - time_begin:.2f}秒")
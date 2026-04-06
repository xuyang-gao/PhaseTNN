# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.integrate import trapz
import csv
csv_filename = 'CPTNN-2D_traverse_m_groups.csv'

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
            
            # 使用 (j1, j2) 频率对，计算 j1*x1 + j2*x2
            j1, j2 = self.frequencies[j]  # (j1, j2) 频率对
            x_vals = j1 * x[:, 0] + j2 * x[:, 1]  # (N,)
            
            # 计算 cos(2π * (j1*x1 + j2*x2)) 和 sin(2π * (j1*x1 + j2*x2))
            cos_val = torch.cos(2 * np.pi * x_vals)  # (N,)
            sin_val = torch.sin(2 * np.pi * x_vals)  # (N,)
            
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
        # 构建矩阵 A，每列对应一个样本，每行对应一个基函数（包含三角函数）
        A_list = [np.ones((1, N))]  # 偏置项
        
        for j in range(self.m_groups):
            start_idx = j * self.basis_num
            end_idx = (j + 1) * self.basis_num
            group_A1 = A1[start_idx:end_idx, :]  # (basis_num, N)
            
            # 使用 (j1, j2) 频率对，计算 j1*x1 + j2*x2
            j1, j2 = self.frequencies[j]  # (j1, j2) 频率对
            x_vals = j1 * inp[0, :] + j2 * inp[1, :]  # (N,)
            
            # 计算 cos(2π * (j1*x1 + j2*x2)) 和 sin(2π * (j1*x1 + j2*x2))
            cos_val = np.cos(2 * np.pi * x_vals)  # (N,)
            sin_val = np.sin(2 * np.pi * x_vals)  # (N,)
            
            # 将基函数分成两半：前一半乘以cos，后一半乘以sin
            half_num = self.basis_num // 2
            for i in range(half_num):
                # 前一半：cos(2π * (j1*x1 + j2*x2)) * σ(w_i x + b_i)
                basis_func = cos_val * group_A1[i, :]  # (N,)
                A_list.append(basis_func.reshape(1, -1))  # reshape为(1, N)
            
            for i in range(half_num, self.basis_num):
                # 后一半：sin(2π * (j1*x1 + j2*x2)) * σ(w_i x + b_i)
                basis_func = sin_val * group_A1[i, :]  # (N,)
                A_list.append(basis_func.reshape(1, -1))  # reshape为(1, N)
        
        A = np.concatenate(A_list, axis=0)  # (1 + total_basis_num, N)
        return A.T  # (N, 1 + total_basis_num)

    def get_basis(self):
        np.random.seed(0)
        # nd random unit vectors
        weight = np.random.normal(self.m, self.d, size=(self.total_basis_num, self.x_dim))
        weight = weight / np.sqrt(np.sum(weight ** 2, axis=1, keepdims=True))
        # random loc in [-1,1]^n
        # b = np.linspace(0, 1, total_basis_num)*radius
        b = np.random.rand(self.total_basis_num) * self.radius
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
    x1, x2 = x[:, 0], x[:, 1]
    # return ((1 - 0.5 * (x1**2)) * np.cos(20 * (x1 + 0.5 * (x1 ** 3)))) * ((1 - 0.5 * (x2**2)) * np.cos(20 * (x2 + 0.5 * (x2 ** 3))))

    return x1 * np.cos(2 * np.pi * 5 * (x1 + x2)) + (x1 * x2) ** 3 + np.exp(np.sin(7 * x1 * x2))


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
basis_num_range = [4]  # 每组神经元的个数必须为偶数，一半乘cos，一半乘sin。    基函数总数为 basis_num * m_groups
shape_range = np.arange(2, 3, 2)  # 只测试一个shape值
# 遍历不同的组数：10², 15², 20², 25², 30², 35²
# m_groups_sqrt_range = np.arange(10, 36, 5)  # [10, 15, 20, 25, 30, 35]
m_groups_sqrt_range = np.arange(50, 51, 5)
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

print(x_train.shape)
print(x_test.shape)


# ===================== main program =====================
time_begin = time.time()
results_list = []


for basis_num_val in basis_num_range:
    for m_groups_sqrt in m_groups_sqrt_range:
        # 为每个组数计算对应的频率对 (j1, j2)
        # m_groups_sqrt 是每个方向的频率数，总组数为 m_groups_sqrt²
        j1_vals = np.linspace(-10, 10, m_groups_sqrt)
        j2_vals = np.linspace(-10, 10, m_groups_sqrt)
        j_list = [(j1, j2) for j1 in j1_vals for j2 in j2_vals]
        m_groups = len(j_list)  # 组数 m，等于频率对的个数
        frequencies = j_list
        
        print(f'\n{"="*80}')
        print(f'basis_num={basis_num_val}, m_groups_sqrt={m_groups_sqrt}, m_groups={m_groups} ({m_groups_sqrt}²)')
        print(f'总基函数个数: {basis_num_val * m_groups}')
        print(f'频率范围: j1, j2 ∈ [-10, 10], 每个方向{m_groups_sqrt}个频率')
        print(f'j的个数: {m_groups}')
        print(f'频率对列表: {frequencies}')
        print(f'{"="*80}')
        
        for shape_val in shape_range:

            x_train_trans = x_train.cpu().numpy().T  # (2, N)
            y_train_trans = y_exact.cpu().numpy().squeeze()  # (N,)

            # basis_num 现在是每组神经元数，不需要检查整除
            Basis = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_val, 
                            m_groups=m_groups, frequencies=frequencies,
                            loc=locs[0], scale=scales[0])
            Basis.slover(x_train_trans, y_train_trans)
            model_trans = TransNet(x_dim, basis_num_val, m_groups, frequencies)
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

            print("\nCoupled Phase TNN 2D (with sin/cos)：")
            print(f"维度: {x_dim}, shape={shape_val}, basis_num_per_group={basis_num_val}, m_groups={m_groups}, total_basis_num={basis_num_val * m_groups}")
            print("=== 训练误差 ===")
            print(f"MSE_Transnet_train: {mse1_train_trans}")
            print(f"RMSE_Transnet_train: {rmse1_train_trans}")
            print(f"相对L2误差_Transnet_train: {L2_rel_error_train_trans}")
            print("=== 测试误差 ===")
            print(f"MSE_Transnet_test: {mse1_test_trans}")
            print(f"RMSE_Transnet_test: {rmse1_test_trans}")
            print(f"相对L2误差_Transnet_test: {L2_rel_error_test_trans}")

            results_list.append([
                x_dim,
                basis_num_val, m_groups_sqrt, m_groups, shape_val,
                L2_rel_error_train_trans,  # 训练误差
                L2_rel_error_test_trans     # 测试误差
            ])


with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'm_groups_sqrt', 'm_groups', 'shape', 'L2_rel_error_train', 'L2_rel_error_test'])
    writer.writerows(results_list)

time_end = time.time()
print(f"\n{'='*80}")
print(f"运行时间：{time_end - time_begin:.2f}秒")
print(f"结果已保存到: {csv_filename}")
print(f"{'='*80}")
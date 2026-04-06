# Xuyang Gao 2026.3.20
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
freq_max = 40  # 频率范围最大值

# ===================== data =====================
# 训练数据：先在全区间计算精确解，再按分段点切分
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

# ===================== test data =====================
# 测试数据：整个[-1, 1]区间（用于统一评估）
x_test_np = np.linspace(Xi, Xf, N_test)
x_test = torch.from_numpy(x_test_np).unsqueeze(1).to(device)
y_test_exact_np = exact_y(x_test_np)  # 1D numpy array，用于误差计算

x_test_left_mask = x_test_np < 0
x_test_right_mask = x_test_np >= 0
x_test_left_indices = np.where(x_test_left_mask)[0]
x_test_right_indices = np.where(x_test_right_mask)[0]

x_train_left_indices = np.where(x_train_left_mask)[0]
x_train_right_indices = np.where(x_train_right_mask)[0]

# ===================== main program =====================
time_begin = time.time()
results_list = []

for basis_num_val in basis_num_range:
    for m_groups_val in m_groups_range:
        # 记录当前basis的开始时间
        time_start_basis = time.time()
        
        # 为每个组数计算对应的频率
        frequencies = np.linspace(0, freq_max, m_groups_val)
        print(f'\nbasis_num={basis_num_val}, m_groups={m_groups_val}, frequencies: {frequencies}')
        
        for shape_val in shape_range:

            # ========== 训练左侧网络 ==========
            train_time_left_start = time.time()
            x_train_left_trans = x_train_left.cpu().numpy().T  # (x_dim, N_left)
            y_train_left_trans = y_train_left.cpu().numpy().squeeze()  # (N_left,)

            Basis_left = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_val, 
                                 m_groups=m_groups_val, frequencies=frequencies,
                                 loc=locs[0], scale=scales[0])
            Basis_left.slover(x_train_left_trans, y_train_left_trans)
            model_left = TransNet(x_dim, basis_num_val, m_groups_val, frequencies)
            model_left.init_wb(Basis_left.weight, Basis_left.b)
            model_left.apply_sol(Basis_left.coef_sol)
            model_left = model_left.double().to(device)
            train_time_left = time.time() - train_time_left_start

            # ========== 训练右侧网络 ==========
            train_time_right_start = time.time()
            x_train_right_trans = x_train_right.cpu().numpy().T  # (x_dim, N_right)
            y_train_right_trans = y_train_right.cpu().numpy().squeeze()  # (N_right,)

            Basis_right = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_val, 
                                  m_groups=m_groups_val, frequencies=frequencies,
                                  loc=locs[0], scale=scales[0])
            Basis_right.slover(x_train_right_trans, y_train_right_trans)
            model_right = TransNet(x_dim, basis_num_val, m_groups_val, frequencies)
            model_right.init_wb(Basis_right.weight, Basis_right.b)
            model_right.apply_sol(Basis_right.coef_sol)
            model_right = model_right.double().to(device)
            train_time_right = time.time() - train_time_right_start

            # 单侧/双侧训练时间统计
            train_time_both = train_time_left + train_time_right
            train_time_single_max = max(train_time_left, train_time_right)

            # ========== 在整个[-1, 1]区间上统一评估 ==========
            # 预测：拼接左右两侧的输出
            y_pred_test = np.zeros_like(x_test_np)
            
            # 左侧预测
            if len(x_test_left_indices) > 0:
                y_pred_left = model_left(x_test[x_test_left_mask]).detach().cpu().numpy().squeeze()
                y_pred_test[x_test_left_indices] = y_pred_left
            
            # 右侧预测
            if len(x_test_right_indices) > 0:
                y_pred_right = model_right(x_test[x_test_right_mask]).detach().cpu().numpy().squeeze()
                y_pred_test[x_test_right_indices] = y_pred_right
            
            # 计算误差（在整个[-1, 1]区间上统一评估）
            e_test = y_test_exact_np - y_pred_test
            mse_test = np.mean(e_test ** 2)
            rmse_test = np.sqrt(mse_test)
            L2_rel_error_test = np.linalg.norm(e_test) / np.linalg.norm(y_test_exact_np)

            # 训练误差也在整个[-1, 1]区间上统一评估
            y_pred_train = np.zeros_like(x_train_np)
            if len(x_train_left_indices) > 0:
                y_pred_train[x_train_left_indices] = model_left(x_train_left).detach().cpu().numpy().squeeze()
            if len(x_train_right_indices) > 0:
                y_pred_train[x_train_right_indices] = model_right(x_train_right).detach().cpu().numpy().squeeze()
            
            e_train = y_train_all_np - y_pred_train
            mse_train = np.mean(e_train ** 2)
            rmse_train = np.sqrt(mse_train)
            L2_rel_error_train = np.linalg.norm(e_train) / np.linalg.norm(y_train_all_np)

            # 计算当前basis的运行时间
            time_end_basis = time.time()
            time_elapsed = time_end_basis - time_start_basis

            print("\n双CPTNN分段逼近（左右两侧分别训练，整体评估）：")
            print(f"维度: {x_dim}, shape={shape_val}, basis_num_per_group={basis_num_val}, m_groups={m_groups_val}, total_basis_num={basis_num_val * m_groups_val}")
            print("=== 训练误差（整个[-1,1]区间） ===")
            print(f"MSE_train: {mse_train}")
            print(f"RMSE_train: {rmse_train}")
            print(f"相对L2误差_train: {L2_rel_error_train}")
            print("=== 测试误差（整个[-1,1]区间） ===")
            print(f"MSE_test: {mse_test}")
            print(f"RMSE_test: {rmse_test}")
            print(f"相对L2误差_test: {L2_rel_error_test}")
            print(f"运行时间: {time_elapsed:.4f}秒")
            print(f"左侧网络训练时间: {train_time_left:.4f}秒")
            print(f"右侧网络训练时间: {train_time_right:.4f}秒")
            print(f"两侧网络训练总时间: {train_time_both:.4f}秒")
            print(f"单侧网络训练时间最大值: {train_time_single_max:.4f}秒")

            results_list.append([
                x_dim,
                basis_num_val, m_groups_val, shape_val,
                L2_rel_error_train,  # 训练误差
                L2_rel_error_test,    # 测试误差
                time_elapsed,  # 运行时间（秒）
                train_time_left,
                train_time_right,
                train_time_both,
                train_time_single_max
            ])

            # ========== 保存npz文件（参考 CPTNN-变系数类poisson-新真解.py 的风格） ==========
            pointwise_error_test = e_test
            abs_error_test = np.abs(pointwise_error_test)

            npz_filename = f'CPTNN1d_basis{basis_num_val}_mgroups{m_groups_val}_shape{shape_val}.npz'
            save_dict = {
                'fitted_test': y_pred_test,
                'target_test': y_test_exact_np,
                'x_test': x_test_np,
                'pointwise_error_test': pointwise_error_test,
                'abs_error_test': abs_error_test,
                'L2_rel_error_test': L2_rel_error_test,
                'x_dim': x_dim,
                'basis_num': basis_num_val,
                'm_groups': m_groups_val,
                'total_basis_num': basis_num_val * m_groups_val,
                'shape': shape_val,
                'solve_time': time_elapsed,
                'train_time_left': train_time_left,
                'train_time_right': train_time_right,
                'train_time_both': train_time_both,
                'train_time_single_max': train_time_single_max,
                'domain_range': np.array([Xi, Xf]),
                'N_train': N_train,
                'N_test': N_test,
            }
            np.savez_compressed(npz_filename, **save_dict)
            print(f'结果已保存到: {npz_filename}')


with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'm_groups', 'shape', 'L2_rel_error_train', 'L2_rel_error_test', 'time(s)',
                     'train_time_left(s)', 'train_time_right(s)', 'train_time_both(s)', 'train_time_single_max(s)'])
    writer.writerows(results_list)

time_end = time.time()
print(f"总运行时间：{time_end - time_begin:.2f}秒")
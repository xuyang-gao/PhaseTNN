# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import numpy as np
import time
import csv

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Current Device: {device}")

csv_filename = 'result_test20-1.csv'
fj_csv_filename = 'fj_data20-1-2DF2-20260113.csv'


###################################################### other def #######################################################
def G_func(x, Q):
    if isinstance(x, np.ndarray):
        return Q ** 2 * np.sinc(Q * x[:, 0]) * np.sinc(Q * x[:, 1])
    else:
        def torch_sinc(x):
            return torch.where(x == 0, torch.ones_like(x), torch.sin(np.pi * x) / (np.pi * x))

        return Q ** 2 * torch_sinc(Q * x[:, 0]) * torch_sinc(Q * x[:, 1])

# 频移
def freq_shift(integral_trapz, t_array, j, s):
    """频移处理"""
    if isinstance(t_array, np.ndarray):
        phase_factor = np.exp(-1j * 2 * np.pi * s * (j[0] * t_array[:, 0] + j[1] * t_array[:, 1]))
    else:
        phase_factor = torch.exp(-1j * 2 * np.pi * s * (j[0] * t_array[:, 0] + j[1] * t_array[:, 1]))
    return integral_trapz * phase_factor


# 数据归一化
def normalize_data(f_j_real, f_j_imag):
    f_j_real_rms = torch.sqrt(torch.mean(f_j_real ** 2))
    f_j_imag_rms = torch.sqrt(torch.mean(f_j_imag ** 2))
    f_j_real_dnn = f_j_real / f_j_real_rms
    f_j_imag_dnn = f_j_imag / f_j_imag_rms
    return f_j_real_rms, f_j_imag_rms, f_j_real_dnn, f_j_imag_dnn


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
        b = np.random.rand(self.basis_num) * self.radius
        return weight * self.shape, b * self.shape

    def slover(self, inp, target):
        A = self.assemble_A(inp)
        coef_sol, res = np.linalg.lstsq(A, target, rcond=None)[:2]
        self.coef_sol = coef_sol


######################################################### main #########################################################
def exact_y(x):
    x1, x2 = x[:, 0], x[:, 1]

    if isinstance(x, torch.Tensor):
        # return ((1 - 0.5 * (x1 ** 2)) * torch.cos(20 * (x1 + 0.5 * (x1 ** 3)))) * (
                    # (1 - 0.5 * (x2 ** 2)) * torch.cos(20 * (x2 + 0.5 * (x2 ** 3))))
        return x1 * torch.cos(2 * np.pi * 5 * (x1 + x2)) + (x1 * x2) ** 3 + torch.exp(torch.sin(7 * x1 * x2))
    else:
        # return ((1 - 0.5 * (x1 ** 2)) * np.cos(20 * (x1 + 0.5 * (x1 ** 3)))) * (
        #             (1 - 0.5 * (x2 ** 2)) * np.cos(20 * (x2 + 0.5 * (x2 ** 3))))
        return x1 * np.cos(2 * np.pi * 5 * (x1 + x2)) + (x1 * x2) ** 3 + np.exp(np.sin(7 * x1 * x2))

# 2d
def smooth_piecewise_y(x):
    """GPU兼容的平滑分段函数"""
    if isinstance(x, np.ndarray):
        x_np = x
        f = exact_y(x_np)
        abs_x = np.abs(x_np[:, 0])
        abs_y = np.abs(x_np[:, 1])
        penalty_x = np.maximum(0, abs_x - 1) ** 6
        penalty_y = np.maximum(0, abs_y - 1) ** 6
        weight = np.exp(-10 * (penalty_x + penalty_y))
        return f * weight
    else:
        f = exact_y(x)
        if isinstance(f, np.ndarray):
            f = torch.from_numpy(f).to(device)
        abs_x = torch.abs(x[:, 0])
        abs_y = torch.abs(x[:, 1])
        penalty_x = torch.maximum(torch.tensor(0.0, device=device), abs_x - 1) ** 6
        penalty_y = torch.maximum(torch.tensor(0.0, device=device), abs_y - 1) ** 6
        weight = torch.exp(-10 * (penalty_x + penalty_y))
        return f * weight


# ===================== parameters =====================
Xi, Xf = -1, 1
N_train = 40401
# transnet parameters
x_dim = 2
locs = [0, 0, 0, 0]
scales = [1, 1, 1, 1]
iters = 1
num_shape = 1
radius = [1.5]
basis_num_range = [1280]
shape_range = [2]

s = 1
C = 5

Q = 2
j1_vals = range(-40, 41, Q)
j2_vals = range(-40, 41, Q)

j_list = [(j1, j2) for j1 in j1_vals for j2 in j2_vals]
print(f"j的个数: {len(j_list)}")

# j_list = [(0, 0)]
# trapezoidal parameters
N = 1001
trapz_Nx = N
trapz_Ny = N
x_min, x_max = -C, C
y_min, y_max = -C, C

# ===================== data =====================
x1 = np.linspace(Xi, Xf, int(np.sqrt(N_train)))
x2 = np.linspace(Xi, Xf, int(np.sqrt(N_train)))
X1, X2 = np.meshgrid(x1, x2)
x_train_np = np.column_stack([X1.ravel(), X2.ravel()])
x_train = torch.from_numpy(x_train_np).to(device)
y_exact = torch.from_numpy(exact_y(x_train_np)).unsqueeze(1).to(device)
t_array = x_train_np

# ===================== main program =====================
print(j_list)
time_begin = time.time()
results_list = []

# 1. 滤波
for basis_num_val in basis_num_range:
    for shape_val in shape_range:
        final_pred_dict = {}
        final_sum = 0
        fj_save_dict = {}
        print(f"\n==== shape={shape_val}, basis_num={basis_num_val} ====")
        for j in j_list:
            results = []
            # 转换为GPU张量以加速计算
            start_prep = time.time()
            x_grid = np.linspace(x_min, x_max, trapz_Nx)
            y_grid = np.linspace(y_min, y_max, trapz_Ny)
            dx = x_grid[1] - x_grid[0]
            dy = y_grid[1] - y_grid[0]
            prep_time = time.time() - start_prep
            print(f"  网格准备时间: {prep_time:.4f}秒")

            # 创建网格点并移至GPU
            start_data_transfer = time.time()
            Xg, Yg = np.meshgrid(x_grid, y_grid, indexing='ij')
            grid_points_np = np.column_stack([Xg.ravel(), Yg.ravel()])
            grid_points = torch.from_numpy(grid_points_np).to(device)

            # 将t_array转换为GPU张量
            t_array_tensor = torch.from_numpy(t_array).to(device)
            num_t = len(t_array_tensor)

            # 确保所有数据传输完成
            if device.type == 'cuda':
                torch.cuda.synchronize()
            data_transfer_time = time.time() - start_data_transfer
            print(f"  数据传输时间: {data_transfer_time:.4f}秒")

            # 优化内存使用的计算方式 - 使用小批次处理，同时保持精度
            start_computation = time.time()

            # 计算smooth_piecewise_y(grid_points)一次，因为它与t无关
            smooth_vals = smooth_piecewise_y(grid_points)
            if isinstance(smooth_vals, np.ndarray):
                smooth_vals = torch.from_numpy(smooth_vals).to(device)

            # 重塑为二维网格形式以便于积分
            smooth_vals_2d = smooth_vals.reshape(trapz_Nx, trapz_Ny)

            # 分批次处理t值以减少内存使用
            integral_estimates = torch.zeros(num_t, dtype=torch.complex128, device=device)
            # 调整批次大小以适应GPU内存
            batch_size = min(10, num_t)  # 更小的批次大小

            # 将dx, dy转换为PyTorch张量以确保精度一致性
            dx_tensor = torch.tensor(dx, dtype=torch.float64, device=device)
            dy_tensor = torch.tensor(dy, dtype=torch.float64, device=device)

            for b in range(0, num_t, batch_size):
                end = min(b + batch_size, num_t)
                batch_size_current = end - b

                # 获取当前批次的t值
                t_batch = t_array_tensor[b:end]

                # 初始化批次积分结果
                batch_integral = torch.zeros(batch_size_current, dtype=torch.complex128, device=device)

                # 对当前批次中的每个t值计算积分
                for t_idx in range(batch_size_current):
                    t = t_batch[t_idx].unsqueeze(0)

                    # 计算t - x [num_grid_points, 2]
                    t_minus_x = t - grid_points

                    # 计算G_func(t_minus_x, Q) [num_grid_points]
                    g_vals = G_func(t_minus_x, Q)
                    if isinstance(g_vals, np.ndarray):
                        g_vals = torch.from_numpy(g_vals).to(device)

                    # 重塑为二维网格 [trapz_Nx, trapz_Ny]
                    g_vals_2d = g_vals.reshape(trapz_Nx, trapz_Ny)

                    # 计算指数项 [num_grid_points]
                    exponent = 1j * 2 * np.pi * s * (j[0] * t_minus_x[:, 0] + j[1] * t_minus_x[:, 1])
                    exp_term = torch.exp(exponent)
                    exp_term_2d = exp_term.reshape(trapz_Nx, trapz_Ny)

                    # 计算被积函数 [trapz_Nx, trapz_Ny]
                    integrand_2d = smooth_vals_2d * g_vals_2d * exp_term_2d

                    # 梯形积分 - 使用高精度计算
                    integral_x = torch.trapz(integrand_2d, dx=dx_tensor, dim=0)
                    integral_val = torch.trapz(integral_x, dx=dy_tensor)

                    batch_integral[t_idx] = integral_val

                # 保存批次结果
                integral_estimates[b:end] = batch_integral

                # 清理不再需要的中间变量
                torch.cuda.empty_cache()

            # 确保所有GPU计算完成
            if device.type == 'cuda':
                torch.cuda.synchronize()
            computation_time = time.time() - start_computation
            print(f"  GPU计算时间: {computation_time:.4f}秒")

            # 将结果移回CPU并转换为numpy数组
            start_result_transfer = time.time()
            integral = integral_estimates.cpu().numpy()
            if device.type == 'cuda':
                torch.cuda.synchronize()
            result_transfer_time = time.time() - start_result_transfer
            print(f"  结果传输时间: {result_transfer_time:.4f}秒")

            f_j = freq_shift(integral, t_array, j, s)
            # 保存当前 j 的 f_j，供后续写入 CSV
            fj_save_dict[j] = f_j


            # 3. 数据测试
            phase_factor = np.exp(1j * 2 * np.pi * s * (j[0] * t_array[:, 0] + j[1] * t_array[:, 1]))
            final_pred = phase_factor * f_j

            # 4. 保存每个j的结果
            final_pred_dict[j] = final_pred
            final_sum += final_pred

            print(f"当前 j={j}, Q={Q}, shape={shape_val}, basis_num={basis_num_val}")

        # 写出本轮所有 j 的 f_j 到 CSV（列按每个 j 的 real/imag 交替排列）
        start_csv_write = time.time()
        header = []
        for j in j_list:
            header.append(f"real_({j[0]}, {j[1]})")
            header.append(f"imag_({j[0]}, {j[1]})")
        with open(fj_csv_filename, 'w', newline='') as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow(header)
            num_rows = len(t_array)
            for idx in range(num_rows):
                row = []
                for j in j_list:
                    fj_val = fj_save_dict[j]
                    row.append(fj_val[idx].real)
                    row.append(fj_val[idx].imag)
                writer.writerow(row)
        csv_write_time = time.time() - start_csv_write
        print(f"CSV写入时间: {csv_write_time:.4f}秒")

        # 6.评估模型
        time_end = time.time()
        time_total = time_end - time_begin

        e1 = exact_y(t_array) - final_sum.real.squeeze()
        mse1 = np.mean(e1 ** 2)
        rmse1 = np.sqrt(mse1)
        L2_rel_error = np.linalg.norm(e1) / np.linalg.norm(exact_y(t_array))

        print("\nMulti-Transnet & Filter：")
        print(f"设备: {device}")
        print(f"总时间：{time_total}秒")
        print(f"MSE: {mse1}")
        print(f"RMSE: {rmse1}")
        print(f"相对L2误差: {L2_rel_error}")

        # 如果使用GPU，提供一些额外信息
        if device.type == 'cuda':
            print(f"GPU名称: {torch.cuda.get_device_name(0)}")
            print(f"GPU内存使用率: {torch.cuda.memory_allocated(0) / torch.cuda.max_memory_allocated(0) * 100:.2f}%")
        else:
            print("警告: 未使用GPU，性能可能受限。请确保您的系统已安装CUDA并正确配置PyTorch GPU支持。")

        results_list.append([
            basis_num_val, shape_val,
            mse1, L2_rel_error,
        ])

with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['basis_num', 'shape', 'MSE_multi', 'L2_multi'])
    writer.writerows(results_list)

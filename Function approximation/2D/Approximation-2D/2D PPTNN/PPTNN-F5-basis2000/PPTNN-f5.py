# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import numpy as np
import time
import csv

torch.set_default_dtype(torch.float64)
device = torch.device('cpu')
print(f"Current Device: {device}")

# ===================== 文件名设置 =====================
# fj_csv_filename = 'fj_data-2D-M20.csv'
fj_csv_filename = 'fj_data20-1-2DF2-20260113.csv'
csv_filename = 'result_test19-2-0114.csv'
npz_filename_prefix = 'model_result_PPTNN2D'  # 模型数据文件名前缀


###################################################### other def #######################################################
def G_func(x, Q):
    return Q ** 2 * np.sinc(Q * x[:, 0]) * np.sinc(Q * x[:, 1])


# 频移
def freq_shift(integral_trapz, t_array, j, s):
    """频移处理"""
    phase_factor = np.exp(-1j * 2 * np.pi * s * (j[0] * t_array[:, 0] + j[1] * t_array[:, 1]))
    return integral_trapz * phase_factor


# 数据归一化
def normalize_data(f_j_real, f_j_imag):
    f_j_real_rms = torch.sqrt(torch.mean(f_j_real ** 2))
    f_j_imag_rms = torch.sqrt(torch.mean(f_j_imag ** 2))
    f_j_real_dnn = f_j_real / f_j_real_rms
    f_j_imag_dnn = f_j_imag / f_j_imag_rms
    return f_j_real_rms, f_j_imag_rms, f_j_real_dnn, f_j_imag_dnn


# 读取已生成的 f_j 数据
def load_fj_from_csv(filename):
    # 读取表头
    with open(filename, 'r', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
    data = np.loadtxt(filename, delimiter=',', skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    def parse_j_from_col(name):
        # 期望格式：real_(j1, j2) 或 imag_(j1, j2)
        try:
            start = name.index('(') + 1
            end = name.index(')', start)
            j_str = name[start:end]
            j1_str, j2_str = j_str.split(',')
            return int(j1_str.strip()), int(j2_str.strip())
        except Exception as e:
            raise ValueError(f"Invalid column name in fj csv: {name}") from e

    col_map = {}
    for idx, name in enumerate(header):
        if name.startswith('real_'):
            j = parse_j_from_col(name)
            if j not in col_map:
                col_map[j] = [None, None]
            col_map[j][0] = idx
        elif name.startswith('imag_'):
            j = parse_j_from_col(name)
            if j not in col_map:
                col_map[j] = [None, None]
            col_map[j][1] = idx

    fj_save = {}
    for j, (real_idx, imag_idx) in col_map.items():
        real = data[:, real_idx] if real_idx is not None else np.zeros(data.shape[0])
        imag = data[:, imag_idx] if imag_idx is not None else np.zeros(data.shape[0])
        fj_save[j] = real + 1j * imag
    return fj_save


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


######################################################### main #########################################################
def exact_y(x):
    x1, x2 = x[:, 0], x[:, 1]
    # return ((1 - 0.5 * (x1 ** 2)) * np.cos(20 * (x1 + 0.5 * (x1 ** 3)))) * (
    #         (1 - 0.5 * (x2 ** 2)) * np.cos(20 * (x2 + 0.5 * (x2 ** 3))))
    return x1 * np.cos(2 * np.pi * 5 * (x1 + x2)) + (x1 * x2) ** 3 + np.exp(np.sin(7 * x1 * x2))


# 2d
def smooth_piecewise_y(x):
    x = np.asarray(x)
    f = exact_y(x)
    abs_x = np.abs(x[:, 0])
    abs_y = np.abs(x[:, 1])
    penalty_x = np.maximum(0, abs_x - 1) ** 6
    penalty_y = np.maximum(0, abs_y - 1) ** 6
    weight = np.exp(-10 * (penalty_x + penalty_y))
    return f * weight


# ===================== parameters =====================
Xi, Xf = -1, 1
N_train = 40401
N_test = 90000
# transnet parameters
x_dim = 2
locs = [0, 0, 0, 0]
scales = [1, 1, 1, 1]
iters = 1
num_shape = 1
radius = [1.5]
basis_num_range = [2000]
shape_range = np.arange(2, 3, 2)
s = 1
# threshold for filtering small components
threshold = 1e-12
USE_NN = True
# USE_NN = False

# ===================== data =====================
# 训练数据
x1 = np.linspace(Xi, Xf, int(np.sqrt(N_train)))
x2 = np.linspace(Xi, Xf, int(np.sqrt(N_train)))
X1, X2 = np.meshgrid(x1, x2)
x_train_np = np.column_stack([X1.ravel(), X2.ravel()])
x_train = torch.from_numpy(x_train_np).to(device)
y_exact = torch.from_numpy(exact_y(x_train_np)).unsqueeze(1).to(device)
t_array = x_train_np
# 测试数据
x1_test = np.linspace(Xi, Xf, int(np.sqrt(N_test)))
x2_test = np.linspace(Xi, Xf, int(np.sqrt(N_test)))
X1_test, X2_test = np.meshgrid(x1_test, x2_test)
x_test_np = np.column_stack([X1_test.ravel(), X2_test.ravel()])
x_test = torch.from_numpy(x_test_np).to(device)
y_test_exact = torch.from_numpy(exact_y(x_test_np)).unsqueeze(1).to(device)

# 打印训练数据和测试数据的实际个数
print(f"训练数据实际个数: {len(x_train_np)}")
print(f"测试数据实际个数: {len(x_test_np)}")

# ===================== main program =====================
# print(j_list)
time_begin = time.time()
results_list = []

# 1. 读取数据并重建
for basis_num_val in basis_num_range:
    for shape_val in shape_range:
        final_pred_dict = {}
        final_sum = 0
        final_sum_test = 0
        print(f"\n==== shape={shape_val}, basis_num={basis_num_val} ====")

        # 统计实际训练的分量个数（RMS >= threshold 才训练网络）
        real_count = 0
        imag_count = 0
        real_j_list = []
        imag_j_list = []

        # 时间统计
        train_times = []  # 每个网络（实或虚）训练耗时
        round_time_begin = time.time()

        # 读取已生成的 f_j 数据（real/imag 列按 j 分组）
        fj_save_dict = load_fj_from_csv(fj_csv_filename)
        for j, f_j in fj_save_dict.items():
            # 3. 从CSV读取的 f_j（直接遍历CSV中的 j）
            if USE_NN:
                # NN训练（基于已加载的 f_j）
                f_j_real_tensor = torch.from_numpy(f_j.real).unsqueeze(1).to(device)
                f_j_imag_tensor = torch.from_numpy(f_j.imag).unsqueeze(1).to(device)
                # 归一化
                f_j_real_rms, f_j_imag_rms, f_j_real_dnn, f_j_imag_dnn = normalize_data(f_j_real_tensor,
                                                                                        f_j_imag_tensor)
                # 初始化预测
                real_pred = None
                imag_pred = None
                real_pred_test = None
                imag_pred_test = None

                # 用于记录状态和时间
                real_status = ""
                imag_status = ""

                # 训练 real
                if f_j_real_rms.item() < threshold:
                    real_status = "极小"
                    real_pred = torch.zeros_like(x_train[:, [0]])
                    real_pred_test = torch.zeros_like(x_test[:, [0]])
                else:
                    # 仅在训练网络时计数
                    real_count += 1
                    real_j_list.append(j)
                    real_train_start = time.time()

                    basis_inp = x_train.cpu().numpy().T  # (x_dim, N)
                    Basis = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_val, loc=locs[0], scale=scales[0])
                    Basis.slover(basis_inp, f_j_real_dnn.cpu().numpy().squeeze())
                    model = TransNet(x_dim, basis_num_val)
                    model.init_wb(Basis.weight, Basis.b)
                    model.apply_sol(Basis.coef_sol)
                    model = model.double()
                    with torch.no_grad():
                        real_pred = model(x_train.cpu()) * f_j_real_rms
                        real_pred_test = model(x_test.cpu()) * f_j_real_rms

                    real_train_time = time.time() - real_train_start
                    train_times.append(real_train_time)
                    real_status = f"{real_train_time:.4f}s"

                # 训练 imag
                if f_j_imag_rms.item() < threshold:
                    imag_status = "极小"
                    imag_pred = torch.zeros_like(x_train[:, [0]])
                    imag_pred_test = torch.zeros_like(x_test[:, [0]])
                else:
                    # 仅在训练网络时计数
                    imag_count += 1
                    imag_j_list.append(j)
                    imag_train_start = time.time()

                    basis_inp_imag = x_train.cpu().numpy().T  # (x_dim, N)
                    Basis = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_val, loc=locs[0], scale=scales[0])
                    Basis.slover(basis_inp_imag, f_j_imag_dnn.cpu().numpy().squeeze())
                    model = TransNet(x_dim, basis_num_val)
                    model.init_wb(Basis.weight, Basis.b)
                    model.apply_sol(Basis.coef_sol)
                    model = model.double()
                    with torch.no_grad():
                        imag_pred = model(x_train.cpu()) * f_j_imag_rms
                        imag_pred_test = model(x_test.cpu()) * f_j_imag_rms

                    imag_train_time = time.time() - imag_train_start
                    train_times.append(imag_train_time)
                    imag_status = f"{imag_train_time:.4f}s"

                # 打印一行输出：j; real状态; imag状态
                print(f"j={j}; real: {real_status}; imag: {imag_status}")

                # 合成复数预测并乘相位
                real_pred_np = real_pred.detach().numpy().squeeze()
                imag_pred_np = imag_pred.detach().numpy().squeeze()
                pred_complex = real_pred_np + 1j * imag_pred_np
                phase_factor_pred = np.exp(1j * 2 * np.pi * s * (
                            j[0] * x_train.cpu().detach().numpy()[:, 0] + j[1] * x_train.cpu().detach().numpy()[:, 1]))
                final_pred = phase_factor_pred * pred_complex

                # 测试集预测
                real_pred_test_np = real_pred_test.detach().numpy().squeeze()
                imag_pred_test_np = imag_pred_test.detach().numpy().squeeze()
                pred_complex_test = real_pred_test_np + 1j * imag_pred_test_np
                phase_factor_pred_test = np.exp(1j * 2 * np.pi * s * (
                            j[0] * x_test.cpu().detach().numpy()[:, 0] + j[1] * x_test.cpu().detach().numpy()[:, 1]))
                final_pred_test = phase_factor_pred_test * pred_complex_test
            else:
                # 直接数据重建：相位因子 * f_j
                phase_factor = np.exp(1j * 2 * np.pi * s * (j[0] * t_array[:, 0] + j[1] * t_array[:, 1]))
                final_pred = phase_factor * f_j

            # 4. 保存每个j的结果
            final_pred_dict[j] = final_pred
            final_sum += final_pred
            if USE_NN:
                final_sum_test += final_pred_test

        # 6.评估模型
        round_time_end = time.time()
        round_time_s = round_time_end - round_time_begin
        round_time_m = round_time_s / 60

        e1 = exact_y(t_array) - final_sum.real.squeeze()
        mse1 = np.mean(e1 ** 2)
        rmse1 = np.sqrt(mse1)
        L2_rel_error = np.linalg.norm(e1) / np.linalg.norm(exact_y(t_array))

        # 初始化变量（避免未定义）
        mse1_test = None
        L2_rel_error_test = None
        max_train_time = 0
        total_count = 0

        # 测试误差评估和统计（仅在USE_NN=True时）
        if USE_NN:
            e1_test = exact_y(x_test_np) - final_sum_test.real.squeeze()
            mse1_test = np.mean(e1_test ** 2)
            L2_rel_error_test = np.linalg.norm(e1_test) / np.linalg.norm(exact_y(x_test_np))
            max_train_time = max(train_times) if train_times else 0
            total_count = real_count + imag_count

        print("\n" + "=" * 60)
        print("Multi-Transnet（from CSV, {}）：".format("NN训练" if USE_NN else "直接数据"))
        print("=" * 60)
        print(f"shape={shape_val}, basis_num={basis_num_val}")
        print(f"训练集MSE: {mse1:.4e}")
        print(f"训练集RMSE: {rmse1:.4e}")
        print(f"训练集相对L2误差: {L2_rel_error:.4e}")

        if USE_NN:
            print(f"测试集MSE: {mse1_test:.4e}")
            print(f"测试集相对L2误差: {L2_rel_error_test:.4e}")

            print("\n--- Threshold statistics ---")
            print(f"threshold = {threshold}")
            print(f"real count (>= threshold): {real_count}, j list: {real_j_list}")
            print(f"imag count (>= threshold): {imag_count}, j list: {imag_j_list}")
            print(f"total networks trained (real + imag): {total_count}")

            print("\n--- Time statistics ---")
            print(f"max network train time across all networks: {max_train_time:.4f}s")
            print(f"total time for this round: {round_time_s:.4f}s ({round_time_m:.2f} min)")
            print("=" * 60 + "\n")

            # 保存结果到列表
            results_list.append([
                basis_num_val, shape_val,
                mse1, L2_rel_error,
                mse1_test, L2_rel_error_test,
                threshold, real_count, imag_count, total_count,
                max_train_time, round_time_s
            ])

            # 保存当前模型的数据到单独的文件
            fitted_train = final_sum.real.squeeze()
            fitted_test = final_sum_test.real.squeeze()
            target_train = exact_y(x_train_np)
            target_test = exact_y(x_test_np)

            # 计算逐点误差
            pointwise_error_train = fitted_train - target_train
            pointwise_error_test = fitted_test - target_test
            abs_error_train = np.abs(pointwise_error_train)
            abs_error_test = np.abs(pointwise_error_test)

            # 构建当前模型的保存字典
            save_dict = {
                'fitted_train': fitted_train,
                'fitted_test': fitted_test,
                'target_train': target_train,
                'target_test': target_test,
                'x_train': x_train_np,
                'x_test': x_test_np,
                'pointwise_error_train': pointwise_error_train,
                'pointwise_error_test': pointwise_error_test,
                'abs_error_train': abs_error_train,
                'abs_error_test': abs_error_test,
                'basis_num': basis_num_val,
                'shape': shape_val,
                'train_mse': mse1,
                'test_mse': mse1_test,
                'train_rel_l2': L2_rel_error,
                'test_rel_l2': L2_rel_error_test,
                'threshold': threshold,
                'real_count': real_count,
                'imag_count': imag_count,
                'total_count': total_count,
                'max_train_time': max_train_time,
                'total_time': round_time_s,
                'N_train': N_train,
                'N_test': N_test,
                'Xi': Xi,
                'Xf': Xf,
                's': s,
                'fj_csv_filename': fj_csv_filename,
            }

            # 生成文件名：model_result_PPTNN2D_basis8000_shape5.npz
            npz_filename = f'{npz_filename_prefix}_basis{basis_num_val}_shape{shape_val}.npz'
            np.savez_compressed(npz_filename, **save_dict)
            print(f'  模型数据已保存到: {npz_filename}')
        else:
            results_list.append([
                basis_num_val, shape_val,
                mse1, L2_rel_error,
            ])

with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    if USE_NN:
        writer.writerow(['basis_num', 'shape', 'MSE_train', 'L2_train', 'MSE_test', 'L2_test',
                         'threshold', 'real_count', 'imag_count', 'total_count',
                         'max_train_time_s', 'total_time_s'])
    else:
        writer.writerow(['basis_num', 'shape', 'MSE_multi', 'L2_multi'])
    writer.writerows(results_list)

print(f"\n结果已保存到 {csv_filename}")
if USE_NN:
    print(f"每个模型的数据已分别保存到: {npz_filename_prefix}_basis*_shape*.npz")

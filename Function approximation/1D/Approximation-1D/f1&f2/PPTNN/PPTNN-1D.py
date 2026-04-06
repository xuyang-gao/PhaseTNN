# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.integrate import trapz
import csv

csv_filename = 'PPTNN-1D.csv'

torch.set_default_dtype(torch.float64)
device = torch.device('cpu')
print(f"Current Device: {device}")

###################################################### other def #######################################################
def G_func(x, Q):
    return Q * np.sinc(Q * x)

# 频移
def freq_shift(integral_trapz, t_array, j, s):
    """频移处理"""
    phase_factor = np.exp(-1j * 2 * np.pi * j * s * t_array)
    return integral_trapz * phase_factor

def plot_result(x, y_real, y_imag, title, label_real, label_imag):
    plt.figure()
    plt.plot(x, y_real, label=label_real)
    plt.plot(x, y_imag, label=label_imag)
    plt.legend()
    plt.title(title)
    plt.xlabel('t')
    plt.ylabel('value')
    plt.show()

# DNN训练
# 数据归一化
def normalize_data(f_j_real, f_j_imag):
    f_j_real_rms = torch.sqrt(torch.mean(f_j_real ** 2))
    f_j_imag_rms = torch.sqrt(torch.mean(f_j_imag ** 2))
    f_j_real_dnn = f_j_real / f_j_real_rms
    f_j_imag_dnn = f_j_imag / f_j_imag_rms
    return f_j_real_rms, f_j_imag_rms, f_j_real_dnn, f_j_imag_dnn

def dnn_predict(net_real, net_imag, x_train_t, j, s, f_j_real_rms, f_j_imag_rms):
    """DNN结果合成"""
    phase_factor_pred = np.exp(1j * 2 * np.pi * j * s * x_train_t.cpu().detach().numpy())
    net_real_pred = net_real(x_train_t) * f_j_real_rms
    net_imag_pred = net_imag(x_train_t) * f_j_imag_rms
    pred_complex = net_real_pred.cpu().detach().numpy() + 1j * net_imag_pred.cpu().detach().numpy()
    return phase_factor_pred * pred_complex


################################################### Transnet ###########################################################
# utils.py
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
        # print(f'residual:{res}')
        self.coef_sol = coef_sol

    def relu(self, x):
        return np.maximum(x, 0)


def assemble_u_pred(x, model_list, ep_list, num):
    # sum of models
    y = sum([ep_list[k] * model_list[k](x) for k in range(len(model_list)) if k != num - 1])
    return y

def train_one_iter(x_train, x_train_t, y_train, x_dim, num_shape, basis_num, radius, shape, x_test, y_test, locs,
                   scales, model_list=[], ep_list=[1.]):
    assert len(basis_num) == len(radius) == len(shape) == num_shape
    for i in range(num_shape):
        if model_list != []:
            res = assemble_u_pred(x_train_t, model_list, ep_list, i + 1).detach().cpu().numpy()
            yi_train = y_train - res.reshape(y_train.shape)
            ep1 = np.sqrt(np.mean(yi_train ** 2))
            if len(ep_list) < num_shape:
                ep_list.append(ep1)
            elif len(ep_list) == num_shape:
                ep_list[i] = ep1
            yi_train = yi_train / ep1
        else:
            yi_train = y_train
        Basis = PreBasis(x_dim, basis_num[i], radius[i], shape=shape[i], loc=locs[i], scale=scales[i])
        Basis.slover(x_train, yi_train)
        model = TransNet(x_dim, basis_num[i])
        model.init_wb(Basis.weight, Basis.b)
        model.apply_sol(Basis.coef_sol)
        model = model.double()
        if len(model_list) < num_shape:
            model_list.append(model)
        elif len(model_list) == num_shape:
            model_list[i] = model
        u_pred_fun = lambda x: assemble_u_pred(x, model_list, ep_list, num=0)
        error = u_pred_fun(x_test) - y_test
        # print(f'The layer {i} L2 relative error is:{torch.norm(error).item() / torch.norm(y_test).item()}')
        print(f'{torch.norm(error).item() / torch.norm(y_test).item():.4e}')
        print(f"l2 error, {torch.norm(error).item()}")
    return u_pred_fun, model_list, ep_list

def main(x_train, y_train, x_test, y_test):
    device = torch.device('cpu')
    x_train_t = torch.tensor(x_train.T, dtype=torch.float64)
    x_train_t = x_train_t.to(device)
    x_test = torch.tensor(x_test, dtype=torch.float64)
    x_test = x_test.to(device)
    y_test = torch.tensor(y_test, dtype=torch.float64)
    y_test = y_test.to(device)

    model_list = []
    ep_list = [1.]
    for k in range(iters):
        u_pred_fun, model_list, ep_list = train_one_iter(
            x_train, x_train_t, y_train, x_dim, num_shape, basis_num,
            radius, shape, x_test, y_test, locs, scales, model_list, ep_list
        )
    return u_pred_fun


######################################################### main #########################################################
# ===================== parameters =====================
# 设置频率和训练参数
Xi, Xf = -1, 1
N_train = 1001
N_test = 8000
N = 5001
s = 1
C = 5
Q = 2
j_list = list(range(-50, 51, Q))
threshold = 1e-14  # 频谱幅值阈值
# transnet parameters
x_dim     = 1
locs = [0,0,0,0]
scales = [1,1,1,1]
iters = 1
num_shape = 1
radius = [1.5]
# ========== 参数遍历 ==========
shape_list = np.arange(2, 3, 2)
basis_num_list = [100]

results_list = []
print(j_list)

# ========== 定义所有目标函数及表达式 ==========
def func1(x):
    return (1 - 0.5 * (x**2)) * np.cos(30 * (x + 0.5 * (x**3)))
def func2(x):
    return x * np.sin(100 * x)
def func3(x):
    return np.sin(2*x+1) + 0.2 * np.exp(1.3 * x)
def func4(x):
    return x**(3)
def func5(x):
    return 100**(x)
def func6(x):
    return np.square(np.abs(np.sin(np.pi * x)))

function_list = [
    (func1, '(1 - 0.5 * x**2) * cos(30 * (x + 0.5 * x**3))'),
    (func2, 'x * sin(100 * x)'),
    (func3, 'sin(2*x+1) + 0.2 * exp(1.3 * x)'),
    # (func4, 'x**3'),
    # (func5, '100**x'),
    # (func6, 'square(abs(sin(pi * x)))'),
]

for func, func_str in function_list:
    t_array = np.linspace(Xi, Xf, N_train)
    x_train = torch.from_numpy(t_array).unsqueeze(1).to(device)
    y_exact = torch.from_numpy(func(t_array)).unsqueeze(1).to(device)
    x_test_np = np.linspace(Xi, Xf, N_test)
    x_test = torch.from_numpy(x_test_np).unsqueeze(1).to(device)
    y_test = torch.from_numpy(func(x_test_np)).unsqueeze(1).to(device)
    def smooth_piecewise_y(x):
        x = np.asarray(x)
        y = np.empty_like(x)
        mask_in = (x >= -1) & (x <= 1)
        mask_out = ~mask_in
        y[mask_in] = func(x[mask_in])
        y[mask_out] = func(x[mask_out]) * np.exp(- 10 * (np.abs(x[mask_out]) - 1)**6)
        return y
    for basis_num_val in basis_num_list:
        for shape_val in shape_list:
            print(f"\n==== Running for function={func_str}, shape={shape_val}, basis_num={basis_num_val} ====")
            shape = [shape_val]
            basis_num = [basis_num_val]
            final_pred_dict = {}
            final_sum = 0
            final_sum_test = 0
            # 统计实际训练的分量个数（RMS >= threshold 才训练网络）
            real_count = 0
            imag_count = 0
            real_j_list = []
            imag_j_list = []
            # 时间统计
            filter_times = []   # 每个 j 的滤波耗时
            train_times = []    # 每个网络（实或虚）训练耗时
            parallel_times_per_j = []  # 每个 j 的并行时间（滤波时间 + max(实部训练时间, 虚部训练时间)）
            round_time_begin = time.time()
            for j in j_list:
                j_filter_start = time.time()
                results_j = []
                x = np.linspace(-C, C, N)
                for t in t_array:
                    integrand = smooth_piecewise_y(x) * G_func((t - x), Q) * np.exp(1j * 2 * np.pi * j * s * (t - x))
                    result = trapz(integrand, x)
                    results_j.append(result)
                integral_trapz = np.array(results_j)
                f_j = freq_shift(integral_trapz, t_array, j, s)
                print(f"j={j}, freq={j * s}")
                f_j_real_tensor = torch.from_numpy(f_j.real).unsqueeze(1).to(device)
                f_j_imag_tensor = torch.from_numpy(f_j.imag).unsqueeze(1).to(device)
                f_j_real_tensor_rms, f_j_imag_tensor_rms, f_j_real_tensor_dnn,  f_j_imag_tensor_dnn = normalize_data(f_j_real_tensor, f_j_imag_tensor)
                j_filter_time = time.time() - j_filter_start
                filter_times.append(j_filter_time)
                print(f"j={j} filter time: {j_filter_time:.4f}s")
                real_pred = None
                imag_pred = None
                real_train_time = 0  # 初始化实部训练时间
                imag_train_time = 0  # 初始化虚部训练时间
                if f_j_real_tensor_rms < threshold:
                    print(f"j={j} real分量极小，real部分直接输出0")
                    real_pred = torch.zeros_like(x_train)
                    real_pred_test = torch.zeros_like(x_test)
                else:
                    # 仅在训练网络时计数
                    real_count += 1
                    real_j_list.append((j, j * s))
                    real_train_start = time.time()
                    x_train_np = x_train.cpu().numpy().T
                    y_train_np = f_j_real_tensor_dnn.cpu().numpy().squeeze()
                    x_test_ornp = x_train.cpu().numpy()
                    y_test_ornp = f_j_real_tensor_dnn.cpu().numpy()
                    u_pred_fun = main(x_train_np, y_train_np, x_test_ornp, y_test_ornp)
                    with torch.no_grad():
                        y_pred_real = u_pred_fun(x_train.cpu())
                    real_pred = y_pred_real * f_j_real_tensor_rms
                    with torch.no_grad():
                        y_pred_real_test = u_pred_fun(x_test)
                    real_pred_test = y_pred_real_test * f_j_real_tensor_rms
                    real_train_time = time.time() - real_train_start
                    train_times.append(real_train_time)
                    print(f"j={j} real train time: {real_train_time:.4f}s")
                if f_j_imag_tensor_rms < threshold:
                    print(f"j={j} imag分量极小，imag部分直接输出0")
                    imag_pred = torch.zeros_like(x_train)
                    imag_pred_test = torch.zeros_like(x_test)
                else:
                    # 仅在训练网络时计数
                    imag_count += 1
                    imag_j_list.append((j, j * s))
                    imag_train_start = time.time()
                    x_train_np_imag = x_train.cpu().numpy().T
                    y_train_np_imag = f_j_imag_tensor_dnn.cpu().numpy().squeeze()
                    x_test_ornp_imag = x_train.cpu().numpy()
                    y_test_ornp_imag = f_j_imag_tensor_dnn.cpu().numpy()
                    u_pred_fun_imag = main(x_train_np_imag, y_train_np_imag, x_test_ornp_imag, y_test_ornp_imag)
                    with torch.no_grad():
                        y_pred_imag = u_pred_fun_imag(x_train.cpu())
                    imag_pred = y_pred_imag * f_j_imag_tensor_rms
                    with torch.no_grad():
                        y_pred_imag_test = u_pred_fun_imag(x_test)
                    imag_pred_test = y_pred_imag_test * f_j_imag_tensor_rms
                    imag_train_time = time.time() - imag_train_start
                    train_times.append(imag_train_time)
                    print(f"j={j} imag train time: {imag_train_time:.4f}s")
                
                # 计算当前j的并行时间：滤波时间 + max(实部训练时间, 虚部训练时间)
                j_parallel_time = j_filter_time + max(real_train_time, imag_train_time)
                parallel_times_per_j.append(j_parallel_time)

                real_pred_np = real_pred.detach().numpy()
                imag_pred_np = imag_pred.detach().numpy()
                pred_complex = real_pred_np + 1j * imag_pred_np
                phase_factor_pred = np.exp(1j * 2 * np.pi * j * s * x_train.cpu().detach().numpy())
                final_pred = phase_factor_pred * pred_complex
                final_pred_dict[j] = final_pred
                final_sum += final_pred
                # 累加测试集重构结果
                real_pred_test_np = real_pred_test.detach().numpy()
                imag_pred_test_np = imag_pred_test.detach().numpy()
                pred_complex_test = real_pred_test_np + 1j * imag_pred_test_np
                phase_factor_pred_test = np.exp(1j * 2 * np.pi * j * s * x_test.cpu().detach().numpy())
                final_pred_test = phase_factor_pred_test * pred_complex_test
                final_sum_test += final_pred_test
            e1 = func(t_array) - final_sum.real.squeeze()
            mse1 = np.mean(e1 ** 2)
            L2_rel_error = np.linalg.norm(e1) / np.linalg.norm(func(t_array))
            round_time_end = time.time()
            round_time_s = round_time_end - round_time_begin
            round_time_m = round_time_s / 60
            # 测试误差评估
            # x_test_np_eval = x_test.cpu().numpy().squeeze()
            e1_test = func(x_test_np) - final_sum_test.real.squeeze()
            mse1_test = np.mean(e1_test ** 2)
            L2_rel_error_test = np.linalg.norm(e1_test) / np.linalg.norm(func(x_test_np))
            # 计算最大时间
            max_filter_time = max(filter_times) if filter_times else 0
            max_train_time = max(train_times) if train_times else 0
            # 计算并行处理时的最大时间：每个j的滤波时间 + max(实部训练时间, 虚部训练时间) 的最大值
            max_filter_train_time_sum = max(parallel_times_per_j) if parallel_times_per_j else 0
            # 计算总网络数
            total_count = real_count + imag_count
            
            results_list.append([
                func_str,
                basis_num_val,
                shape_val,
                L2_rel_error,
                L2_rel_error_test,
                threshold,
                real_count,
                imag_count,
                total_count,
                max_filter_time,
                max_train_time,
                max_filter_train_time_sum,
                round_time_s
            ])
            print(f"function={func_str}, shape={shape_val}, basis_num={basis_num_val}, mse={mse1:.4e}, L2_rel_error={L2_rel_error:.4e}, time={round_time_m:.2f}min")
            print(f"test_mse={mse1_test:.4e}, test_L2_rel_error={L2_rel_error_test:.4e}")
            # 打印阈值统计信息
            print("\n--- Threshold statistics ---")
            print(f"threshold = {threshold}")
            print(f"real count (>= threshold): {real_count}, j list (j, freq=j*s): {real_j_list}")
            print(f"imag count (>= threshold): {imag_count}, j list (j, freq=j*s): {imag_j_list}")
            print(f"total networks trained (real + imag): {total_count}")
            # 打印时间统计
            print(f"max filter time across j: {max_filter_time:.4f}s")
            print(f"max network train time across all networks: {max_train_time:.4f}s")
            print(f"total time for this function (filter + train): {round_time_s:.4f}s ({round_time_m:.2f} min)")
# 写入CSV表格
# 计算起止频率
j_start = j_list[0] if j_list else 0
j_end = j_list[-1] if j_list else 0
freq_start = j_start * s
freq_end = j_end * s

with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    # 写入频率范围信息作为注释行
    writer.writerow([f'Frequency range: [{freq_start}, {freq_end}], Q = {Q}'])
    # 写入表头
    writer.writerow(['function', 'basis_num', 'shape', 'L2_rel_error', 
                     'L2_rel_error_test', 'threshold', 'real_count', 'imag_count', 'total_count',
                     'max_filter_time_s', 'max_train_time_s', 'max_parallel_time_per_j_s', 'total_time_s'])
    # 写入数据
    writer.writerows(results_list)










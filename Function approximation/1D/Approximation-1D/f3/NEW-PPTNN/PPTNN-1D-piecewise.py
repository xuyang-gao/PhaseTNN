# Xuyang Gao 2026.3.23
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
j_list = list(range(-80, 81, Q))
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

# ========== 定义目标分段函数（与 CPTNN1d-遍历组数-time.py 一致） ==========
def exact_y_left(x):
    """左侧解析式：x in [-1, 0)"""
    return np.sin(x) + np.sin(3 * x)

def exact_y_right(x):
    """右侧解析式：x in [0, 1]"""
    return np.sin(23 * x) + np.sin(137 * x) + np.sin(203 * x)

def exact_y(x):
    x = np.asarray(x)
    y = np.zeros_like(x, dtype=np.float64)
    mask1 = (x >= -1) & (x < 0)
    mask2 = (x >= 0) & (x <= 1)
    y[mask1] = exact_y_left(x[mask1])
    y[mask2] = exact_y_right(x[mask2])
    return y

function_list = [
    (exact_y, 'piecewise_sin'),
]

for func, func_str in function_list:
    t_array = np.linspace(Xi, Xf, N_train)
    x_train = torch.from_numpy(t_array).unsqueeze(1).to(device)
    y_exact = torch.from_numpy(func(t_array)).unsqueeze(1).to(device)
    x_test_np = np.linspace(Xi, Xf, N_test)
    x_test = torch.from_numpy(x_test_np).unsqueeze(1).to(device)
    y_test = torch.from_numpy(func(x_test_np)).unsqueeze(1).to(device)
    def smooth_piecewise_y_left(x):
        """左侧辅助函数：[-1,0)内用解析式，域外指数衰减"""
        x = np.asarray(x)
        y = np.empty_like(x, dtype=np.float64)
        mask_in = (x >= -1) & (x < 0)
        mask_left_out = x < -1       # 左侧域外（x < -1）
        mask_right_out = x >= 0      # 右侧域外（x >= 0）
        y[mask_in] = exact_y_left(x[mask_in])
        y[mask_left_out] = exact_y_left(x[mask_left_out]) * np.exp(-10 * (x[mask_left_out] + 1) ** 6)
        y[mask_right_out] = exact_y_left(x[mask_right_out]) * np.exp(-10 * x[mask_right_out] ** 6)
        return y
    
    def smooth_piecewise_y_right(x):
        """右侧辅助函数：[0,1]内用解析式，域外指数衰减"""
        x = np.asarray(x)
        y = np.empty_like(x, dtype=np.float64)
        mask_in = (x >= 0) & (x <= 1)
        mask_left_out = x < 0        # 左侧域外（x < 0）
        mask_right_out = x > 1       # 右侧域外（x > 1）
        y[mask_in] = exact_y_right(x[mask_in])
        y[mask_left_out] = exact_y_right(x[mask_left_out]) * np.exp(-10 * x[mask_left_out] ** 6)
        y[mask_right_out] = exact_y_right(x[mask_right_out]) * np.exp(-10 * (x[mask_right_out] - 1) ** 6)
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
            real_count_left = 0
            real_count_right = 0
            imag_count_left = 0
            imag_count_right = 0
            real_j_list = []
            imag_j_list = []
            # 时间统计（按侧分别记录）
            filter_times_left = []   # 左侧每个 j 的滤波耗时
            filter_times_right = []  # 右侧每个 j 的滤波耗时
            train_times_real_left = []   # 左侧 real 子网络训练耗时
            train_times_real_right = []  # 右侧 real 子网络训练耗时
            train_times_imag_left = []   # 左侧 imag 子网络训练耗时
            train_times_imag_right = []  # 右侧 imag 子网络训练耗时
            parallel_times_per_j = []    # 每个单侧网络在每个 j 的并行时间
            # 左右分段掩码（与 CPTNN 参考一致：x<0 左侧，x>=0 右侧）
            x_train_left_mask = x_train.squeeze(1) < 0
            x_train_right_mask = x_train.squeeze(1) >= 0
            x_test_left_mask = x_test.squeeze(1) < 0
            x_test_right_mask = x_test.squeeze(1) >= 0

            # 左右分段数据（掩码固定，提前切分）
            x_train_left = x_train[x_train_left_mask]
            x_test_left = x_test[x_test_left_mask]
            x_train_right = x_train[x_train_right_mask]
            x_test_right = x_test[x_test_right_mask]

            def train_predict_partition(x_train_part, f_j_ri_tensor_dnn_part, x_test_part):
                """
                训练一个分段子网络：拟合目标系数 f_j_ri_tensor_dnn_part，并输出：
                - 训练点预测（未乘 rms）
                - 测试点预测（未乘 rms）
                """
                x_train_np = x_train_part.cpu().numpy().T  # (1, N_part)
                y_train_np = f_j_ri_tensor_dnn_part.cpu().numpy().squeeze()  # (N_part,)
                x_test_ornp = x_train_part.cpu().numpy()  # (N_part, 1)，传给 main() 打印用
                y_test_ornp = f_j_ri_tensor_dnn_part.cpu().numpy()  # (N_part, 1)
                u_pred_fun = main(x_train_np, y_train_np, x_test_ornp, y_test_ornp)
                with torch.no_grad():
                    y_pred_ri = u_pred_fun(x_train_part)
                with torch.no_grad():
                    y_pred_ri_test = u_pred_fun(x_test_part)
                return y_pred_ri, y_pred_ri_test

            round_time_begin = time.time()
            t_array_left = t_array[t_array < 0]
            t_array_right = t_array[t_array >= 0]
            for j in j_list:
                # ========== 左侧滤波 ==========
                j_filter_start_left = time.time()
                results_j_left = []
                x = np.linspace(-C, C, N)
                for t in t_array_left:
                    integrand = smooth_piecewise_y_left(x) * G_func((t - x), Q) * np.exp(1j * 2 * np.pi * j * s * (t - x))
                    result = trapz(integrand, x)
                    results_j_left.append(result)
                integral_trapz_left = np.array(results_j_left)
                f_j_left = freq_shift(integral_trapz_left, t_array_left, j, s)
                j_filter_time_left = time.time() - j_filter_start_left
                filter_times_left.append(j_filter_time_left)

                # ========== 右侧滤波 ==========
                j_filter_start_right = time.time()
                results_j_right = []
                for t in t_array_right:
                    integrand = smooth_piecewise_y_right(x) * G_func((t - x), Q) * np.exp(1j * 2 * np.pi * j * s * (t - x))
                    result = trapz(integrand, x)
                    results_j_right.append(result)
                integral_trapz_right = np.array(results_j_right)
                f_j_right = freq_shift(integral_trapz_right, t_array_right, j, s)
                j_filter_time_right = time.time() - j_filter_start_right
                filter_times_right.append(j_filter_time_right)

                print(f"j={j}, freq={j * s}")
                print(f"j={j} 左侧 filter time: {j_filter_time_left:.4f}s")
                print(f"j={j} 右侧 filter time: {j_filter_time_right:.4f}s")

                # 左侧系数
                f_j_real_left_tensor = torch.from_numpy(f_j_left.real).unsqueeze(1).to(device)
                f_j_imag_left_tensor = torch.from_numpy(f_j_left.imag).unsqueeze(1).to(device)
                f_j_real_left_tensor_rms, f_j_imag_left_tensor_rms, f_j_real_left_tensor_dnn, f_j_imag_left_tensor_dnn = normalize_data(f_j_real_left_tensor, f_j_imag_left_tensor)

                # 右侧系数
                f_j_real_right_tensor = torch.from_numpy(f_j_right.real).unsqueeze(1).to(device)
                f_j_imag_right_tensor = torch.from_numpy(f_j_right.imag).unsqueeze(1).to(device)
                f_j_real_right_tensor_rms, f_j_imag_right_tensor_rms, f_j_real_right_tensor_dnn, f_j_imag_right_tensor_dnn = normalize_data(f_j_real_right_tensor, f_j_imag_right_tensor)

                # ====== real 部分：左/右分别独立判断阈值并训练 ======
                real_train_time_left = 0.0
                real_train_time_right = 0.0

                # 左侧 real
                if f_j_real_left_tensor_rms < threshold:
                    print(f"j={j} 左侧real分量极小，跳过左侧real训练")
                    real_pred_left = torch.zeros_like(x_train_left)
                    real_pred_left_test = torch.zeros_like(x_test_left)
                else:
                    real_count_left += 1
                    real_j_list.append((j, j * s))
                    real_train_start_left = time.time()
                    y_pred_real_left, y_pred_real_left_test = train_predict_partition(
                        x_train_left, f_j_real_left_tensor_dnn, x_test_left
                    )
                    real_pred_left = y_pred_real_left * f_j_real_left_tensor_rms
                    real_pred_left_test = y_pred_real_left_test * f_j_real_left_tensor_rms
                    real_train_time_left = time.time() - real_train_start_left
                    train_times_real_left.append(real_train_time_left)
                    print(f"j={j} 左侧real train time: {real_train_time_left:.4f}s")

                # 右侧 real
                if f_j_real_right_tensor_rms < threshold:
                    print(f"j={j} 右侧real分量极小，跳过右侧real训练")
                    real_pred_right = torch.zeros_like(x_train_right)
                    real_pred_right_test = torch.zeros_like(x_test_right)
                else:
                    real_count_right += 1
                    real_train_start_right = time.time()
                    y_pred_real_right, y_pred_real_right_test = train_predict_partition(
                        x_train_right, f_j_real_right_tensor_dnn, x_test_right
                    )
                    real_pred_right = y_pred_real_right * f_j_real_right_tensor_rms
                    real_pred_right_test = y_pred_real_right_test * f_j_real_right_tensor_rms
                    real_train_time_right = time.time() - real_train_start_right
                    train_times_real_right.append(real_train_time_right)
                    print(f"j={j} 右侧real train time: {real_train_time_right:.4f}s")

                # 拼接左右real预测（全域）
                real_pred = torch.cat([real_pred_left, real_pred_right], dim=0)
                real_pred_test = torch.cat([real_pred_left_test, real_pred_right_test], dim=0)

                # ====== imag 部分：左/右分别独立判断阈值并训练 ======
                imag_train_time_left = 0.0
                imag_train_time_right = 0.0

                # 左侧 imag
                if f_j_imag_left_tensor_rms < threshold:
                    print(f"j={j} 左侧imag分量极小，跳过左侧imag训练")
                    imag_pred_left = torch.zeros_like(x_train_left)
                    imag_pred_left_test = torch.zeros_like(x_test_left)
                else:
                    imag_count_left += 1
                    imag_j_list.append((j, j * s))
                    imag_train_start_left = time.time()
                    y_pred_imag_left, y_pred_imag_left_test = train_predict_partition(
                        x_train_left, f_j_imag_left_tensor_dnn, x_test_left
                    )
                    imag_pred_left = y_pred_imag_left * f_j_imag_left_tensor_rms
                    imag_pred_left_test = y_pred_imag_left_test * f_j_imag_left_tensor_rms
                    imag_train_time_left = time.time() - imag_train_start_left
                    train_times_imag_left.append(imag_train_time_left)
                    print(f"j={j} 左侧imag train time: {imag_train_time_left:.4f}s")

                # 右侧 imag
                if f_j_imag_right_tensor_rms < threshold:
                    print(f"j={j} 右侧imag分量极小，跳过右侧imag训练")
                    imag_pred_right = torch.zeros_like(x_train_right)
                    imag_pred_right_test = torch.zeros_like(x_test_right)
                else:
                    imag_count_right += 1
                    imag_train_start_right = time.time()
                    y_pred_imag_right, y_pred_imag_right_test = train_predict_partition(
                        x_train_right, f_j_imag_right_tensor_dnn, x_test_right
                    )
                    imag_pred_right = y_pred_imag_right * f_j_imag_right_tensor_rms
                    imag_pred_right_test = y_pred_imag_right_test * f_j_imag_right_tensor_rms
                    imag_train_time_right = time.time() - imag_train_start_right
                    train_times_imag_right.append(imag_train_time_right)
                    print(f"j={j} 右侧imag train time: {imag_train_time_right:.4f}s")

                # 拼接左右imag预测（全域）
                imag_pred = torch.cat([imag_pred_left, imag_pred_right], dim=0)
                imag_pred_test = torch.cat([imag_pred_left_test, imag_pred_right_test], dim=0)

                # 计算当前 j 的并行时间（按单侧网络）：
                # 左侧: 左滤波 + max(左real训练, 左imag训练)
                # 右侧: 右滤波 + max(右real训练, 右imag训练)
                j_parallel_time_left = j_filter_time_left + max(real_train_time_left, imag_train_time_left)
                j_parallel_time_right = j_filter_time_right + max(real_train_time_right, imag_train_time_right)
                parallel_times_per_j.extend([j_parallel_time_left, j_parallel_time_right])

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
            # 计算分侧最大时间
            max_filter_time_left = max(filter_times_left) if filter_times_left else 0
            max_filter_time_right = max(filter_times_right) if filter_times_right else 0

            max_train_time_left = max(train_times_real_left + train_times_imag_left) if (train_times_real_left or train_times_imag_left) else 0
            max_train_time_right = max(train_times_real_right + train_times_imag_right) if (train_times_real_right or train_times_imag_right) else 0

            # 并行时间：在所有（侧, j）并行时间中取最大值
            max_filter_train_time_sum = max(parallel_times_per_j) if parallel_times_per_j else 0
            # 计算总网络数
            real_count = real_count_left + real_count_right
            imag_count = imag_count_left + imag_count_right
            total_count = real_count + imag_count
            
            results_list.append([
                func_str,
                basis_num_val,
                shape_val,
                L2_rel_error,
                L2_rel_error_test,
                threshold,
                real_count_left,
                real_count_right,
                real_count,
                imag_count_left,
                imag_count_right,
                imag_count,
                total_count,
                max_filter_time_left,
                max_filter_time_right,
                max_train_time_left,
                max_train_time_right,
                max_filter_train_time_sum,
                round_time_s
            ])
            print(f"function={func_str}, shape={shape_val}, basis_num={basis_num_val}, mse={mse1:.4e}, L2_rel_error={L2_rel_error:.4e}, time={round_time_m:.2f}min")
            print(f"test_mse={mse1_test:.4e}, test_L2_rel_error={L2_rel_error_test:.4e}")
            # 打印阈值统计信息
            print("\n--- Threshold statistics ---")
            print(f"threshold = {threshold}")
            print(f"real count: left={real_count_left}, right={real_count_right}, total_real={real_count}, j list (j, freq=j*s): {real_j_list}")
            print(f"imag count: left={imag_count_left}, right={imag_count_right}, total_imag={imag_count}, j list (j, freq=j*s): {imag_j_list}")
            print(f"total networks trained (real + imag): {total_count}")
            # 打印时间统计
            print(f"max filter time left across j: {max_filter_time_left:.4f}s")
            print(f"max filter time right across j: {max_filter_time_right:.4f}s")
            print(f"max train time left across subnetworks: {max_train_time_left:.4f}s")
            print(f"max train time right across subnetworks: {max_train_time_right:.4f}s")
            print(f"parallel time (max over all sides and j): {max_filter_train_time_sum:.4f}s")
            print(f"total time for this function (filter + train): {round_time_s:.4f}s ({round_time_m:.2f} min)")

            # ========== 保存npz文件（参考 CPTNN-变系数类poisson-新真解.py 的风格） ==========
            fitted_test_np = final_sum_test.real.squeeze()  # (N_test,)
            target_test_np = func(x_test_np)          # (N_test,)

            pointwise_error_test = e1_test
            abs_error_test = np.abs(pointwise_error_test)

            npz_filename = f'PPTNN1d_{func_str}_basis{basis_num_val}_shape{shape_val}.npz'
            save_dict = {
                'fitted_test': fitted_test_np,
                'target_test': target_test_np,
                'x_test': x_test_np,
                'pointwise_error_test': pointwise_error_test,
                'abs_error_test': abs_error_test,
                'L2_rel_error_test': L2_rel_error_test,
                'func_str': func_str,
                'basis_num': basis_num_val,
                'shape': shape_val,
                'threshold': threshold,
                'real_count_left': real_count_left,
                'real_count_right': real_count_right,
                'real_count_total': real_count,
                'imag_count_left': imag_count_left,
                'imag_count_right': imag_count_right,
                'imag_count_total': imag_count,
                'total_count': total_count,
                'j_list': np.array(j_list),
                'Q': Q,
                's': s,
                'freq_start': j_list[0] * s if j_list else 0,
                'freq_end': j_list[-1] * s if j_list else 0,
                'max_filter_time_left_s': max_filter_time_left,
                'max_filter_time_right_s': max_filter_time_right,
                'max_train_time_left_s': max_train_time_left,
                'max_train_time_right_s': max_train_time_right,
                'parallel_time_s': max_filter_train_time_sum,
                'total_time_s': round_time_s,
                'domain_range': np.array([Xi, Xf]),
                'N_train': N_train,
                'N_test': N_test,
            }
            np.savez_compressed(npz_filename, **save_dict)
            print(f'结果已保存到: {npz_filename}')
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
                     'L2_rel_error_test', 'threshold',
                     'real_count_left', 'real_count_right', 'real_count_total',
                     'imag_count_left', 'imag_count_right', 'imag_count_total',
                     'total_count',
                     'max_filter_time_left_s', 'max_filter_time_right_s',
                     'max_train_time_left_s', 'max_train_time_right_s',
                     'parallel_time_s', 'total_time_s'])
    # 写入数据
    writer.writerows(results_list)










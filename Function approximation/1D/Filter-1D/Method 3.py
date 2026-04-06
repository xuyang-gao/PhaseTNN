# Xuyang Gao  2026.4.4
# Method 3

import torch
import numpy as np
import time
from scipy.integrate import trapz
import pandas as pd

torch.set_default_dtype(torch.float64)
device = torch.device('cpu')
print(f"Current Device: {device}")

###################################################### other def #######################################################
def G_func(x, Q):
    return Q * np.sinc(Q * x)

def freq_shift(integral_trapz, t_array, j, s):
    """频移处理"""
    phase_factor = np.exp(-1j * 2 * np.pi * j * s * t_array)
    return integral_trapz * phase_factor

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

def finite_diff_coeffs(order, n_points, forward=True):
    x = np.arange(n_points) if forward else -np.arange(n_points)[::-1]
    A = np.vander(x, increasing=True).T
    b = np.zeros(n_points)
    b[order] = np.math.factorial(order)
    coeffs = np.linalg.solve(A, b)
    return coeffs

def get_boundary_derivatives_fd(t_array, y_array, max_order=7):
    h = t_array[1] - t_array[0]
    y = y_array
    n_points = max_order + 1
    derivs_right = []
    derivs_left = []
    for order in range(max_order+1):
        coeffs_b = finite_diff_coeffs(order, n_points, forward=False)
        val_b = np.dot(coeffs_b, y[-n_points:]) / (h ** order)
        coeffs_f = finite_diff_coeffs(order, n_points, forward=True)
        val_f = np.dot(coeffs_f, y[:n_points]) / (h ** order)
        derivs_right.append(val_b)
        derivs_left.append(val_f)
    return derivs_right, derivs_left

def taylor_coeffs_at_point(derivs, x0):
    """
    derivs: [f(x0), f'(x0), f''(x0), ..., f^{(n)}(x0)]
    返回: [a0, a1, ..., an]，即泰勒展开系数
    """
    coeffs = []
    for k, d in enumerate(derivs):
        coeffs.append(d / np.math.factorial(k))
    return coeffs

def poly_expr(coeffs, x_shift):
    return sum(a * (x_shift ** k) for k, a in enumerate(coeffs))


######################################################### main #########################################################
# ===================== parameters =====================
# 设置频率和训练参数
Xi, Xf = -1, 1
N_train = 1001
s = 1
C = 5
Q = 2
N = 5001
j_list = list(range(-80, 81, Q))
# ========== 参数遍历 ==========
shape_list = [10]
basis_num_list = [80]
# 多项式次数
poly_degree = 5

results = []
print(j_list)

# ========== 定义所有目标函数及表达式 ==========
def func1(x):
    return np.sin(2*x+1) + 0.2 * np.exp(1.3 * x)

def func2(x):
    return (1 - 0.5 * (x**2)) * np.cos(30 * (x + 0.5 * (x**3)))

def func3(x):
    return x * np.sin(100 * x)

def func4(x):
    return x**(3)

def func5(x):
    return 100**(x)

def func6(x):
    return np.sin(2 * np.pi * 1 * x)

function_list = [
    (func1, 'sin(2*x+1) + 0.2 * exp(1.3 * x)'),
    (func2, '(1 - 0.5 * x**2) * cos(30 * (x + 0.5 * x**3))'),
    (func3, 'x * sin(100 * x)'),
    (func4, 'x**3'),
    (func5, '100**x'),
    (func6, 'sin(2 * pi * x)'),
]


for func, func_str in function_list:
    t_array = np.linspace(Xi, Xf, N_train)
    x_train = torch.from_numpy(t_array).unsqueeze(1).to(device)
    y_exact = torch.from_numpy(func(t_array)).unsqueeze(1).to(device)

    # 有限差分公式计算边界点的高阶导数，返回右端点（向后差分），左端点（向前差分）
    derivs_right, derivs_left = get_boundary_derivatives_fd(t_array, func(t_array), max_order=poly_degree)
    a_coeffs = taylor_coeffs_at_point(derivs_right, x0=1)
    b_coeffs = taylor_coeffs_at_point(derivs_left, x0=-1)

    def smooth_y(x):
        x = np.asarray(x)
        y = np.empty_like(x, dtype=np.float64)
        mask_in = (x >= -1) & (x <= 1)
        mask_left = x < -1
        mask_right = x > 1
        y[mask_in] = func(x[mask_in])
        if np.any(mask_left):
            y_left = poly_expr(b_coeffs, x[mask_left] + 1)
            y_left *= np.exp(-10 * (np.abs(x[mask_left]) - 1) ** 6)
            y[mask_left] = y_left
        if np.any(mask_right):
            y_right = poly_expr(a_coeffs, x[mask_right] - 1)
            y_right *= np.exp(-10 * (np.abs(x[mask_right]) - 1) ** 6)
            y[mask_right] = y_right
        return y

    for basis_num_val in basis_num_list:
        for shape_val in shape_list:
            print(f"\n==== Running for function={func_str}, shape={shape_val}, basis_num={basis_num_val} ====")
            shape = [shape_val]
            basis_num = [basis_num_val]
            final_pred_dict = {}
            final_sum = 0
            final_sum_test = 0
            round_time_begin = time.time()
            for j in j_list:
                results_j = []
                x = np.linspace(-C, C, N)
                for t in t_array:
                    integrand = smooth_y(x) * G_func((t - x), Q) * np.exp(1j * 2 * np.pi * j * s * (t - x))
                    result = trapz(integrand, x)
                    results_j.append(result)
                integral_trapz = np.array(results_j)
                f_j = freq_shift(integral_trapz, t_array, j, s)

                # 数据测试
                phase_factor = np.exp(1j * 2 * np.pi * j * s * t_array)
                final_pred = phase_factor * f_j

                final_pred_dict[j] = final_pred
                final_sum += final_pred

            e1 = func(t_array) - final_sum.real.squeeze()
            mse1 = np.mean(e1 ** 2)
            L2_rel_error = np.linalg.norm(e1) / np.linalg.norm(func(t_array))
            round_time_end = time.time()
            round_time_s = round_time_end - round_time_begin
            round_time_m = round_time_s / 60

            results.append({
                'function': func_str,
                'basis_num': basis_num_val,
                'shape': shape_val,
                'mse': mse1,
                'L2_rel_error': L2_rel_error,
                'time_min': round_time_m
            })
            print(f"function={func_str}, shape={shape_val}, basis_num={basis_num_val}, mse={mse1:.4e}, L2_rel_error={L2_rel_error:.4e}, time={round_time_m:.2f}min")

# 写入CSV表格
results_df = pd.DataFrame(results)
with open('results_test113.csv', 'w', encoding='utf-8') as f:
    f.write(f'j_list = {j_list}\n')
results_df.to_csv('results_test113.csv', mode='a', index=False)










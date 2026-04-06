# Xuyang Gao  2026.4.5

import torch
import torch.nn as nn
import numpy as np
import time
import csv

# CSV文件名设置
csv_best_filename = 'Transnet_best.csv'  # 汇总所有basis_num的最优结果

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
        b = np.random.rand(self.basis_num) * self.radius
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
basis_num_range = np.arange(100000, 100001, 100)
shape_range = np.arange(52, 101, 2)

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
best_results_list = []  # 存储每个basis_num的最优结果

print(f'\n开始遍历basis_num: {basis_num_range}')
print(f'shape范围: {shape_range.tolist()}\n')

for basis_num_val in basis_num_range:
    print(f'\n{"="*60}')
    print(f'处理 basis_num={basis_num_val}')
    print(f'{"="*60}')
    
    # 记录当前basis_num所有shape的开始时间
    time_start_basis_all_shapes = time.time()
    
    # 存储当前basis_num下所有shape的结果
    results_for_basis = []
    best_error = float('inf')
    best_result = None
    
    for shape_val in shape_range:
        # 记录当前shape的开始时间
        time_start_basis = time.time()
        x_train_trans = x_train.cpu().numpy().T  # (x_dim, N)
        y_train_trans = y_exact.cpu().numpy().squeeze()  # (N,)

        Basis = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_val, loc=locs[0], scale=scales[0])
        Basis.slover(x_train_trans, y_train_trans)
        model_trans = TransNet(x_dim, basis_num_val)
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

        # 计算当前shape的运行时间
        time_end_basis = time.time()
        time_elapsed = time_end_basis - time_start_basis

        # 输出：显示shape、测试误差和运行时间
        print(f'shape={shape_val:3d}, test_mse={mse1_test_trans:.6e}, test_rel_l2={L2_rel_error_test_trans:.6e}, time={time_elapsed:.4f}s')

        # 保存当前结果（包含运行时间）
        results_for_basis.append([
            x_dim,  # 维度
            basis_num_val, shape_val,
            mse1_train_trans, L2_rel_error_train_trans,  # 训练误差
            mse1_test_trans, L2_rel_error_test_trans,    # 测试误差
            time_elapsed  # 运行时间（秒）
        ])
        
        # 更新最优结果（按测试相对L2误差）
        if L2_rel_error_test_trans < best_error:
            best_error = L2_rel_error_test_trans
            best_result = results_for_basis[-1]  # 使用刚添加的结果
    
    # 计算当前basis_num所有shape的总运行时间
    time_end_basis_all_shapes = time.time()
    total_time_for_basis = time_end_basis_all_shapes - time_start_basis_all_shapes
    
    # 保存当前basis_num的所有shape结果到CSV（包含运行时间）
    csv_basis_filename = f'Transnet_basis{basis_num_val}.csv'
    with open(csv_basis_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x_dim', 'basis_num', 'shape', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test', 'time(s)'])
        writer.writerows(results_for_basis)
    
    print(f'\n所有shape结果已保存到: {csv_basis_filename}')
    
    # 找到当前basis_num的最优结果
    if best_result is not None:
        print(f'\n最优结果 (basis_num={basis_num_val}):')
        print(f"  Shape: {best_result[2]}")
        print(f"  测试MSE: {best_result[5]:.6e}")
        print(f"  测试相对L2误差: {best_result[6]:.6e}")
        print(f"  训练MSE: {best_result[3]:.6e}")
        print(f"  训练相对L2误差: {best_result[4]:.6e}")
        print(f"  该shape运行时间: {best_result[7]:.4f}秒")
        print(f"  所有shape总运行时间: {total_time_for_basis:.4f}秒")
        # 保存到汇总列表（前7列 + 所有shape的总运行时间）
        best_results_list.append(best_result[:7] + [total_time_for_basis])

# 输出结果摘要
print('\n' + '=' * 60)
print('结果摘要（每个basis_num的最优shape）:')
print('=' * 60)
print(f"{'Basis_num':<12} {'Shape':<8} {'Test MSE':<20} {'Test Rel L2':<20} {'Train MSE':<20} {'Train Rel L2':<20} {'Total Time(s)':<15}")
print('-' * 120)
for r in best_results_list:
    # r格式: [x_dim, basis_num, shape, mse_train, L2_rel_error_train, mse_test, L2_rel_error_test, total_time_for_basis]
    print(f"{r[1]:<12} {r[2]:<8} {r[5]:<20.6e} {r[6]:<20.6e} {r[3]:<20.6e} {r[4]:<20.6e} {r[7]:<15.4f}")

# 保存所有basis_num的最优结果到汇总CSV（包含所有shape的总运行时间）
with open(csv_best_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'shape', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test', 'total_time(s)'])
    writer.writerows(best_results_list)

print(f'\n所有basis_num的最优结果已保存到: {csv_best_filename}')

# 输出文件生成总结
print('\n' + '=' * 60)
print('文件生成总结:')
print('=' * 60)
print(f'汇总文件（所有basis_num的最优结果）: {csv_best_filename}')
for basis_num_val in basis_num_range:
    csv_basis_filename = f'Transnet_basis{basis_num_val}.csv'
    print(f'  每个shape的详细结果 (basis_num={basis_num_val}): {csv_basis_filename}')

time_end = time.time()
print(f"\n总运行时间：{time_end - time_begin:.2f}秒")
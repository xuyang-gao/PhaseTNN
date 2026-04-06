# Xuyang Gao 2026.3.20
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
basis_num_range = np.arange(100000, 100001, 100)
shape_range = np.arange(2, 101, 2)

# ===================== training data =====================
# 先在全区间计算精确解，再按分段点切分
x_train_np = np.linspace(Xi, Xf, N_train)
y_train_all_np = exact_y(x_train_np)  # 1D numpy array

x_train_left_mask = x_train_np < 0
x_train_right_mask = x_train_np >= 0

x_train_left_np = x_train_np[x_train_left_mask]
x_train_right_np = x_train_np[x_train_right_mask]

x_train_left = torch.from_numpy(x_train_left_np).unsqueeze(1).to(device)
x_train_right = torch.from_numpy(x_train_right_np).unsqueeze(1).to(device)

y_train_left_np = y_train_all_np[x_train_left_mask]   # 1D numpy array
y_train_right_np = y_train_all_np[x_train_right_mask]  # 1D numpy array

# ===================== testing data =====================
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
best_results_list = []  # 存储每个basis_num的最优结果

print(f'\n开始遍历basis_num: {basis_num_range}')
print(f'shape范围: {shape_range.tolist()}（左右子网络分别遍历）\n')

for basis_num_val in basis_num_range:
    print(f'\n{"="*60}')
    print(f'处理 basis_num={basis_num_val}')
    print(f'{"="*60}')

    time_start_basis_all_shapes = time.time()
    results_for_basis = []
    best_error = float('inf')
    best_result = None

    for shape_left in shape_range:
        for shape_right in shape_range:
            time_start_basis = time.time()

            # ========== 训练左侧网络 ==========
            train_time_left_start = time.time()
            x_train_left_trans = x_train_left.cpu().numpy().T  # (x_dim, N_left)

            Basis_left = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_left,
                                  loc=locs[0], scale=scales[0])
            Basis_left.slover(x_train_left_trans, y_train_left_np)
            model_left = TransNet(x_dim, basis_num_val)
            model_left.init_wb(Basis_left.weight, Basis_left.b)
            model_left.apply_sol(Basis_left.coef_sol)
            model_left = model_left.double().to(device)
            train_time_left = time.time() - train_time_left_start

            # ========== 训练右侧网络 ==========
            train_time_right_start = time.time()
            x_train_right_trans = x_train_right.cpu().numpy().T  # (x_dim, N_right)

            Basis_right = PreBasis(x_dim, basis_num_val, radius[0], shape=shape_right,
                                   loc=locs[0], scale=scales[0])
            Basis_right.slover(x_train_right_trans, y_train_right_np)
            model_right = TransNet(x_dim, basis_num_val)
            model_right.init_wb(Basis_right.weight, Basis_right.b)
            model_right.apply_sol(Basis_right.coef_sol)
            model_right = model_right.double().to(device)
            train_time_right = time.time() - train_time_right_start

            # 单侧/双侧训练时间统计
            train_time_both = train_time_left + train_time_right
            train_time_single_max = max(train_time_left, train_time_right)

            # ========== 测试误差：整个[-1,1]区间统一评估 ==========
            y_pred_test = np.zeros_like(x_test_np)
            if len(x_test_left_indices) > 0:
                x_test_left_vals = x_test[x_test_left_mask]   # (N_left, 1)
                y_pred_test[x_test_left_indices] = model_left(x_test_left_vals).detach().cpu().numpy().squeeze()
            if len(x_test_right_indices) > 0:
                x_test_right_vals = x_test[x_test_right_mask]  # (N_right, 1)
                y_pred_test[x_test_right_indices] = model_right(x_test_right_vals).detach().cpu().numpy().squeeze()

            e_test = y_test_exact_np - y_pred_test
            mse_test = np.mean(e_test ** 2)
            L2_rel_error_test = np.linalg.norm(e_test) / np.linalg.norm(y_test_exact_np)

            # ========== 训练误差：整个[-1,1]区间统一评估 ==========
            y_pred_train = np.zeros_like(x_train_np)
            if len(x_train_left_indices) > 0:
                y_pred_train[x_train_left_indices] = model_left(x_train_left).detach().cpu().numpy().squeeze()
            if len(x_train_right_indices) > 0:
                y_pred_train[x_train_right_indices] = model_right(x_train_right).detach().cpu().numpy().squeeze()

            e_train = y_train_all_np - y_pred_train
            mse_train = np.mean(e_train ** 2)
            L2_rel_error_train = np.linalg.norm(e_train) / np.linalg.norm(y_train_all_np)

            # 计算当前shape组合的运行时间
            time_end_basis = time.time()
            time_elapsed = time_end_basis - time_start_basis

            print(f'shape_left={shape_left:3d}, shape_right={shape_right:3d}, test_mse={mse_test:.6e}, test_rel_l2={L2_rel_error_test:.6e}, time={time_elapsed:.4f}s, train_time_left={train_time_left:.4f}s, train_time_right={train_time_right:.4f}s, train_time_both={train_time_both:.4f}s, train_time_single_max={train_time_single_max:.4f}s')

            results_for_basis.append([
                x_dim, basis_num_val, shape_left, shape_right,
                mse_train, L2_rel_error_train,
                mse_test, L2_rel_error_test,
                time_elapsed,
                train_time_left, train_time_right,
                train_time_both, train_time_single_max
            ])

            if L2_rel_error_test < best_error:
                best_error = L2_rel_error_test
                best_result = results_for_basis[-1]

    time_end_basis_all_shapes = time.time()
    total_time_for_basis = time_end_basis_all_shapes - time_start_basis_all_shapes
    
    # 保存当前basis_num的所有shape组合结果到CSV（包含运行时间）
    csv_basis_filename = f'Transnet_basis{basis_num_val}.csv'
    with open(csv_basis_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x_dim', 'basis_num', 'shape_left', 'shape_right', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test', 'time(s)',
                         'train_time_left(s)', 'train_time_right(s)', 'train_time_both(s)', 'train_time_single_max(s)'])
        writer.writerows(results_for_basis)
    print(f'\n所有shape组合结果已保存到: {csv_basis_filename}')

    if best_result is not None:
        print(f'\n最优结果 (basis_num={basis_num_val}):')
        print(f"  Shape Left: {best_result[2]}")
        print(f"  Shape Right: {best_result[3]}")
        print(f"  测试MSE: {best_result[6]:.6e}")
        print(f"  测试相对L2误差: {best_result[7]:.6e}")
        print(f"  训练MSE: {best_result[4]:.6e}")
        print(f"  训练相对L2误差: {best_result[5]:.6e}")
        print(f"  该shape组合运行时间: {best_result[8]:.4f}秒")
        print(f"  左侧网络训练时间: {best_result[9]:.4f}秒")
        print(f"  右侧网络训练时间: {best_result[10]:.4f}秒")
        print(f"  两侧网络训练总时间: {best_result[11]:.4f}秒")
        print(f"  单侧网络训练时间最大值: {best_result[12]:.4f}秒")
        print(f"  所有shape组合总运行时间: {total_time_for_basis:.4f}秒")
        best_results_list.append(best_result[:9] + [total_time_for_basis])

# 输出结果摘要
print('\n' + '=' * 60)
print('结果摘要（每个basis_num的最优shape组合）:')
print('=' * 60)
print(f"{'Basis_num':<12} {'Shape_L':<10} {'Shape_R':<10} {'Test MSE':<20} {'Test Rel L2':<20} {'Train MSE':<20} {'Train Rel L2':<20} {'Total Time(s)':<15}")
print('-' * 120)
for r in best_results_list:
    print(f"{r[1]:<12} {r[2]:<10} {r[3]:<10} {r[6]:<20.6e} {r[7]:<20.6e} {r[4]:<20.6e} {r[5]:<20.6e} {r[8]:<15.4f}")

# 保存汇总最优结果
with open(csv_best_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'shape_left', 'shape_right', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test', 'time(s)', 'total_time(s)'])
    writer.writerows(best_results_list)

print(f'\n所有basis_num的最优结果已保存到: {csv_best_filename}')
print('\n' + '=' * 60)
print('文件生成总结:')
print('=' * 60)
print(f'汇总文件（所有basis_num的最优shape组合）: {csv_best_filename}')
for basis_num_val in basis_num_range:
    csv_basis_filename = f'Transnet_basis{basis_num_val}.csv'
    print(f'  每个shape组合的详细结果 (basis_num={basis_num_val}): {csv_basis_filename}')

time_end = time.time()
print(f"\n总运行时间：{time_end - time_begin:.2f}秒")

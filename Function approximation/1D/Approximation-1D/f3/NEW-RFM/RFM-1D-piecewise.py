# Xuyang Gao 2026.3.24
import torch
import torch.nn as nn
import numpy as np
import time
import csv

csv_filename = 'RFM_results.csv'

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
    def __init__(self, x_dim, basis_num, a=1, b=1):
        self.basis_num = basis_num
        self.x_dim = x_dim
        self.a = a
        self.b = b
        self.weight, self.bias = self.get_basis()
        self.acc = np.tanh
        self.coef_sol = None

    def assemble_A(self, inp):
        # inp: (x_dim,N)
        # weight: (basis_num, x_dim)
        A1 = self.weight @ inp + self.bias.reshape(-1, 1)
        A1 = self.acc(A1)
        A = np.concatenate((np.ones((1, inp.shape[1])), A1), axis=0)
        return A.T

    def get_basis(self):
        # 使用均匀分布的初始化方式
        # weight:   (basis_num, x_dim)
        # bias:     (basis_num)
        basis_num = self.basis_num
        x_dim = self.x_dim
        W0 = (np.random.rand(basis_num, x_dim) * 2 - 1) * self.a
        b0 = (np.random.rand(basis_num) * 2 - 1) * self.b
        return W0, b0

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
x_dim = 1
basis_num = 100000
ab_range = np.arange(2, 201, 2)

# ===================== training data =====================
x_train_np = np.linspace(Xi, Xf, N_train)
y_train_all_np = exact_y(x_train_np)  # 1D numpy array

x_train_left_mask = x_train_np < 0
x_train_right_mask = x_train_np >= 0

x_train_left = torch.from_numpy(x_train_np[x_train_left_mask]).unsqueeze(1).to(device)
x_train_right = torch.from_numpy(x_train_np[x_train_right_mask]).unsqueeze(1).to(device)
y_train_left_np = y_train_all_np[x_train_left_mask]   # 1D numpy array
y_train_right_np = y_train_all_np[x_train_right_mask]  # 1D numpy array

# ===================== testing data =====================
x_test_np = np.linspace(Xi, Xf, N_test)
y_test_exact_np = exact_y(x_test_np)  # 1D numpy array

x_test = torch.from_numpy(x_test_np).unsqueeze(1).to(device)

x_test_left_mask = x_test_np < 0
x_test_right_mask = x_test_np >= 0
x_test_left_indices = np.where(x_test_left_mask)[0]
x_test_right_indices = np.where(x_test_right_mask)[0]

x_train_left_indices = np.where(x_train_left_mask)[0]
x_train_right_indices = np.where(x_train_right_mask)[0]

# ===================== main program =====================
time_begin = time.time()
time_tuning_start = time.time()
results_list = []

print(f'\n开始遍历范围参数ab: {ab_range}（左右子网络分别遍历）\n')

for ab_left in ab_range:
    for ab_right in ab_range:
        time_start_ab = time.time()

        # ========== 左侧训练 ==========
        train_time_left_start = time.time()
        x_train_left_trans = x_train_left.cpu().numpy().T  # (x_dim, N_left)

        Basis_left = PreBasis(x_dim, basis_num, a=ab_left, b=ab_left)
        Basis_left.slover(x_train_left_trans, y_train_left_np)
        model_left = TransNet(x_dim, basis_num)
        model_left.init_wb(Basis_left.weight, Basis_left.bias)
        model_left.apply_sol(Basis_left.coef_sol)
        model_left = model_left.double().to(device)
        train_time_left = time.time() - train_time_left_start

        # ========== 右侧训练 ==========
        train_time_right_start = time.time()
        x_train_right_trans = x_train_right.cpu().numpy().T  # (x_dim, N_right)

        Basis_right = PreBasis(x_dim, basis_num, a=ab_right, b=ab_right)
        Basis_right.slover(x_train_right_trans, y_train_right_np)
        model_right = TransNet(x_dim, basis_num)
        model_right.init_wb(Basis_right.weight, Basis_right.bias)
        model_right.apply_sol(Basis_right.coef_sol)
        model_right = model_right.double().to(device)
        train_time_right = time.time() - train_time_right_start

        # 单侧/双侧训练时间统计
        train_time_both = train_time_left + train_time_right
        train_time_single_max = max(train_time_left, train_time_right)

        # ========== 训练误差计算（全域） ==========
        y_pred_train_np = np.zeros_like(x_train_np)
        y_pred_train_np[x_train_left_indices] = model_left(x_train_left).detach().cpu().numpy().squeeze()
        y_pred_train_np[x_train_right_indices] = model_right(x_train_right).detach().cpu().numpy().squeeze()

        e1_train_trans = y_train_all_np - y_pred_train_np
        mse1_train_trans = np.mean(e1_train_trans ** 2)
        L2_rel_error_train_trans = np.linalg.norm(e1_train_trans) / np.linalg.norm(y_train_all_np)

        # ========== 测试误差计算（全域） ==========
        y_pred_test_np = np.zeros_like(x_test_np)
        y_pred_test_np[x_test_left_indices] = model_left(x_test[x_test_left_mask]).detach().cpu().numpy().squeeze()
        y_pred_test_np[x_test_right_indices] = model_right(x_test[x_test_right_mask]).detach().cpu().numpy().squeeze()

        e1_test_trans = y_test_exact_np - y_pred_test_np
        mse1_test_trans = np.mean(e1_test_trans ** 2)
        L2_rel_error_test_trans = np.linalg.norm(e1_test_trans) / np.linalg.norm(y_test_exact_np)

        # 计算当前ab组合的运行时间
        time_end_ab = time.time()
        time_elapsed = time_end_ab - time_start_ab

        # 保存结果
        results_list.append([
            x_dim,
            basis_num,
            ab_left,
            ab_right,
            mse1_train_trans, L2_rel_error_train_trans,
            mse1_test_trans, L2_rel_error_test_trans,
            time_elapsed,
            train_time_left, train_time_right,
            train_time_both, train_time_single_max
        ])

        print(f'ab_left={ab_left:3d}, ab_right={ab_right:3d}, test_rel_l2={L2_rel_error_test_trans:.6e}, time={time_elapsed:.4f}s, train_time_left={train_time_left:.4f}s, train_time_right={train_time_right:.4f}s, train_time_both={train_time_both:.4f}s, train_time_single_max={train_time_single_max:.4f}s')

time_tuning_end = time.time()
time_tuning_total = time_tuning_end - time_tuning_start

for row in results_list:
    row.append(time_tuning_total)

best_result = min(results_list, key=lambda x: x[7])

print('\n' + '=' * 80)
print('最优结果（最小test_rel_l2）:')
print('=' * 80)
print(f'最优ab_left值: {best_result[2]}')
print(f'最优ab_right值: {best_result[3]}')
print(f'MSE_train: {best_result[4]:.6e}')
print(f'L2_rel_error_train: {best_result[5]:.6e}')
print(f'MSE_test: {best_result[6]:.6e}')
print(f'L2_rel_error_test: {best_result[7]:.6e}')
print(f'单次时间: {best_result[8]:.4f}s')
print(f'左侧网络训练时间: {best_result[9]:.4f}s')
print(f'右侧网络训练时间: {best_result[10]:.4f}s')
print(f'两侧网络训练总时间: {best_result[11]:.4f}s')
print(f'单侧网络训练时间最大值: {best_result[12]:.4f}s')
print(f'调参总时间: {time_tuning_total:.2f}s')

with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['x_dim', 'basis_num', 'ab_left', 'ab_right', 'MSE_train', 'L2_rel_error_train', 'MSE_test', 'L2_rel_error_test', 'time(s)',
                     'train_time_left(s)', 'train_time_right(s)', 'train_time_both(s)', 'train_time_single_max(s)', 'tuning_time(s)'])
    writer.writerows(results_list)

print(f'\n所有结果已保存到: {csv_filename}')

time_end = time.time()
print(f"\n总运行时间：{time_end - time_begin:.2f}秒")
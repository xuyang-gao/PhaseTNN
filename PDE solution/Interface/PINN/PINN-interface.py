# PINN for 2D elliptic interface problem
# Xuyang Gao  2026.4.2


import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import gc
import time
import csv

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Current Device: {device}")

################################################### PINN Model ###########################################################
INTERFACE_CX, INTERFACE_CY = 1.0, 1.0
INTERFACE_R2 = 0.5
INTERFACE_R = np.sqrt(INTERFACE_R2)
BETA_1, BETA_2 = 1.0, 10.0


class FCNet(nn.Module):
    def __init__(self, input_dim, output_dim, width, hidden, use_bias=True):
        super(FCNet, self).__init__()
        self.width = width
        self.hidden = hidden
        self.use_bias = use_bias
        self.activation = torch.tanh

        # all linear layers
        fc_all = [nn.Linear(in_features=input_dim, out_features=width, bias=use_bias)]
        for i in range(self.hidden - 1):
            fc_all.append(nn.Linear(in_features=width, out_features=width, bias=use_bias))
        fc_all.append(nn.Linear(in_features=width, out_features=output_dim, bias=use_bias))
        self.fc_all = nn.ModuleList(fc_all)

    def forward(self, x_in):
        # input
        t = self.fc_all[0](x_in)
        # FC
        for i in range(self.hidden):
            t = self.activation(t)
            t = self.fc_all[i + 1](t)
        return t


def grad(outputs, inputs):
    """ compute the derivative of outputs associated with inputs

    Params
    ======
    outputs: (N, 1) tensor
    inputs: (N, D) tensor

    :return: (N, D) tensor
    """
    return torch.autograd.grad(outputs, inputs, grad_outputs=torch.ones_like(outputs),
                               create_graph=True)[0]


################################################### PINN Functions ###########################################################
# ============================================================
# 界面问题辅助函数
# 区域: Omega = [0,2]^2
# 界面: Gamma = {(x,y) | (x-1)^2 + (y-1)^2 = 0.5}
# Omega_1: 圆内, Omega_2: 圆外
# 真解: u1 = (x-1)^2 + (y-1)^2            在 Omega_1
#       u2 = cos(2*pi*b*x)*cos(2*pi*b*y)   在 Omega_2
# beta_1 = 1, beta_2 = 10
# ============================================================
def in_omega1(xy):
    dx = xy[:, 0] - INTERFACE_CX
    dy = xy[:, 1] - INTERFACE_CY
    return (dx ** 2 + dy ** 2) < INTERFACE_R2


def u_true_omega1(xy, a=1.0):
    """Omega_1 内真解: (x-1)^2 + (y-1)^2, 返回 (N,1)（参数 a 保留但不使用）"""
    x, y = xy[:, [0]], xy[:, [1]]
    return (x - 1.0) ** 2 + (y - 1.0) ** 2


def u_true_omega2(xy, b=1.0):
    """Omega_2 内真解: cos(2*pi*b*x)*cos(2*pi*b*y), 返回 (N,1)"""
    x, y = xy[:, [0]], xy[:, [1]]
    return np.cos(2 * np.pi * b * x) * np.cos(2 * np.pi * b * y)


def u_true_full(xy, a=1.0, b=1.0):
    """全域真解，返回 (N,1)"""
    mask1 = in_omega1(xy)
    u = np.where(mask1[:, None], u_true_omega1(xy, a=a), u_true_omega2(xy, b=b))
    return u


def f_omega1(xy):
    return np.full((xy.shape[0], 1), -4.0 * BETA_1)


def f_omega2(xy, b=1.0):
    x, y = xy[:, [0]], xy[:, [1]]
    coef = 2.0 * BETA_2 * (2 * np.pi * b) ** 2
    return coef * np.cos(2 * np.pi * b * x) * np.cos(2 * np.pi * b * y)


def g_boundary(xy, b=1.0):
    x, y = xy[:, [0]], xy[:, [1]]
    return np.cos(2 * np.pi * b * x) * np.cos(2 * np.pi * b * y)


def h1_interface(xy, a=1.0, b=1.0):
    """
    跳跃条件1: [u] = u1 - u2
             = (x-1)^2 + (y-1)^2 - cos(2*pi*b*x)*cos(2*pi*b*y)
    返回 (N,1)（参数 a 保留但不使用）
    """
    x, y = xy[:, [0]], xy[:, [1]]
    return ((x - 1.0) ** 2 + (y - 1.0) ** 2
            - np.cos(2 * np.pi * b * x) * np.cos(2 * np.pi * b * y))


def h2_interface(xy, nx, ny, a=1.0, b=1.0):
    """
    跳跃条件2: [beta grad u . n] = beta1*(grad u1 . n) - beta2*(grad u2 . n)
    grad u1 = (2*(x-1), 2*(y-1))
    grad u2 = (-2*pi*b*sin(2*pi*b*x)*cos(2*pi*b*y), -2*pi*b*cos(2*pi*b*x)*sin(2*pi*b*y))
    n 从 Omega1 指向 Omega2（单位外法向量）
    返回 (N,1)（参数 a 保留但不使用）
    """
    x, y = xy[:, 0], xy[:, 1]
    cb = 2 * np.pi * b
    # beta1 * grad u1 . n = BETA_1 * (2*(x-1)*nx + 2*(y-1)*ny)
    gu1n = BETA_1 * (2.0 * (x - 1.0) * nx + 2.0 * (y - 1.0) * ny)
    # beta2 * grad u2 . n
    gu2n = BETA_2 * cb * (-np.sin(cb * x) * np.cos(cb * y) * nx - np.cos(cb * x) * np.sin(cb * y) * ny)
    return (gu1n - gu2n)[:, None]


################################################### Sampling Functions ###########################################################
def sample_interface_points(n_gamma):
    theta = np.linspace(0, 2 * np.pi, n_gamma, endpoint=False)
    x = INTERFACE_CX + INTERFACE_R * np.cos(theta)
    y = INTERFACE_CY + INTERFACE_R * np.sin(theta)
    nx, ny = np.cos(theta), np.sin(theta)
    return np.stack([x, y], axis=1), nx, ny


def sample_domain_points(x_min=0.0, x_max=2.0, n_x=100, n_y=100):
    x_1d = np.linspace(x_min, x_max, n_x)
    y_1d = np.linspace(x_min, x_max, n_y)
    x_2d, y_2d = np.meshgrid(x_1d, y_1d)
    xy_all = np.stack([x_2d.flatten(), y_2d.flatten()], axis=1)
    mask1 = in_omega1(xy_all)
    return xy_all[mask1], xy_all[~mask1]


def sample_mesh_2d(x_mesh, y_mesh, x_min, x_max, y_min, y_max):
    x_1d = np.linspace(x_min, x_max, x_mesh)
    y_1d = np.linspace(y_min, y_max, y_mesh)
    x_2d, y_2d = np.meshgrid(x_1d, y_1d)
    return np.stack([x_2d.flatten(), y_2d.flatten()], axis=1)


def sample_nd_mesh(mesh_vec):
    """
    在[-1,1]^n上生成均匀网格点
    mesh_vec: 每个维度的网格数量列表
    """
    domain_dim = len(mesh_vec)
    x_domain_standard = []
    temp_ones = np.ones(mesh_vec)
    for i in range(domain_dim):
        mesh_1d = np.linspace(-1, 1, mesh_vec[i])
        dim_array = np.ones(domain_dim, int)
        dim_array[i] = -1
        mesh_nd = mesh_1d.reshape(dim_array) * temp_ones
        x_domain_standard.append(mesh_nd.flatten())
    x_domain_standard = np.stack(x_domain_standard, axis=1)
    return x_domain_standard


def sample_nd_mesh_bd(mesh_vec):
    """
    在[-1,1]^n的边界上生成均匀网格点
    mesh_vec: 每个维度的网格数量列表
    """
    domain_dim = len(mesh_vec)
    if domain_dim >= 2:
        sample_all = []
        for i in range(domain_dim):
            bd_samples = sample_nd_mesh(np.delete(mesh_vec, i))
            side1 = np.insert(bd_samples, obj=i, values=1, axis=1)
            side2 = np.insert(bd_samples, obj=i, values=-1, axis=1)
            sample_all.append(side1)
            sample_all.append(side2)
        box_bd = np.concatenate(sample_all, axis=0)
    else:
        box_bd = np.array([[-1], [1]])
    return box_bd


def shift2range(x, domain_range):
    lb, ub = domain_range[:, 0], domain_range[:, 1]
    return (x * 0.5 + 0.5) * (ub - lb) + lb


################################################### Training Functions ###########################################################
def pde_residual(model, x_in, beta, f_target):
    x_in.requires_grad_(True)
    u = model(x_in)
    uxuy = grad(u, x_in)
    u_xx = grad(uxuy[:, [0]], x_in)[:, [0]]
    u_yy = grad(uxuy[:, [1]], x_in)[:, [1]]
    return -beta * (u_xx + u_yy) - f_target


def interface_flux(model, x_gamma, nx_gamma, ny_gamma):
    x_gamma.requires_grad_(True)
    u = model(x_gamma)
    uxuy = grad(u, x_gamma)
    return uxuy[:, [0]] * nx_gamma + uxuy[:, [1]] * ny_gamma


def train_adam_step(model1, model2, optimizer, scheduler, criterion, x1_pde, x2_pde, x_bd, x_gamma, nx_t, ny_t,
                    target_pde1, target_pde2, target_bd, target_h1, target_h2,
                    lam_pde1, lam_pde2, lam_bd, lam_h1, lam_h2):
    optimizer.zero_grad()
    loss_pde1 = criterion(pde_residual(model1, x1_pde, BETA_1, target_pde1), torch.zeros_like(target_pde1))
    loss_pde2 = criterion(pde_residual(model2, x2_pde, BETA_2, target_pde2), torch.zeros_like(target_pde2))
    loss_bd = criterion(model2(x_bd), target_bd)
    jump_u = model1(x_gamma) - model2(x_gamma)
    loss_h1 = criterion(jump_u, target_h1)
    jump_flux = BETA_1 * interface_flux(model1, x_gamma, nx_t, ny_t) - BETA_2 * interface_flux(model2, x_gamma, nx_t, ny_t)
    loss_h2 = criterion(jump_flux, target_h2)

    loss = lam_pde1 * loss_pde1 + lam_pde2 * loss_pde2 + lam_bd * loss_bd + lam_h1 * loss_h1 + lam_h2 * loss_h2
    loss.backward()
    optimizer.step()
    scheduler.step()
    return loss.item(), loss_pde1.item(), loss_pde2.item(), loss_bd.item(), loss_h1.item(), loss_h2.item()


################################################### Evaluation Functions ###########################################################
def check_sol(model1, model2, x_test, target_test):
    """评估两个子域网络耦合后的全域误差"""
    model1.eval()
    model2.eval()
    with torch.no_grad():
        x_test_np = x_test.cpu().numpy()
        mask1_np = in_omega1(x_test_np)
        mask1 = torch.from_numpy(mask1_np).to(device)

        y_hat = torch.zeros((x_test.shape[0], 1), dtype=x_test.dtype, device=x_test.device)
        if mask1.any():
            y_hat[mask1] = model1(x_test[mask1])
        if (~mask1).any():
            y_hat[~mask1] = model2(x_test[~mask1])

        mse = nn.MSELoss()(y_hat, target_test).item()
        y_hat_np = y_hat.cpu().numpy()
        target_test_np = target_test.cpu().numpy()
        rel_l2 = np.linalg.norm(y_hat_np - target_test_np) / np.linalg.norm(target_test_np)

    model1.train()
    model2.train()
    info = {}
    info['fitted'] = y_hat_np
    return mse, rel_l2, info


#################################################################  Main ############################################################
if __name__ == "__main__":
    x_min, x_max = 0.0, 2.0
    y_min, y_max = 0.0, 2.0

    # 真解参数
    b_freq = 8.0

    # 采样分辨率
    n_x = 100
    n_y = 100
    n_bd = 100
    n_gamma = 300
    n_test = 200

    # PINN 网络参数（两个子域网络）
    width_range1 = [5000]
    width_range2 = [5000]
    hidden = 1

    # 训练参数
    epochs_adam = 10000  # Adam训练轮数
    lr = 0.001
    gamma = 0.7
    step_size = 2000

    # loss 各项权重
    lam_pde1, lam_pde2 = 1.0, 1.0
    lam_bd, lam_h1, lam_h2 = 10.0, 10.0, 10.0

    # 存储结果
    results = []
    all_results_data = {}  # 保存每个宽度组合的详细数据

    print("使用双网络PINN求解2D椭圆界面问题")
    print(f"网络宽度范围: width1={width_range1}, width2={width_range2}")

    print('Sampling:')
    xy1, xy2 = sample_domain_points(x_min, x_max, n_x=n_x, n_y=n_y)
    xy_gamma, nx_gamma, ny_gamma = sample_interface_points(n_gamma)
    domain_range = np.array([[x_min, x_max], [y_min, y_max]])
    xy_bd = shift2range(sample_nd_mesh_bd(mesh_vec=[n_bd, n_bd]), domain_range)
    xy_test = sample_mesh_2d(n_test, n_test, x_min, x_max, y_min, y_max)

    target_pde1 = f_omega1(xy1)
    target_pde2 = f_omega2(xy2, b=b_freq)
    target_bd = g_boundary(xy_bd, b=b_freq)
    target_h1 = h1_interface(xy_gamma, b=b_freq)
    target_h2 = h2_interface(xy_gamma, nx_gamma, ny_gamma, b=b_freq)
    target_test = u_true_full(xy_test, b=b_freq)

    print('\tOmega1 points:', xy1.shape)
    print('\tOmega2 points:', xy2.shape)
    print('\tGamma points:', xy_gamma.shape)
    print('\tBoundary points:', xy_bd.shape)
    print('\tTest points:', xy_test.shape)

    x1_pde = torch.from_numpy(xy1).to(device)
    x2_pde = torch.from_numpy(xy2).to(device)
    x_bd = torch.from_numpy(xy_bd).to(device)
    x_gamma = torch.from_numpy(xy_gamma).to(device)
    x_test = torch.from_numpy(xy_test).to(device)

    nx_t = torch.from_numpy(nx_gamma[:, None]).to(device)
    ny_t = torch.from_numpy(ny_gamma[:, None]).to(device)

    target_pde1_t = torch.from_numpy(target_pde1).to(device)
    target_pde2_t = torch.from_numpy(target_pde2).to(device)
    target_bd_t = torch.from_numpy(target_bd).to(device)
    target_h1_t = torch.from_numpy(target_h1).to(device)
    target_h2_t = torch.from_numpy(target_h2).to(device)
    target_test_t = torch.from_numpy(target_test).to(device)

    criterion = nn.MSELoss()

    print(f'\n开始遍历网络宽度组合...\n')

    # 遍历网络宽度组合
    for width1 in width_range1:
        for width2 in width_range2:
            print(f'Width1={width1}, Width2={width2} .....................')

            model1 = FCNet(input_dim=2, output_dim=1, width=width1, hidden=hidden).to(device)
            model2 = FCNet(input_dim=2, output_dim=1, width=width2, hidden=hidden).to(device)

            optimizer_adam = optim.Adam(list(model1.parameters()) + list(model2.parameters()), lr=lr)
            lr_scheduler = StepLR(optimizer_adam, step_size=step_size, gamma=gamma)

            t1 = time.time()
            model1.train()
            model2.train()

            for epoch in range(epochs_adam):
                loss, loss_pde1, loss_pde2, loss_bd, loss_h1, loss_h2 = train_adam_step(
                    model1, model2, optimizer_adam, lr_scheduler, criterion,
                    x1_pde, x2_pde, x_bd, x_gamma, nx_t, ny_t,
                    target_pde1_t, target_pde2_t, target_bd_t, target_h1_t, target_h2_t,
                    lam_pde1, lam_pde2, lam_bd, lam_h1, lam_h2,
                )
                if epoch % 1000 == 0:
                    print(f'  Epoch {epoch}, Loss: {loss:.6e}, PDE1: {loss_pde1:.3e}, PDE2: {loss_pde2:.3e}, BD: {loss_bd:.3e}, H1: {loss_h1:.3e}, H2: {loss_h2:.3e}')

            solve_time = time.time() - t1

            mse_test, rel_l2, info = check_sol(model1, model2, x_test, target_test_t)
            fitted_test = info['fitted']

            print(f'width1={width1:4d}, width2={width2:4d}, time={solve_time:.4f}s, test_mse={mse_test:.6e}, rel_l2={rel_l2:.6e}\n')

            results.append({
                'width1': width1,
                'width2': width2,
                'test_mse': mse_test,
                'rel_l2': rel_l2,
                'solve_time': solve_time,
            })

            # 保存每个宽度组合的详细数据
            target_test_np = target_test_t.cpu().numpy()
            pointwise_error = fitted_test - target_test_np
            abs_error = np.abs(pointwise_error)

            key = f'width1_{width1}_width2_{width2}'
            all_results_data[key] = {
                'fitted_test': fitted_test,
                'target_test': target_test_np,
                'x_test': xy_test,
                'pointwise_error': pointwise_error,
                'abs_error': abs_error,
                'test_mse': mse_test,
                'rel_l2': rel_l2,
                'solve_time': solve_time,
                'model1_state_dict': {k: v.detach().cpu().clone() for k, v in model1.state_dict().items()},
                'model2_state_dict': {k: v.detach().cpu().clone() for k, v in model2.state_dict().items()},
            }

            del model1, model2, optimizer_adam, lr_scheduler
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    print('\n' + '=' * 60)
    print('结果摘要:')
    print('=' * 60)
    print(f"{'Width1':<8} {'Width2':<8} {'Test MSE':<20} {'Rel L2':<20} {'Time(s)':<10}")
    print('-' * 75)
    for r in results:
        print(f"{r['width1']:<8} {r['width2']:<8} {r['test_mse']:<20.6e} {r['rel_l2']:<20.6e} {r['solve_time']:<10.4f}")

    csv_filename = 'results_pinn_interface2d.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['width1', 'width2', 'test_mse', 'rel_l2', 'solve_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f'\n结果已保存到: {csv_filename}')

    # 保存每个宽度组合的详细数据（用于后续绘图）
    print('\n保存每个宽度组合的详细数据...')
    for width1 in width_range1:
        for width2 in width_range2:
            key = f'width1_{width1}_width2_{width2}'
            data = all_results_data[key]

            npz_filename = f'pinn_interface2d_w1_{width1}_w2_{width2}.npz'
            save_dict = {
                'fitted_test': data['fitted_test'],
                'target_test': data['target_test'],
                'x_test': data['x_test'],
                'pointwise_error': data['pointwise_error'],
                'abs_error': data['abs_error'],
                'width1': width1,
                'width2': width2,
                'test_mse': data['test_mse'],
                'rel_l2': data['rel_l2'],
                'solve_time': data['solve_time'],
                'hidden': hidden,
                'domain_range': np.array([[x_min, x_max], [y_min, y_max]]),
                'beta_1': BETA_1,
                'beta_2': BETA_2,
                'b_freq': b_freq,
                'epochs_adam': epochs_adam,
                'lam_pde1': lam_pde1,
                'lam_pde2': lam_pde2,
                'lam_bd': lam_bd,
                'lam_h1': lam_h1,
                'lam_h2': lam_h2,
            }
            np.savez_compressed(npz_filename, **save_dict)

            model_filename = f'pinn_interface2d_w1_{width1}_w2_{width2}.pth'
            torch.save(
                {
                    'model1_state_dict': data['model1_state_dict'],
                    'model2_state_dict': data['model2_state_dict'],
                    'width1': width1,
                    'width2': width2,
                    'hidden': hidden,
                    'input_dim': 2,
                    'output_dim': 1,
                },
                model_filename,
            )

            print(f'  w1={width1}, w2={width2}: {npz_filename} (rel_l2={data["rel_l2"]:.6e})')

    print('\n所有宽度组合的数据和模型已保存完成！')


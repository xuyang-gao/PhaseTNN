# Xuyang Gao  2026.4.5
# PINN for Nonlinear Helmholtz
# 求解 1D 非线性方程: d²u/dx² - λu + β sin(u) = f(x)
# 其中 λ = 50, β = 10
# 真解: u(x) = sin(3πax + 3π/20) cos(4πax - 2π/5) + 3/2 + x/10
# 边界条件: u(-1) = u_true(-1), u(1) = u_true(1)
# f(x) = u''(x) - λu(x) + β sin(u(x))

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
            t = self.fc_all[i+1](t)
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
def pde_loss(x_pde, model, target_pde, lambda_val=50.0, beta_val=10.0):
    """计算PDE残差: d²u/dx² - λu + β sin(u) = f(x)"""
    x_pde.requires_grad_(True)
    u_pde = model(x_pde)

    grad_u = grad(u_pde, x_pde)
    u_x = grad_u[:, [0]]
    u_xx = grad(u_x, x_pde)[:, [0]]

    # PDE: d²u/dx² - λu + β sin(u) = f(x)
    pde_residual = u_xx - lambda_val * u_pde + beta_val * torch.sin(u_pde) - target_pde
    return pde_residual


def u_true(x_in, a_param):
    """True solution: u(x) = sin(3πax + 3π/20) cos(4πax - 2π/5) + 3/2 + x/10"""
    x = x_in[:, [0]]
    a = a_param
    term1 = np.sin(3 * np.pi * a * x + 3 * np.pi / 20)
    term2 = np.cos(4 * np.pi * a * x - 2 * np.pi / 5)
    return term1 * term2 + 3.0 / 2.0 + x / 10.0


def rhs(x_in, a_param, lambda_val=50.0, beta_val=10.0):
    """f(x) = u''(x) - λu(x) + β sin(u(x))"""
    x = x_in[:, [0]]
    a = a_param
    u_val = u_true(x_in, a_param)
    
    # 计算 u''(x)
    A = 3 * np.pi * a * x + 3 * np.pi / 20
    B = 4 * np.pi * a * x - 2 * np.pi / 5
    sin_A = np.sin(A)
    cos_A = np.cos(A)
    sin_B = np.sin(B)
    cos_B = np.cos(B)
    u_double_prime = -25 * (np.pi * a) ** 2 * sin_A * cos_B - 24 * (np.pi * a) ** 2 * cos_A * sin_B
    
    return u_double_prime - lambda_val * u_val + beta_val * np.sin(u_val)


################################################### Training Functions ###########################################################
def train_adam(model, optimizer_adam, lr_scheduler, x_pde, x_bd, target_pde, target_bd, criterion, lambda_val, beta_val):
    """使用Adam优化器训练一步"""
    optimizer_adam.zero_grad()
    
    # PDE loss
    pde_residual = pde_loss(x_pde, model, target_pde, lambda_val, beta_val)
    loss_pde = criterion(pde_residual, torch.zeros_like(pde_residual))

    # Boundary loss
    u_bd = model(x_bd)
    loss_bd = criterion(u_bd, target_bd)

    # Total loss
    loss = loss_pde + loss_bd

    loss.backward()
    optimizer_adam.step()
    lr_scheduler.step()
    
    return loss.item(), loss_pde.item(), loss_bd.item()


################################################### Sampling Functions ###########################################################
def sample_1d_mesh(x_mesh, x_min=-1, x_max=1):
    x_1d = np.linspace(x_min, x_max, x_mesh)
    return x_1d[:, np.newaxis]


################################################### Evaluation Functions ###########################################################
def check_sol(model, x_test, target_test, criterion):
    """评估模型在测试集上的性能"""
    model.eval()
    with torch.no_grad():
        y_hat = model(x_test)
        mse = criterion(y_hat, target_test).item()
        
        # 转换为numpy计算相对误差
        y_hat_np = y_hat.cpu().numpy()
        target_test_np = target_test.cpu().numpy()
        rel_l2 = np.linalg.norm(y_hat_np - target_test_np) / np.linalg.norm(target_test_np)
    
    model.train()
    return mse, rel_l2, y_hat_np


#################################################################  Main ############################################################
if __name__ == "__main__":
    # 问题参数
    lambda_val = 50.0
    beta_val = 10.0
    
    # 求解区域
    x_min, x_max = -1, 1

    N_train = 2001
    N_test = 8000

    # PINN 网络参数
    width_range = np.arange(2000, 2001, 500)  # 神经网络宽度
    hidden = 1  # 隐藏层数
    
    # 训练参数
    epochs_adam = 10000  # Adam训练轮数
    lr = 0.001
    gamma = 0.7
    step_size = 2000

    # 遍历a值的范围
    a_range = np.arange(50, 51, 2)

    all_results = []  # 存储所有 (a, width) 的结果摘要
    all_results_data = {}  # 保存每个(a, width)组合的详细数据
    
    print("使用PINN求解非线性Helmholtz方程")
    print(f"网络宽度范围: {width_range.tolist()}")

    # training samples（在循环外生成，避免重复）
    print('\nSampling:')
    x_pde = sample_1d_mesh(N_train, x_min=x_min, x_max=x_max)
    x_bd = np.array([[-1.0], [1.0]])
    
    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points: x_bd', x_bd.shape)
    print(f'\n开始遍历a值: {a_range.tolist()}')
    print(f'对于每个a值，将遍历width值: {width_range.tolist()}\n')

    criterion = nn.MSELoss()

    for a_param in a_range:
        print('=' * 60)
        print(f'处理 a = {a_param}')
        print('=' * 60)

        # 测试样本
        x_test = sample_1d_mesh(x_mesh=N_test, x_min=x_min, x_max=x_max)
        target_test = u_true(x_test, a_param)
        
        # 计算PDE右端项和边界条件
        target_pde_np = rhs(x_pde, a_param, lambda_val, beta_val)
        target_bd_np = u_true(x_bd, a_param)  # Dirichlet BC
        
        # 转换为torch张量
        x_pde_torch = torch.from_numpy(x_pde).to(device)
        x_bd_torch = torch.from_numpy(x_bd).to(device)
        x_test_torch = torch.from_numpy(x_test).to(device)
        
        target_pde_torch = torch.from_numpy(target_pde_np).to(device)
        target_bd_torch = torch.from_numpy(target_bd_np).to(device)
        target_test_torch = torch.from_numpy(target_test).to(device)

        for width in width_range:
            print(f'  width={width} .....................')
            
            # 创建模型
            model = FCNet(input_dim=1, output_dim=1, width=width, hidden=hidden).to(device)
            
            # 优化器
            optimizer_adam = optim.Adam(model.parameters(), lr=lr)
            lr_scheduler = StepLR(optimizer_adam, step_size=step_size, gamma=gamma)
            
            # 训练开始时间
            t1 = time.time()
            model.train()
            for epoch in range(epochs_adam):
                loss, loss_pde, loss_bd = train_adam(
                    model, optimizer_adam, lr_scheduler, x_pde_torch, x_bd_torch, 
                    target_pde_torch, target_bd_torch, criterion, lambda_val, beta_val
                )
                if epoch % 1000 == 0:
                    print(f'    Epoch {epoch}, Loss: {loss:.6e}')
            
            # 训练结束时间
            t2 = time.time()
            solve_time = t2 - t1
            
            # 评估模型
            mse_test, rel_l2, fitted_test = check_sol(model, x_test_torch, target_test_torch, criterion)
            
            print(f'    width={width:4d}, time={solve_time:.4f}s, test_mse={mse_test:.6e}, rel_l2={rel_l2:.6e}')

            # 保存结果摘要
            all_results.append({
                'a': a_param,
                'width': width,
                'test_mse': mse_test,
                'rel_l2': rel_l2,
                'solve_time': solve_time
            })

            # 保存每个(a, width)组合的详细数据
            pointwise_error = fitted_test - target_test
            abs_error = np.abs(pointwise_error)
            
            key = f'a{a_param}_width{width}'
            all_results_data[key] = {
                'fitted_test': fitted_test,
                'target_test': target_test,
                'x_test': x_test,
                'pointwise_error': pointwise_error,
                'abs_error': abs_error,
                'a': a_param,
                'width': width,
                'test_mse': mse_test,
                'rel_l2': rel_l2,
                'solve_time': solve_time,
                'model_state_dict': {k: v.cpu() for k, v in model.state_dict().items()}
            }

            # 清理内存
            del model, optimizer_adam, lr_scheduler
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        
        del x_test, target_test
        gc.collect()
        print()

    # 输出结果摘要
    print('\n' + '=' * 80)
    print('结果摘要:')
    print('=' * 80)
    print(f"{'a':<6} {'Width':<12} {'Test MSE':<20} {'Rel L2':<20} {'Time(s)':<10}")
    print('-' * 80)
    for r in all_results:
        print(f"{r['a']:<6} {r['width']:<12} {r['test_mse']:<20.6e} {r['rel_l2']:<20.6e} {r['solve_time']:<10.4f}")

    # 将结果写入CSV文件
    csv_filename = 'results_pinn_nonlinear_helmholtz.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['a', 'width', 'test_mse', 'rel_l2', 'solve_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for r in all_results:
            writer.writerow({
                'a': r['a'],
                'width': r['width'],
                'test_mse': r['test_mse'],
                'rel_l2': r['rel_l2'],
                'solve_time': r['solve_time']
            })

    print(f'\n结果已保存到: {csv_filename}')

    # 保存每个(a, width)组合的详细数据
    print('\n保存每个(a, width)组合的详细数据...')
    for a_param in a_range:
        for width in width_range:
            key = f'a{a_param}_width{width}'
            if key not in all_results_data:
                continue
            
            data = all_results_data[key]
            
            npz_filename = f'pinn_nh_a{a_param}_width{width}.npz'
            
            # 保存数据
            save_dict = {
                'fitted_test': data['fitted_test'],
                'target_test': data['target_test'],
                'x_test': data['x_test'],
                'pointwise_error': data['pointwise_error'],
                'abs_error': data['abs_error'],
                'a': data['a'],
                'width': data['width'],
                'test_mse': data['test_mse'],
                'rel_l2': data['rel_l2'],
                'solve_time': data['solve_time'],
                'hidden': hidden,
                'domain_range': np.array([[x_min, x_max]]),
                'lambda_val': lambda_val,
                'beta_val': beta_val,
                'N_test': N_test,
                'epochs_adam': epochs_adam,
            }
            
            np.savez_compressed(npz_filename, **save_dict)
            
            # 保存模型
            model_filename = f'pinn_nh_a{a_param}_width{width}.pth'
            torch.save({
                'model_state_dict': data['model_state_dict'],
                'width': width,
                'hidden': hidden,
                'input_dim': 1,
                'output_dim': 1,
                'a': a_param
            }, model_filename)
    
    print(f'所有(a, width)组合的数据已保存完成！')
    print('=' * 80)

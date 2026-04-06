# PINN for Wave equation (1D space + time)
# Xuyang Gao  2026.4.5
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
def pde_loss(x_pde, model, c):
    """计算PDE残差: u_tt - c * u_xx = 0"""
    x_pde.requires_grad_(True)
    u_pde = model(x_pde)

    grad_u = grad(u_pde, x_pde)
    u_t = grad_u[:, [0]]
    u_x = grad_u[:, [1]]

    u_tt = grad(u_t, x_pde)[:, [0]]
    u_xx = grad(u_x, x_pde)[:, [1]]

    pde_residual = u_tt - c * u_xx
    return pde_residual


def uu_t(x_ic, model):
    """计算初始条件: u 和 u_t"""
    x_ic.requires_grad_(True)
    u = model(x_ic)

    grad_u = grad(u, x_ic)
    u_t = grad_u[:, [0]]
    return u, u_t


def u_true(x_in, a=1.0, b=1.0):
    """
    波动方程真解: u(x,t) = 0.5*(sin(4πa x + b t) + sin(4πa x - b t))
    x_in: (N, 2) -> [t, x]
    a: 空间参数
    b: 时间参数
    """
    t = x_in[:, [0]]
    x = x_in[:, [1]]
    return 0.5 * (np.sin(4 * np.pi * a * x + b * t) + np.sin(4 * np.pi * a * x - b * t))


def u_t_true(x_in, a=1.0, b=1.0):
    """
    真解的时间导数: u_t = 0.5*b*(cos(4πa x + b t) - cos(4πa x - b t))
    x_in: (N, 2) -> [t, x]
    a: 空间参数
    b: 时间参数
    """
    t = x_in[:, [0]]
    x = x_in[:, [1]]
    return 0.5 * b * (np.cos(4 * np.pi * a * x + b * t) - np.cos(4 * np.pi * a * x - b * t))


################################################### Training Functions ###########################################################
def train_adam(model, optimizer_adam, lr_scheduler, x_pde, x_bd, x_ic, target_bd, target_ic, target_ic_ut, c, criterion):
    """使用Adam优化器训练一步"""
    optimizer_adam.zero_grad()
    
    # PDE loss
    pde_residual = pde_loss(x_pde, model, c)
    loss_pde = criterion(pde_residual, torch.zeros_like(pde_residual))

    # Boundary loss
    u_bd = model(x_bd)
    loss_bd = criterion(u_bd, target_bd)

    # Initial condition loss
    u_ic, ut_ic = uu_t(x_ic, model)
    loss_ic = criterion(u_ic, target_ic)
    loss_ic_ut = criterion(ut_ic, target_ic_ut)

    # Total loss
    loss = loss_pde + loss_bd + loss_ic + loss_ic_ut

    loss.backward()
    optimizer_adam.step()
    lr_scheduler.step()
    
    return loss.item(), loss_pde.item(), loss_bd.item(), loss_ic.item(), loss_ic_ut.item()


################################################### Sampling Functions ###########################################################
def sample_mesh_2d(t_mesh, x_mesh, t_min, t_max, x_min, x_max):
    """在[t_min,t_max]×[x_min,x_max] 上的规则网格采样，返回 [t, x]"""
    t_1d = np.linspace(t_min, t_max, t_mesh)
    x_1d = np.linspace(x_min, x_max, x_mesh)
    t_2d, x_2d = np.meshgrid(t_1d, x_1d)
    return np.stack([t_2d.flatten(), x_2d.flatten()], axis=1)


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
    """
    将[-1,1]^n的点映射到实际域范围
    x: (N, dim) 在[-1,1]^n中的点
    domain_range: (dim, 2) 每行的[min, max]
    """
    lb = domain_range[:, 0]
    ub = domain_range[:, 1]
    x_shifted = (x * 0.5 + 0.5) * (ub - lb) + lb
    return x_shifted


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
    info = {}
    info['fitted'] = y_hat_np
    return mse, rel_l2, info


#################################################################  Main ############################################################
if __name__ == "__main__":
    # variables: [t, x]
    # setup the points: (x_bd, x_pde, x_ic)
    t_min, t_max = 0.0, 1.0
    x_min, x_max = 0.0, 1.0

    # 真解参数
    a = 6.0  # 空间参数
    b = 100.0  # 时间参数

    # 波速系数 c: u_tt - c u_xx = 0
    # u_tt = -b² u, u_xx = -(4πa)² u
    # c = b² / (4πa)² = b² / (16π²a²)
    c = (b ** 2) / ((4 * np.pi * a) ** 2)

    # 采样分辨率
    N_t_train = 100
    N_x_train = 100
    N_t_test = 200
    N_x_test = 200

    # PINN 网络参数
    # width_range = [100, 250, 500, 750, 1000]  # 神经网络宽度
    width_range = np.arange(500, 5001, 500)
    hidden = 1  # 隐藏层数
    
    # 训练参数
    epochs_adam = 10000  # Adam训练轮数
    lr = 0.001
    gamma = 0.7
    step_size = 2000

    # 存储结果
    results = []
    all_results_data = {}  # 保存每个宽度的详细数据
    
    print("使用PINN求解波动方程")
    print(f"网络宽度范围: {width_range}")

    # training samples（在循环外生成，避免重复）
    print('Sampling:')
    x_pde = sample_mesh_2d(t_mesh=N_t_train, x_mesh=N_x_train,
                           t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max)

    # 在[-1,1]^2的边界上生成网格点，然后映射到实际域
    domain_range = np.array([[t_min, t_max], [x_min, x_max]])
    x_bd_standard_all = sample_nd_mesh_bd(mesh_vec=[500, 500])
    
    # 初始条件点：从边界采样中提取t=-1的点（在过滤前提取）
    x_ic_standard = x_bd_standard_all[x_bd_standard_all[:, 0] == -1]
    x_ic = shift2range(x_ic_standard, domain_range)
    
    # 过滤：只保留t在[-1,1]范围内的边界点（对应x方向的边界）
    x_bd_standard = x_bd_standard_all[x_bd_standard_all[:, 0] < 1]
    x_bd_standard = x_bd_standard[x_bd_standard[:, 0] > -1]
    
    # 映射到实际域
    x_bd = shift2range(x_bd_standard, domain_range)
    
    # 计算边界和初始条件的真值目标
    target_bd = u_true(x_bd, a=a, b=b)
    target_ic = u_true(x_ic, a=a, b=b)
    # 初始速度：使用真解的时间导数
    target_ic_ut = u_t_true(x_ic, a=a, b=b)

    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points (Dirichlet):', x_bd.shape)
    print('\tInitial condition points:', x_ic.shape)
    print(f'\tUsing PINN with width range: {width_range}')

    # 测试样本
    x_test = sample_mesh_2d(t_mesh=N_t_test, x_mesh=N_x_test,
                           t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max)
    target_test = u_true(x_test, a=a, b=b)
    print('\tTest points: x_test', x_test.shape)
    print(f'\tWave方程参数: a={a}, b={b}, c={c:.6e}')

    # 转换为torch张量
    x_pde = torch.from_numpy(x_pde).to(device)
    x_bd = torch.from_numpy(x_bd).to(device)
    x_ic = torch.from_numpy(x_ic).to(device)
    x_test = torch.from_numpy(x_test).to(device)
    
    target_bd = torch.from_numpy(target_bd).to(device)
    target_ic = torch.from_numpy(target_ic).to(device)
    target_ic_ut = torch.from_numpy(target_ic_ut).to(device)
    target_test = torch.from_numpy(target_test).to(device)

    criterion = nn.MSELoss()

    print(f'\n开始遍历网络宽度: {width_range}\n')

    # 遍历网络宽度
    for width in width_range:
        print(f'Width={width} .....................')
        
        # 创建模型
        model = FCNet(input_dim=2, output_dim=1, width=width, hidden=hidden).to(device)
        
        # 优化器
        optimizer_adam = optim.Adam(model.parameters(), lr=lr)
        lr_scheduler = StepLR(optimizer_adam, step_size=step_size, gamma=gamma)
        
        # 训练开始时间
        t1 = time.time()
        
        # Adam训练
        model.train()
        for epoch in range(epochs_adam):
            loss, loss_pde, loss_bd, loss_ic, loss_ic_ut = train_adam(
                model, optimizer_adam, lr_scheduler, x_pde, x_bd, x_ic, 
                target_bd, target_ic, target_ic_ut, c, criterion
            )
            if epoch % 1000 == 0:
                print(f'  Epoch {epoch}, Loss: {loss:.6e}')
        
        # 训练结束时间
        t2 = time.time()
        solve_time = t2 - t1
        
        # 评估模型
        mse_test, rel_l2, info = check_sol(model, x_test, target_test, criterion)
        fitted_test = info['fitted']
        
        # 输出结果
        print(f'width={width:4d}, time={solve_time:.4f}s, test_mse={mse_test:.6e}, rel_l2={rel_l2:.6e}\n')

        # 保存结果
        results.append({
            'width': width,
            'test_mse': mse_test,
            'rel_l2': rel_l2,
            'solve_time': solve_time
        })

        # 保存每个宽度的详细数据
        target_test_np = target_test.cpu().numpy()
        x_test_np = x_test.cpu().numpy()
        pointwise_error = fitted_test - target_test_np
        abs_error = np.abs(pointwise_error)
        
        all_results_data[f'width_{width}'] = {
            'fitted_test': fitted_test,
            'target_test': target_test_np,
            'x_test': x_test_np,
            'pointwise_error': pointwise_error,
            'abs_error': abs_error,
            'test_mse': mse_test,
            'rel_l2': rel_l2,
            'solve_time': solve_time,
            'model_state_dict': model.state_dict().copy()
        }

        # 清理内存
        del model, optimizer_adam, lr_scheduler
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # 输出结果摘要
    print('\n' + '=' * 60)
    print('结果摘要:')
    print('=' * 60)
    print(f"{'Width':<8} {'Test MSE':<20} {'Rel L2':<20} {'Time(s)':<10}")
    print('-' * 60)
    for r in results:
        print(f"{r['width']:<8} {r['test_mse']:<20.6e} {r['rel_l2']:<20.6e} {r['solve_time']:<10.4f}")

    # 将结果写入CSV文件
    csv_filename = 'results_pinn_wave1d.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['width', 'test_mse', 'rel_l2', 'solve_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for r in results:
            writer.writerow({
                'width': r['width'],
                'test_mse': r['test_mse'],
                'rel_l2': r['rel_l2'],
                'solve_time': r['solve_time']
            })

    print(f'\n结果已保存到: {csv_filename}')

    # 保存每个宽度的详细数据（用于后续绘图）
    print('\n保存每个宽度的详细数据...')
    for width in width_range:
        key = f'width_{width}'
        data = all_results_data[key]
        
        npz_filename = f'pinn_wave1d_width_{width}.npz'
        
        # 保存数据
        save_dict = {
            'fitted_test': data['fitted_test'],
            'target_test': data['target_test'],
            'x_test': data['x_test'],
            'pointwise_error': data['pointwise_error'],
            'abs_error': data['abs_error'],
            'width': width,
            'test_mse': data['test_mse'],
            'rel_l2': data['rel_l2'],
            'solve_time': data['solve_time'],
            'hidden': hidden,
            'domain_range': np.array([[t_min, t_max], [x_min, x_max]]),
            'a': a,
            'b': b,
            'c': c,
            'N_t_test': N_t_test,
            'N_x_test': N_x_test,
            'epochs_adam': epochs_adam,
        }
        
        np.savez_compressed(npz_filename, **save_dict)
        print(f'  width={width}: {npz_filename} (rel_l2={data["rel_l2"]:.6e})')
        
        # 保存模型
        model_filename = f'pinn_wave1d_width_{width}.pth'
        torch.save({
            'model_state_dict': data['model_state_dict'],
            'width': width,
            'hidden': hidden,
            'input_dim': 2,
            'output_dim': 1
        }, model_filename)
    
    print(f'\n所有宽度的数据和模型已保存完成！')

# Xuyang Gao  2026.4.5
# Transnet for 1D Helmholtz
import numpy as np
import torch.nn as nn
import gc
import time
import csv
from scipy.special import j0, j1  # Import Bessel functions

class TransNet(object):
    def __init__(self, x_dim, basis_num, include_const=True, nlin_type='tanh'):
        self.x_dim = x_dim
        self.include_const = include_const
        self.basis_num = basis_num
        self.nlin_type = nlin_type

        # basis evaluate range
        self.eval_range = np.array([[-1, 1]]*x_dim)

        # coef in [-1,1]^n
        # weight:   (basis_num, x_dim)
        # bias:     (basis_num)
        self.weight_0 = None
        self.bias_0 = None

        # coef in problem domain
        self.weight = None
        self.bias = None

        # info container
        self.info = {}

    def __repr__(self):
        text = f'basis num={self.basis_num} \t nlin_type={self.nlin_type} \t evaluate range='
        for i in range(self.x_dim):
            text += f'{self.eval_range[i]}' if i == 0 else f'*{self.eval_range[i]}'
        return text

    def set_eval_range(self, eval_range):
        assert eval_range.shape == self.eval_range.shape, f'eval_range dose not match shape of current eval range={self.eval_range.shape}'
        weight_shifted, bias_shifted = self.shift_coef(weight=self.weight_0, bias=self.bias_0, eval_range=eval_range)
        self.eval_range = eval_range
        self.weight = weight_shifted
        self.bias = bias_shifted

    def print_eval_range(self):
        print(self.eval_range)

    def set_W0_b0(self, W0, b0):
        # set W0,b0 and shift them to eval_range
        self.weight_0 = W0
        self.bias_0 = b0
        self.set_eval_range(self.eval_range)

    def init_pde_basis(self, shape, radius):
        """
        generate uniform random basis
        :param shape: the shape parameter in paper, which determine the bandwidth for each basis
        :param radius: the radius for uniform L2 ball with uniform cutting plane density
        :return: None
        """
        # initialize basis in [-1,1]^n
        x_dim = self.x_dim
        basis_num = self.basis_num

        # nd random unit vectors
        weight = np.random.randn(basis_num, x_dim)
        weight = weight/np.sqrt(np.sum(weight**2, axis=1, keepdims=True))

        # random loc in [-1,1]^n
        # b = np.linspace(0, 1, basis_num)*radius
        b = np.random.rand(basis_num)*radius
        self.set_W0_b0(W0=weight*shape, b0=b*shape)

    def init_gaussian(self, sd=1):
        # weight:   (basis_num, x_dim)
        # bias:     (basis_num)
        basis_num = self.basis_num
        x_dim = self.x_dim
        W0 = np.random.randn(basis_num, x_dim)*sd
        b0 = np.random.randn(basis_num)*sd
        self.set_W0_b0(W0=W0, b0=b0)

    def init_unif(self, a=1, b=1):
        # weight:   (basis_num, x_dim)
        # bias:     (basis_num)
        basis_num = self.basis_num
        x_dim = self.x_dim
        W0 = (np.random.rand(basis_num, x_dim)*2-1)*a
        b0 = (np.random.rand(basis_num)*2-1)*b
        self.set_W0_b0(W0=W0, b0=b0)

    def init_dnn(self, init_type='default'):
        if init_type == 'default':
            temp = nn.Linear(in_features=self.x_dim, out_features=self.basis_num)
            W0 = temp.weight.data.numpy().astype('float64')
            b0 = temp.bias.data.numpy().astype('float64')
            self.set_W0_b0(W0=W0, b0=b0)

    def eval_basis(self, x_in, eval_list=('u',)):
        """
        evaluate the basis and derivatives
        :param x_in: points of evaluation
        :param eval_list: a list of str indicating evaluation variables.
        e.g. 'u': just evaluate the basis; 'u0' evaluate d_basis/d_x0; 'u00' evaluate d^2_basis/d_x0^2
        :return: a dictionary of basis evaluation
        """
        if self.weight is None:
            raise NotImplementedError('Basis not initialized')
        # get max order and check
        max_order = 0
        for eval_item in eval_list:
            item_order = len(eval_item)
            max_order = np.maximum(max_order, item_order)
        max_order -= 1
        assert max_order <= 2, f'{max_order} not implemented.'

        # evaluate basis and derivatives
        if self.include_const:
            # weight:   (basis_num+1, x_dim)
            # bias:     (basis_num+1)
            weight = np.concatenate([self.weight, np.zeros((1, self.x_dim))], axis=0)
            bias = np.concatenate([self.bias, np.ones(1)], axis=0)
        else:
            # weight:   (basis_num, x_dim)
            # bias:     (basis_num)
            weight = self.weight
            bias = self.bias
        z_pre = np.matmul(x_in, weight.T) + bias
        z_eval = self.nonlinear(z_pre, max_order=max_order)
        # evaluate all basis and derivatives
        eval_all = {}
        for eval_item in eval_list:
            item_order = len(eval_item)
            if item_order == 1:
                eval_all[eval_item] = z_eval[item_order-1]
            elif item_order == 2:
                diff_1 = int(eval_item[1])
                eval_all[eval_item] = z_eval[item_order-1]*weight[:, diff_1]
            elif item_order == 3:
                diff_1 = int(eval_item[1])
                diff_2 = int(eval_item[2])
                # eval_all[eval_item] = z_eval[item_order-1]*weight[:, diff_1]*weight[:, diff_2]
                eval_all[eval_item] = z_eval[item_order-1]*(weight[:, diff_1]*weight[:, diff_2])
        return eval_all

    def nonlinear(self, x_in, max_order=0):
        if self.nlin_type == 'tanh':
            return self.nonlinear_tanh(x_in=x_in, order=max_order)
        elif self.nlin_type == 'sin':
            return self.nonlinear_sin(x_in=x_in, order=max_order)
        else:
            raise ValueError(f'Invalid nlin_type.')


    @staticmethod
    def shift_coef(weight, bias, eval_range):
        # shift coef defined in [-1,1] in a new range
        lower = eval_range[:,0]
        upper = eval_range[:,1]
        scale_w = (upper - lower)/2
        scale_b = (upper + lower)/2

        weight_shifted = weight/scale_w[None, :]
        bias_shifted = bias - np.matmul(weight, scale_b[:, None]/ scale_w[:, None])[:, 0]

        # weight_shifted = weight*scale_w[None, :]
        # bias_shifted = bias + np.matmul(weight, scale_b[:, None])[:,0]
        return weight_shifted, bias_shifted

    @staticmethod
    def nonlinear_tanh(x_in, order=0):
        if order == 0:
            z_0 = np.tanh(x_in)
            return [z_0]
        elif order == 1:
            z_0 = np.tanh(x_in)
            z_1 = 1 - z_0**2
            return [z_0, z_1]
        elif order == 2:
            z_0 = np.tanh(x_in)
            z_1 = 1 - z_0**2
            z_2 = -2*z_0*z_1
            return [z_0, z_1, z_2]
        else:
            raise NotImplementedError(f'order {order} not implemented.')


    @staticmethod
    def nonlinear_sin(x_in, order=0):
        if order == 0:
            z_0 = np.sin(x_in)
            return [z_0]
        elif order == 1:
            z_0 = np.sin(x_in)
            z_1 = np.cos(x_in)
            return [z_0, z_1]
        elif order == 2:
            z_0 = np.sin(x_in)
            z_1 = np.cos(x_in)
            z_2 = -np.sin(x_in)
            return [z_0, z_1, z_2]
        else:
            raise NotImplementedError(f'order {order} not implemented.')


def bessel_j0_second_derivative(x):
    """
    Compute the second derivative of J0(x) using the relation:
    J0''(x) = -J0(x) + (1/x)*J1(x)
    Derivation: J0'(x) = -J1(x), and J1'(x) = J0(x) - J1(x)/x
    Therefore: J0''(x) = -J1'(x) = -J0(x) + J1(x)/x
    """
    # For x close to 0, use series expansion to avoid division by zero
    x_flat = x.flatten()
    result = np.zeros_like(x_flat)
    
    # For points away from zero
    mask = np.abs(x_flat) > 1e-10
    x_nonzero = x_flat[mask]
    j0_val = j0(x_nonzero)
    j1_val = j1(x_nonzero)  # J1(x) is the first-order Bessel function
    result[mask] = -j0_val + j1_val / x_nonzero  # Corrected sign!
    
    # For points near zero, J0''(0) = -1/2
    result[~mask] = -0.5
    
    return result.reshape(x.shape)


def rhs(x_in, lam, mu):
    # Helmholtz equation: u'' + lambda^2 * u = f(x)
    # f(x) = mu^2 * J0''(mu*x) + lambda^2 * J0(mu*x)
    x = x_in[:, [0]]
    mu_x = mu * x
    j0_val = j0(mu_x)
    j0_second_deriv = bessel_j0_second_derivative(mu_x)
    return mu**2 * j0_second_deriv + lam**2 * j0_val


def u_true(x_in, lam, mu):
    # True solution: u(x) = J0(mu*x) + 0.2*cos(lambda*x)
    x = x_in[:, [0]]
    return j0(mu * x) + 0.2 * np.cos(lam * x)



def sample_1d_mesh(x_mesh, x_min=-1, x_max=1):
    # sample 1D points
    x_1d = np.linspace(x_min, x_max, x_mesh)
    x_sample = x_1d[:, np.newaxis]  # shape: (x_mesh, 1)
    return x_sample


def check_sol(coef, x_test, target_test, basis):
    basis_test = basis.eval_basis(x_in=x_test, eval_list=['u'])['u']
    y_hat = np.matmul(basis_test, coef)
    mse = np.mean((y_hat - target_test) ** 2)

    info={}
    info['fitted'] = y_hat
    return mse, info

if __name__ == "__main__":
    x_min, x_max = -1, 1

    N_train = 2001
    N_test = 8000

    basis_num = 100000
    shape_range = np.arange(2, 351, 2)
    radius = 1.5

    # Helmholtz equation parameters - 单组参数
    lambda_val = 500  # lambda参数
    mu_val = 200      # mu参数

    # 存储所有 shape 的结果
    all_results = []
    
    # 存储最优结果（用于后续绘图）
    best_rel_l2 = float('inf')
    best_test_mse = None
    best_shape = None
    best_solve_time = None
    best_coef = None
    best_fitted_test = None
    best_target_test = None
    best_x_test = None
    best_basis_weight = None
    best_basis_bias = None

    # 训练样本
    print('Sampling:')
    x_pde = sample_1d_mesh(N_train, x_min=x_min, x_max=x_max)
    # Boundary points: x = -1 and x = 1
    x_bd = np.array([[-1.0], [1.0]])
    
    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points: x_bd', x_bd.shape)
    
    print('=' * 60)
    print(f'Helmholtz方程参数: λ = {lambda_val}, μ = {mu_val}')
    print('=' * 60)
    print(f'将遍历shape值: {shape_range.tolist()}\n')

    x_test = sample_1d_mesh(x_mesh=N_test, x_min=x_min, x_max=x_max)
    target_test = u_true(x_test, lam=lambda_val, mu=mu_val)

    print(f'Using TransNet: basis_num={basis_num}\n')

    # 记录遍历所有shape的开始时间
    time_start_all_shapes = time.time()

    # 遍历shape值
    for shape in shape_range:
        # construct features
        my_basis = TransNet(x_dim=1, basis_num=basis_num)
        my_basis.init_pde_basis(shape=shape, radius=radius)

        # get LS features:
        col_num = (basis_num + 1) * 1
        row_bd = x_bd.shape[0]
        row_pde = x_pde.shape[0]
        row_num = row_bd + row_pde

        # get all feature indices
        ind_bd = np.ones(row_bd, dtype=np.int32) * 1
        ind_pde = np.ones(row_pde, dtype=np.int32) * 2
        ind_all = np.concatenate([ind_bd, ind_pde], axis=0)
        ind_bd = ind_all == 1
        ind_pde = ind_all == 2

        # initialize LS matrix
        feature_all = np.zeros((row_num, col_num))
        target_all = np.zeros((row_num, 1))

        # bd feature and target
        # For Helmholtz with Dirichlet BC: u(-1) = a, u(1) = b
        # Calculate boundary values from the analytical solution
        feature_bd = my_basis.eval_basis(x_bd, eval_list=['u'])['u']
        # u(-1) = J0(mu*(-1)) + 0.2*cos(lambda*(-1))
        a = j0(mu_val * (-1)) + 0.2 * np.cos(lambda_val * (-1))
        # u(1) = J0(mu*1) + 0.2*cos(lambda*1)
        b = j0(mu_val * 1) + 0.2 * np.cos(lambda_val * 1)
        target_bd = np.array([[a], [b]])  # Boundary conditions
        feature_all[ind_bd, :] = feature_bd
        target_all[ind_bd, :] = target_bd

        del feature_bd, target_bd
        gc.collect()

        # pde features
        # For Helmholtz: u'' + lambda^2 * u = f(x)
        basis_eval = my_basis.eval_basis(x_in=x_pde, eval_list=['u', 'u00'])
        feature_pde = basis_eval['u00'] + (lambda_val**2) * basis_eval['u']  # u'' + lambda^2 * u
        target_pde = rhs(x_pde, lam=lambda_val, mu=mu_val)
        feature_all[ind_pde, :] = feature_pde
        target_all[ind_pde, :] = target_pde

        del basis_eval, feature_pde, target_pde
        gc.collect()

        ################################################
        # Solving LS
        t1 = time.time()
        coef, _, r, _ = np.linalg.lstsq(feature_all, target_all, rcond=None)
        t2 = time.time()
        solve_time = t2 - t1
        ################################################

        ################################################
        # check solution
        mse_test, info = check_sol(coef=coef, x_test=x_test, target_test=target_test, basis=my_basis)
        fitted_test = info['fitted']
        rel_l2 = np.linalg.norm(fitted_test - target_test) / np.linalg.norm(target_test)
        ################################################
        
        # 输出：只显示shape、时间和test_mse
        print(f'shape={shape:2d}, time={solve_time:.4f}s, test_mse={mse_test:.6e}, rel_l2={rel_l2:.6e}')
        
        # 保存当前 shape 的结果到总列表
        all_results.append({
            'shape': shape,
            'test_mse': mse_test,
            'rel_l2': rel_l2,
            'solve_time': solve_time
        })
        
        # 如果当前结果更优（按相对误差rel_l2衡量），保存最优数据
        if rel_l2 < best_rel_l2:
            best_rel_l2 = rel_l2
            best_test_mse = mse_test
            best_shape = shape
            best_solve_time = solve_time
            # 保存系数和预测值（深拷贝）
            best_coef = coef.copy()
            best_fitted_test = fitted_test.copy()
            best_target_test = target_test.copy()
            best_x_test = x_test.copy()
            # 保存basis的关键参数（用于重建basis）
            best_basis_weight = my_basis.weight.copy() if my_basis.weight is not None else None
            best_basis_bias = my_basis.bias.copy() if my_basis.bias is not None else None
        
        # 清理内存
        del my_basis, feature_all, target_all, coef
        gc.collect()

    # 计算遍历所有shape的总时间
    time_end_all_shapes = time.time()
    total_time_all_shapes = time_end_all_shapes - time_start_all_shapes

    # 输出最优结果摘要
    print('\n' + '=' * 60)
    print('最佳结果 (最小rel_l2相对误差):')
    print('=' * 60)
    print(f"  Shape: {best_shape}")
    print(f"  Test MSE: {best_test_mse:.6e}")
    print(f"  Rel L2: {best_rel_l2:.6e}")
    print(f"  该shape的时间: {best_solve_time:.4f}s")
    print(f"  所有shape总时间: {total_time_all_shapes:.4f}s")

    # 将所有结果写入CSV文件
    csv_filename = f'results_transnet_helmholtz_lambda{lambda_val}_mu{mu_val}.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['shape', 'test_mse', 'rel_l2', 'time_s']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                'shape': r['shape'],
                'test_mse': r['test_mse'],
                'rel_l2': r['rel_l2'],
                'time_s': r['solve_time']
            })
    
    print(f'\n所有结果已保存到: {csv_filename}')
    
    # 将最优结果的详细信息写入单独的CSV文件
    best_csv_filename = f'best_result_transnet_helmholtz_lambda{lambda_val}_mu{mu_val}.csv'
    with open(best_csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['parameter', 'value']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        writer.writerow({'parameter': 'lambda', 'value': lambda_val})
        writer.writerow({'parameter': 'mu', 'value': mu_val})
        writer.writerow({'parameter': 'best_shape', 'value': best_shape})
        writer.writerow({'parameter': 'rel_l2_error', 'value': f'{best_rel_l2:.6e}'})
        writer.writerow({'parameter': 'basis_num', 'value': basis_num})
        writer.writerow({'parameter': 'radius', 'value': radius})
        writer.writerow({'parameter': 'N_train', 'value': N_train})
        writer.writerow({'parameter': 'N_test', 'value': N_test})
        writer.writerow({'parameter': 'solve_time_s', 'value': f'{best_solve_time:.6f}'})
        writer.writerow({'parameter': 'total_time_s', 'value': f'{total_time_all_shapes:.6f}'})
        writer.writerow({'parameter': 'x_min', 'value': x_min})
        writer.writerow({'parameter': 'x_max', 'value': x_max})
    
    print(f'最优结果详细信息已保存到: {best_csv_filename}')
    
    # 保存最优结果数据（用于后续绘图）
    if best_coef is not None:
        npz_filename = f'best_result_transnet_helmholtz_lambda{lambda_val}_mu{mu_val}.npz'
        
        # 计算逐点误差
        pointwise_error = best_fitted_test - best_target_test
        abs_error = np.abs(pointwise_error)
        
        # 保存所有数据
        save_dict = {
            'coef': best_coef,  # 最优系数
            'fitted_test': best_fitted_test,  # 预测值
            'target_test': best_target_test,  # 真值
            'x_test': best_x_test,  # 测试点坐标
            'pointwise_error': pointwise_error,  # 逐点误差
            'abs_error': abs_error,  # 绝对误差
            'shape': best_shape,  # 最优shape参数
            'test_mse': best_test_mse,  # 测试MSE
            'rel_l2': best_rel_l2,  # 相对L2误差
            'solve_time': best_solve_time,  # 求解时间
            'total_time': total_time_all_shapes,  # 遍历所有shape的总时间
            'basis_num': basis_num,  # 基函数数
            'basis_weight': best_basis_weight,  # basis权重
            'basis_bias': best_basis_bias,  # basis偏置
            'lambda': lambda_val,  # Helmholtz参数lambda
            'mu': mu_val,  # Helmholtz参数mu
            'x_min': x_min,  # 域范围
            'x_max': x_max,
            'N_test': N_test,  # 测试点数
        }
        
        np.savez_compressed(npz_filename, **save_dict)
        print(f'\n最优结果数据已保存到: {npz_filename}')
        print(f'  最优参数: shape={best_shape}, rel_l2={best_rel_l2:.6e}, test_mse={best_test_mse:.6e}')
        print('  包含数据: coef, fitted_test, target_test, x_test, pointwise_error, abs_error')
        print('  以及参数: shape, test_mse, rel_l2, basis_weight, basis_bias, lambda, mu等')
    else:
        print('\n警告: 未找到最优结果数据')


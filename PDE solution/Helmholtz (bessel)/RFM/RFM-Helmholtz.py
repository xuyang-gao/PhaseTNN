# Xuyang Gao  2026.4.5
# RFM for 1D Helmholtz equation with Bessel function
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

    def set_eval_range(self, eval_range):
        assert eval_range.shape == self.eval_range.shape, f'eval_range dose not match shape of current eval range={self.eval_range.shape}'
        weight_shifted, bias_shifted = self.shift_coef(weight=self.weight_0, bias=self.bias_0, eval_range=eval_range)
        self.eval_range = eval_range
        self.weight = weight_shifted
        self.bias = bias_shifted

    def set_W0_b0(self, W0, b0):
        # set W0,b0 and shift them to eval_range
        self.weight_0 = W0
        self.bias_0 = b0
        self.set_eval_range(self.eval_range)

    def init_dnn(self, init_type='default'):
        if init_type == 'default':
            temp = nn.Linear(in_features=self.x_dim, out_features=self.basis_num)
            W0 = temp.weight.data.numpy().astype('float64')
            b0 = temp.bias.data.numpy().astype('float64')
            self.set_W0_b0(W0=W0, b0=b0)

    def init_unif(self, a=1, b=1):
        # weight:   (basis_num, x_dim)
        # bias:     (basis_num)
        basis_num = self.basis_num
        x_dim = self.x_dim
        W0 = (np.random.rand(basis_num, x_dim)*2-1)*a
        b0 = (np.random.rand(basis_num)*2-1)*b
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

    # Helmholtz equation parameters - 固定值
    lambda_val = 500  # lambda参数
    mu_val = 200      # mu参数

    # RFM: 固定基函数数量
    basis_num = 100000
    
    # 遍历均匀分布初始化参数 (a=b)
    ab_range = np.arange(1, 352, 10)   # 权重和偏置的均匀分布范围参数

    all_results = []  # 存储所有参数的结果摘要

    print('Sampling:')
    x_pde = sample_1d_mesh(N_train, x_min=x_min, x_max=x_max)
    # Boundary points: x = -1 and x = 1
    x_bd = np.array([[-1.0], [1.0]])
    
    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points: x_bd', x_bd.shape)
    
    print('=' * 60)
    print(f'Helmholtz方程参数: λ = {lambda_val}, μ = {mu_val}')
    print(f'固定 basis_num = {basis_num}')
    print('=' * 60)
    print(f'将遍历范围参数 a=b: {ab_range.tolist()}\n')

    x_test = sample_1d_mesh(x_mesh=N_test, x_min=x_min, x_max=x_max)
    target_test = u_true(x_test, lam=lambda_val, mu=mu_val)
    
    time_tuning_start = time.time()
    
    best_rel_l2 = float('inf')
    best_data = None
    
    # 遍历 a=b 参数
    for ab_val in ab_range:
        # construct features - 使用RFM方法（均匀分布初始化）
        my_basis = TransNet(x_dim=1, basis_num=basis_num, include_const=True, nlin_type='tanh')
        my_basis.init_unif(a=ab_val, b=ab_val)  # 使用均匀分布初始化，a=b
        my_basis.set_eval_range(np.array([[x_min, x_max]]))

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
        # For Helmholtz with Dirichlet BC: u(-1) = a_bd, u(1) = b_bd
        # Calculate boundary values from the analytical solution
        feature_bd = my_basis.eval_basis(x_bd, eval_list=['u'])['u']
        # u(-1) = J0(mu*(-1)) + 0.2*cos(lambda*(-1))
        a_bd = j0(mu_val * (-1)) + 0.2 * np.cos(lambda_val * (-1))
        # u(1) = J0(mu*1) + 0.2*cos(lambda*1)
        b_bd = j0(mu_val * 1) + 0.2 * np.cos(lambda_val * 1)
        target_bd = np.array([[a_bd], [b_bd]])  # Boundary conditions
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
        
        # 输出：显示 a=b, rel_l2 和时间
        print(f'a=b={ab_val:3d}, test_rel_l2={rel_l2:.6e}, time={solve_time:.4f}s')
        
        # 保存结果摘要
        all_results.append({
            'ab': ab_val,
            'test_mse': mse_test,
            'rel_l2': rel_l2,
            'solve_time': solve_time
        })
        
        # 如果是当前最优结果，保存详细数据
        if rel_l2 < best_rel_l2:
            best_rel_l2 = rel_l2
            pointwise_error = fitted_test - target_test
            abs_error = np.abs(pointwise_error)
            
            best_data = {
                'ab': ab_val,
                'basis_num': basis_num,
                'coef': coef.copy(),
                'fitted_test': fitted_test.copy(),
                'target_test': target_test.copy(),
                'x_test': x_test.copy(),
                'pointwise_error': pointwise_error.copy(),
                'abs_error': abs_error.copy(),
                'test_mse': mse_test,
                'rel_l2': rel_l2,
                'solve_time': solve_time,
                'basis_weight': my_basis.weight.copy() if my_basis.weight is not None else None,
                'basis_bias': my_basis.bias.copy() if my_basis.bias is not None else None,
            }
        
        # 清理内存
        del my_basis, feature_all, target_all, coef
        gc.collect()

    time_tuning_end = time.time()
    time_tuning_total = time_tuning_end - time_tuning_start
    
    # 找到最优结果
    best_result = min(all_results, key=lambda x: x['rel_l2'])
    
    # 输出结果摘要
    print('\n' + '=' * 80)
    print('最优结果（最小test_rel_l2）:')
    print('=' * 80)
    print(f"最优a=b值: {best_result['ab']}")
    print(f"MSE_test: {best_result['test_mse']:.6e}")
    print(f"L2_rel_error_test: {best_result['rel_l2']:.6e}")
    print(f"单次时间: {best_result['solve_time']:.4f}s")
    print(f"调参总时间: {time_tuning_total:.2f}s")

    # 将结果写入CSV文件
    csv_filename = f'results_rfm_helmholtz_lambda{lambda_val}_mu{mu_val}.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['basis_num', 'ab', 'test_mse', 'rel_l2', 'solve_time', 'tuning_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for r in all_results:
            writer.writerow({
                'basis_num': basis_num,
                'ab': r['ab'],
                'test_mse': r['test_mse'],
                'rel_l2': r['rel_l2'],
                'solve_time': r['solve_time'],
                'tuning_time': time_tuning_total
            })

    print(f'\n所有结果已保存到: {csv_filename}')
    
    # 保存最优结果的详细数据（用于后续绘图）
    if best_data is not None:
        npz_filename = f'rfm_helmholtz_lambda{lambda_val}_mu{mu_val}_best_ab{best_data["ab"]}.npz'
        
        save_dict = {
            'coef': best_data['coef'],
            'fitted_test': best_data['fitted_test'],
            'target_test': best_data['target_test'],
            'x_test': best_data['x_test'],
            'pointwise_error': best_data['pointwise_error'],
            'abs_error': best_data['abs_error'],
            'ab': best_data['ab'],
            'test_mse': best_data['test_mse'],
            'rel_l2': best_data['rel_l2'],
            'solve_time': best_data['solve_time'],
            'basis_weight': best_data['basis_weight'],
            'basis_bias': best_data['basis_bias'],
            'lambda': lambda_val,
            'mu': mu_val,
            'basis_num': basis_num,
            'domain_range': np.array([[x_min, x_max]]),
            'N_test': N_test,
            'tuning_time': time_tuning_total,
        }
        
        np.savez_compressed(npz_filename, **save_dict)
        print(f'最优结果的详细数据已保存到: {npz_filename}')
    
    print('=' * 80)
    


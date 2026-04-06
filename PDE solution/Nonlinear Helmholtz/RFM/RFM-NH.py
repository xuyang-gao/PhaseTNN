# Xuyang Gao  2026.4.5
# RFM for Nonlinear Helmholtz
# 求解 1D 非线性方程: d²u/dx² - λu + β sin(u) = f(x)
# 其中 λ = 50, β = 10
# 真解: u(x) = sin(3πax + 3π/20) cos(4πax - 2π/5) + 3/2 + x/10
# 边界条件: u(-1) = a, u(1) = b
# f(x) = u''(x) - 50u(x) + 10 sin(u(x))

import numpy as np
import gc
import time
import csv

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
        text = f'basis_num={self.basis_num} \t nlin_type={self.nlin_type} \t evaluate range='
        for i in range(self.x_dim):
            text += f'{self.eval_range[i]}' if i == 0 else f'*{self.eval_range[i]}'
        return text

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

    def init_unif(self, a=1, b=1):
        # 均匀分布初始化权重和偏置
        # weight:   (basis_num, x_dim) ~ Uniform(-a, a)
        # bias:     (basis_num)        ~ Uniform(-b, b)
        basis_num = self.basis_num
        x_dim = self.x_dim
        W0 = (np.random.rand(basis_num, x_dim) * 2 - 1) * a
        b0 = (np.random.rand(basis_num) * 2 - 1) * b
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
            weight = self.weight
            bias = self.bias

        # 计算基函数值 σ(w_i x + b_i) 及其导数
        z_pre = np.matmul(x_in, weight.T) + bias
        z_eval = self.nonlinear(z_pre, max_order=max_order)

        # 构建返回字典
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
                eval_all[eval_item] = z_eval[item_order-1]*weight[:, diff_1]*weight[:, diff_2]
        return eval_all

    def nonlinear(self, x_in, max_order=0):
        if self.nlin_type == 'tanh':
            return self.nonlinear_tanh(x_in=x_in, order=max_order)
        else:
            raise ValueError(f'Invalid nlin_type: {self.nlin_type}')

    @staticmethod
    def shift_coef(weight, bias, eval_range):
        # shift coef defined in [-1,1] in a new range
        lower = eval_range[:,0]
        upper = eval_range[:,1]
        scale_w = (upper - lower)/2
        scale_b = (upper + lower)/2

        weight_shifted = weight/scale_w[None, :]
        bias_shifted = bias - np.matmul(weight, scale_b[:, None]/ scale_w[:, None])[:, 0]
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

def u_true(x_in, a_param):
    # True solution: u(x) = sin(3πax + 3π/20) cos(4πax - 2π/5) + 3/2 + x/10
    x = x_in[:, [0]]
    a = a_param
    term1 = np.sin(3 * np.pi * a * x + 3 * np.pi / 20)
    term2 = np.cos(4 * np.pi * a * x - 2 * np.pi / 5)
    return term1 * term2 + 3.0 / 2.0 + x / 10.0

def rhs(x_in, a_param, lambda_val=50.0, beta_val=10.0):
    # 非线性方程: d²u/dx² - λu + β sin(u) = f(x)
    # 真解: u(x) = sin(3πax + 3π/20) cos(4πax - 2π/5) + 3/2 + x/10
    # f(x) = u''(x) - λu(x) + β sin(u(x))
    x = x_in[:, [0]]
    a = a_param
    
    # 计算真解 u(x)
    u_val = u_true(x_in, a_param)
    
    # 计算 u'(x) 和 u''(x)
    # u(x) = sin(A) cos(B) + 3/2 + x/10, 其中 A = 3πax + 3π/20, B = 4πax - 2π/5
    A = 3 * np.pi * a * x + 3 * np.pi / 20
    B = 4 * np.pi * a * x - 2 * np.pi / 5
    
    sin_A = np.sin(A)
    cos_A = np.cos(A)
    sin_B = np.sin(B)
    cos_B = np.cos(B)
    
    # u'(x) = 3πa cos(A) cos(B) - 4πa sin(A) sin(B) + 1/10
    # u''(x) = -25π²a² sin(A) cos(B) - 24π²a² cos(A) sin(B)
    u_double_prime = -25 * (np.pi * a) ** 2 * sin_A * cos_B - 24 * (np.pi * a) ** 2 * cos_A * sin_B
    
    # f(x) = u''(x) - λu(x) + β sin(u(x))
    f_val = u_double_prime - lambda_val * u_val + beta_val * np.sin(u_val)
    
    return f_val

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

    # 问题参数
    lambda_val = 50.0              # 方程参数 λ
    beta_val = 10.0                # 方程参数 β
    
    # 求解区域
    x_min, x_max = -1, 1

    # 采样点数
    N_train = 2001
    N_test = 8000

    # RFM: 固定基函数数量
    basis_num = 100000

    # Picard迭代参数
    iter_picard = 10               # Picard迭代次数

    # 遍历 a 值（方程参数）
    a_range = np.arange(50, 51, 2)

    # 遍历均匀分布初始化参数 (a_unif=b_unif)
    ab_range = np.arange(1, 102, 10)  # 权重和偏置的均匀分布范围参数

    # ============================================================================
    
    # 存储结果
    all_results = []       # 存储所有 (a, ab) 的结果摘要
    tuning_time_dict = {}  # 记录每个 a 对应的调参总时间

    # 训练样本
    print('Sampling:')
    x_pde = sample_1d_mesh(N_train, x_min=x_min, x_max=x_max)
    # Boundary points: x = -1 and x = 1
    x_bd = np.array([[-1.0], [1.0]])
    
    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points: x_bd', x_bd.shape)
    print(f'\n使用RFM（均匀分布初始化）求解非线性Helmholtz方程')
    print(f'遍历a值: {a_range.tolist()}')
    print(f'固定 basis_num = {basis_num}')
    print(f'遍历均匀分布范围参数 a_unif=b_unif: {ab_range.tolist()}\n')

    for a_param in a_range:
        print('=' * 60)
        print(f'处理 a = {a_param}')
        print('=' * 60)
        
        # 测试样本（每个a值都需要重新生成）
        x_test = sample_1d_mesh(x_mesh=N_test, x_min=x_min, x_max=x_max)
        target_test = u_true(x_test, a_param)
        
        # 计算并显示边界条件值
        u_at_minus1 = u_true(np.array([[-1.0]]), a_param)[0, 0]
        u_at_plus1 = u_true(np.array([[1.0]]), a_param)[0, 0]
        print(f'\tBoundary condition: u(-1) = {u_at_minus1:.10f}, u(1) = {u_at_plus1:.10f}')

        time_tuning_start = time.time()

        best_rel_l2 = float('inf')
        best_data = None

        # 内层循环：遍历均匀分布采样范围参数
        for ab_val in ab_range:
            # 构建RFM basis - 使用均匀分布初始化
            my_basis = TransNet(x_dim=1, basis_num=basis_num, include_const=True, nlin_type='tanh')
            my_basis.init_unif(a=ab_val, b=ab_val)  # 均匀分布初始化，a=b
            my_basis.set_eval_range(np.array([[x_min, x_max]]))

            # get LS features:
            col_num = basis_num + (1 if my_basis.include_const else 0)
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
            # Dirichlet BC: u(-1) = a, u(1) = b
            # 其中 a 和 b 是真解在边界点的值
            feature_bd = my_basis.eval_basis(x_bd, eval_list=['u'])['u']
            target_bd = u_true(x_bd, a_param)  # Boundary condition: u(-1) = a, u(1) = b
            feature_all[ind_bd, :] = feature_bd
            target_all[ind_bd, :] = target_bd

            del feature_bd, target_bd
            gc.collect()

            # pde features
            # For nonlinear equation: d²u/dx² - λu + β sin(u) = f(x)
            # Rearranged: u'' - λu = f - β sin(u)
            # This is nonlinear, so we use Picard iteration
            
            # Get basis evaluations: u00 (second derivative) and u (function value)
            # These are computed once and reused in iterations
            basis_eval = my_basis.eval_basis(x_in=x_pde, eval_list=['u00', 'u'])
            basis_u00 = basis_eval['u00']  # u''
            basis_u = basis_eval['u']  # u
            
            # Build feature matrix (remains constant during iteration)
            feature_pde = basis_u00 - lambda_val * basis_u  # u'' - λu
            feature_all[ind_pde, :] = feature_pde
            
            # Initial solution: solve u'' - λu = f(x) (ignore sin(u) term as initial guess)
            # Note: rhs(x_pde) returns f(x) = u''_true - λu_true + β sin(u_true)
            # For initial guess, we use f(x) directly (treating sin(u) as 0)
            target_pde = rhs(x_pde, a_param, lambda_val, beta_val)  # f(x)
            target_all[ind_pde, :] = target_pde
            
            ################################################
            # Solving LS (initial solution)
            t1 = time.time()
            coef, _, r, _ = np.linalg.lstsq(feature_all, target_all, rcond=None)
            t2 = time.time()
            solve_time = t2 - t1
            
            # Evaluate initial solution at PDE points
            u_eval = np.matmul(basis_u, coef)
            
            ################################################
            # Picard iteration
            # Equation: u'' - λu + β sin(u) = f(x)
            # Rearranged: u'' - λu = f(x) - β sin(u)
            # In iteration: u'' - λu = f(x) - β sin(u_eval)
            # where u_eval is the solution from previous iteration
            for iter_num in range(iter_picard):
                # Update target vector using current solution
                # rhs(x_pde) = f(x) = u''_true - λu_true + β sin(u_true)
                # We need: f(x) - β sin(u_eval) for the linearized equation
                sin_u_eval = np.sin(u_eval)
                target_pde = rhs(x_pde, a_param, lambda_val, beta_val) - beta_val * sin_u_eval  # f(x) - β sin(u_eval)
                target_all[ind_pde, :] = target_pde
                
                # Solve linear system
                t1 = time.time()
                coef, _, r, _ = np.linalg.lstsq(feature_all, target_all, rcond=None)
                t2 = time.time()
                solve_time += (t2 - t1)
                
                # Update solution evaluation
                u_eval_new = np.matmul(basis_u, coef)
                
                # Check convergence
                u_diff = np.linalg.norm(u_eval_new - u_eval) / (np.linalg.norm(u_eval) + 1e-10)

                # Calculate relative error with true solution
                u_true_pde = u_true(x_pde, a_param)
                rel_error_true = np.linalg.norm(u_eval_new - u_true_pde) / (np.linalg.norm(u_true_pde) + 1e-10)

                u_eval = u_eval_new
            
            del basis_eval, basis_u00, basis_u, feature_pde, target_pde
            gc.collect()

            ################################################
            # check solution
            mse_test, info = check_sol(coef=coef, x_test=x_test, target_test=target_test, basis=my_basis)
            fitted_test = info['fitted']
            rel_l2 = np.linalg.norm(fitted_test - target_test) / np.linalg.norm(target_test)
            ################################################

            # 输出：显示 a_unif=b_unif, rel_l2 和时间
            print(f'    a_unif=b_unif={ab_val:3d}, test_rel_l2={rel_l2:.6e}, solve_time={solve_time:.4f}s')

            # 保存结果摘要
            all_results.append({
                'a': a_param,
                'basis_num': basis_num,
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
                    'a': a_param,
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
        tuning_time_dict[a_param] = time_tuning_total

        # 找到当前 a 值的最优结果
        a_results = [r for r in all_results if r['a'] == a_param]
        best_result = min(a_results, key=lambda x: x['rel_l2'])

        print(f'\n  [a={a_param}] 最优 a_unif=b_unif={best_result["ab"]}, rel_l2={best_result["rel_l2"]:.6e}, 调参总时间={time_tuning_total:.2f}s')

        # 保存当前 a 值最优结果的详细数据
        if best_data is not None:
            npz_filename = f'rfm_nh_a{a_param}_basis{basis_num}_best_ab{best_data["ab"]}.npz'
            save_dict = {
                'coef': best_data['coef'],
                'fitted_test': best_data['fitted_test'],
                'target_test': best_data['target_test'],
                'x_test': best_data['x_test'],
                'pointwise_error': best_data['pointwise_error'],
                'abs_error': best_data['abs_error'],
                'a': best_data['a'],
                'ab': best_data['ab'],
                'basis_num': best_data['basis_num'],
                'test_mse': best_data['test_mse'],
                'rel_l2': best_data['rel_l2'],
                'solve_time': best_data['solve_time'],
                'basis_weight': best_data['basis_weight'],
                'basis_bias': best_data['basis_bias'],
                'domain_range': np.array([[x_min, x_max]]),
                'lambda_val': lambda_val,
                'beta_val': beta_val,
                'N_test': N_test,
                'iter_picard': iter_picard,
                'tuning_time': time_tuning_total,
            }
            np.savez_compressed(npz_filename, **save_dict)
            print(f'  最优结果数据已保存到: {npz_filename}')

        # 清理测试数据
        del x_test, target_test
        gc.collect()

    # 输出结果摘要
    print('\n' + '=' * 80)
    print('结果摘要:')
    print('=' * 80)
    print(f"{' a':<6} {'basis_num':<12} {'a_unif=b_unif':<16} {'Test MSE':<20} {'Rel L2':<20} {'solve_time':<12} {'tuning_time':<12}")
    print('-' * 80)
    for r in all_results:
        print(f"{r['a']:<6} {r['basis_num']:<12} {r['ab']:<16} {r['test_mse']:<20.6e} {r['rel_l2']:<20.6e} {r['solve_time']:<12.4f} {tuning_time_dict.get(r['a'], float('nan')):<12.4f}")

    # 将结果写入CSV文件
    csv_filename = 'results_rfm_nonlinear_helmholtz.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['a', 'basis_num', 'ab', 'test_mse', 'rel_l2', 'solve_time', 'tuning_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for r in all_results:
            writer.writerow({
                'a': r['a'],
                'basis_num': r['basis_num'],
                'ab': r['ab'],
                'test_mse': r['test_mse'],
                'rel_l2': r['rel_l2'],
                'solve_time': r['solve_time'],
                'tuning_time': tuning_time_dict.get(r['a'], '')
            })

    print(f'\n结果已保存到: {csv_filename}')
    print('=' * 80)

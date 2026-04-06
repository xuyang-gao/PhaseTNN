# Xuyang Gao  2026.4.5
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


def rhs(x_in, a=1):
    # 1D variable-coefficient Poisson:
    # -((1+x^2)u'(x))' = f(x)
    # New true solution: u(x) = sin(2*pi*x) + 0.1*sin(50*pi*a*x^2)
    x = x_in[:, [0]]
    c = 1 + x**2
    ux = 2 * np.pi * np.cos(2*np.pi*x) + 10 * np.pi * a * x * np.cos(50 * np.pi * a * x**2)
    uxx = -(2 * np.pi)**2 * np.sin(2*np.pi*x) + 10 * np.pi * a * np.cos(50 * np.pi * a * x**2) - 1000 * np.pi**2 * a**2 * x**2 * np.sin(50 * np.pi * a * x**2)
    return -(2 * x * ux + c * uxx)


def u_true(x_in, a=1):
    # True solution: u(x) = sin(2*pi*x) + 0.1*sin(50*pi*a*x^2)
    x = x_in[:, [0]]
    return np.sin(2*np.pi*x) + 0.1 * np.sin(50 * np.pi * a * x**2)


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

    # RFM: 固定基函数数量
    basis_num = 100000

    # 遍历 a 值（方程参数）
    a_range = np.arange(5, 11, 200)  # a从10到10

    # 遍历均匀分布初始化参数 (a_unif=b_unif)
    ab_range = np.arange(211, 302, 10)  # 权重和偏置的均匀分布范围参数

    all_results = []  # 存储所有 (a, ab) 的结果摘要
    tuning_time_dict = {}  # 记录每个 a 对应的调参总时间

    print('Sampling:')
    x_pde = sample_1d_mesh(N_train, x_min=x_min, x_max=x_max)
    # Boundary points: x = -1 and x = 1
    x_bd = np.array([[-1.0], [1.0]])

    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points: x_bd', x_bd.shape)
    print(f'\n开始遍历a值: {a_range.tolist()}\n')
    print(f'对于每个a值，将遍历均匀分布范围参数 a_unif=b_unif: {ab_range.tolist()}\n')
    print(f'固定 basis_num = {basis_num}\n')

    # 外层循环：遍历方程参数 a
    for a in a_range:
        print('=' * 60)
        print(f'处理 a = {a}')
        print('=' * 60)

        x_test = sample_1d_mesh(x_mesh=N_test, x_min=x_min, x_max=x_max)
        target_test = u_true(x_test, a=a)

        time_tuning_start = time.time()

        best_rel_l2 = float('inf')
        best_data = None

        # 内层循环：遍历均匀分布采样范围参数
        for ab_val in ab_range:
            # construct features - 使用均匀分布初始化
            my_basis = TransNet(x_dim=1, basis_num=basis_num, include_const=True, nlin_type='tanh')
            my_basis.init_unif(a=ab_val, b=ab_val)  # 均匀分布初始化，a=b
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
            # For 1D Poisson with Dirichlet BC: u(-1) = 0, u(1) = 0
            feature_bd = my_basis.eval_basis(x_bd, eval_list=['u'])['u']
            target_bd = np.zeros((x_bd.shape[0], 1))  # Boundary condition: u = 0
            feature_all[ind_bd, :] = feature_bd
            target_all[ind_bd, :] = target_bd

            del feature_bd, target_bd
            gc.collect()

            # pde features
            # For 1D variable-coefficient Poisson:
            # -((1+x^2)u'(x))' = f(x)
            # => feature = -( (1+x^2)*u00 + 2*x*u0 )
            basis_eval = my_basis.eval_basis(x_in=x_pde, eval_list=['u0', 'u00'])
            x_col = x_pde[:, [0]]
            coeff = 1 + x_col**2
            feature_pde = -(coeff * basis_eval['u00'] + 2 * x_col * basis_eval['u0'])
            target_pde = rhs(x_pde, a=a)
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

            # 输出：显示 a_unif=b_unif, rel_l2 和时间
            print(f'    a_unif=b_unif={ab_val:3d}, test_rel_l2={rel_l2:.6e}, solve_time={solve_time:.4f}s')

            # 保存结果摘要
            all_results.append({
                'a': a,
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
                    'a': a,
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
        tuning_time_dict[a] = time_tuning_total

        # 找到当前 a 值的最优结果
        a_results = [r for r in all_results if r['a'] == a]
        best_result = min(a_results, key=lambda x: x['rel_l2'])

        print(f'\n  [a={a}] 最优 a_unif=b_unif={best_result["ab"]}, rel_l2={best_result["rel_l2"]:.6e}, 调参总时间={time_tuning_total:.2f}s')

        # 保存当前 a 值最优结果的详细数据
        if best_data is not None:
            npz_filename = f'rfm_variable_coefficient_a{a}_basis{basis_num}_best_ab{best_data["ab"]}.npz'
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
                'N_test': N_test,
                'tuning_time': time_tuning_total,
            }
            np.savez_compressed(npz_filename, **save_dict)
            print(f'  最优结果数据已保存到: {npz_filename}')

        # 清理测试数据
        del x_test, target_test
        gc.collect()

    # 输出全局结果摘要
    print('\n' + '=' * 80)
    print('结果摘要:')
    print('=' * 80)
    print(f"{' a':<6} {'basis_num':<12} {'a_unif=b_unif':<16} {'Test MSE':<20} {'Rel L2':<20} {'solve_time':<12} {'tuning_time':<12}")
    print('-' * 80)
    for r in all_results:
        print(f"{r['a']:<6} {r['basis_num']:<12} {r['ab']:<16} {r['test_mse']:<20.6e} {r['rel_l2']:<20.6e} {r['solve_time']:<12.4f} {tuning_time_dict.get(r['a'], float('nan')):<12.4f}")

    # 将结果写入CSV文件
    csv_filename = 'results_rfm_variable_coefficient.csv'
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
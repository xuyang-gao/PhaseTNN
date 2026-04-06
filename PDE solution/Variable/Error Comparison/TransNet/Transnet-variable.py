# Xuyang Gao  2026.4.5
# Transnet 求解 1D Variable coefficient equation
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

    basis_num = 100000

    shape_range = np.arange(2, 351, 2)
    radius = 1.5

    # a_range = np.arange(1, 11, 20)  # a从1到10
    a_range = [5]

    final_results = []

    print('Sampling:')
    x_pde = sample_1d_mesh(N_train, x_min=x_min, x_max=x_max)
    # Boundary points: x = -1 and x = 1
    x_bd = np.array([[-1.0], [1.0]])

    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points: x_bd', x_bd.shape)
    # print(f'\n开始遍历a值: {a_range.tolist()}\n')
    print(f'对于每个a值，将遍历shape值: {shape_range.tolist()}\n')

    # 外层循环：遍历a值
    for a in a_range:
        print('=' * 60)
        print(f'处理 a = {a}')
        print('=' * 60)

        # 记录当前a值遍历所有shape的开始时间
        time_start_all_shapes = time.time()

        x_test = sample_1d_mesh(x_mesh=N_test, x_min=x_min, x_max=x_max)
        target_test = u_true(x_test, a=a)

        # 存储当前a值下所有shape的结果
        results = []

        # 内层循环：遍历shape值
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

            # 输出：只显示shape、时间和rel_l2
            print(f'  shape={shape:2d}, time={solve_time:.4f}s, rel_l2={rel_l2:.6e}')

            # 保存结果
            results.append({
                'shape': shape,
                'rel_l2': rel_l2,
                'time': solve_time
            })

            # 清理内存
            del my_basis, feature_all, target_all, coef
            gc.collect()

        # 计算当前a值遍历所有shape的总时间
        time_end_all_shapes = time.time()
        total_time = time_end_all_shapes - time_start_all_shapes

        # 找到当前a值下的最佳结果（最小rel_l2）
        best_result = min(results, key=lambda x: x['rel_l2'])
        print(f'\n  a={a} 的最佳结果 (最小rel_l2):')
        print(f"    Shape: {best_result['shape']}")
        print(f"    Rel L2: {best_result['rel_l2']:.6e}")
        print(f"    该shape的时间: {best_result['time']:.4f}s")
        print(f"    所有shape总时间: {total_time:.4f}s")

        # 保存到最终结果
        final_results.append({
            'a': a,
            'best_shape': best_result['shape'],
            'rel_l2': best_result['rel_l2'],
            'time': best_result['time'],
            'total_time': total_time
        })

        # 将当前a值下所有shape的详细数据写入单独的CSV文件
        csv_filename_a = f'results_transnet_variable_coefficient_a{a}_all_shapes.csv'
        with open(csv_filename_a, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['a', 'shape', 'rel_l2', 'time(s)']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            for r in results:
                writer.writerow({
                    'a': a,
                    'shape': r['shape'],
                    'rel_l2': r['rel_l2'],
                    'time(s)': r['time']
                })
        print(f'  a={a} 的所有shape数据已保存到: {csv_filename_a}')

        # 清理内存
        del x_test, target_test, results
        gc.collect()

    # 输出最终结果摘要
    print('\n' + '=' * 80)
    print('最终结果摘要（每个a值对应的最佳shape和误差）:')
    print('=' * 80)
    print(f"{'a':<6} {'Best Shape':<12} {'Rel L2':<20} {'Time(s)':<15} {'Total Time(s)':<15}")
    print('-' * 80)
    for r in final_results:
        print(f"{r['a']:<6} {r['best_shape']:<12} {r['rel_l2']:<20.6e} {r['time']:<15.4f} {r['total_time']:<15.4f}")

    # 将最佳结果写入CSV文件
    csv_filename_best = 'results_transnet_variable_coefficient_best.csv'
    with open(csv_filename_best, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['a', 'best_shape', 'rel_l2', 'time(s)', 'total_time(s)']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for r in final_results:
            writer.writerow({
                'a': r['a'],
                'best_shape': r['best_shape'],
                'rel_l2': r['rel_l2'],
                'time(s)': r['time'],
                'total_time(s)': r['total_time']
            })

    print(f'\n最佳结果已保存到: {csv_filename_best}')
    print(f'每个a值的详细数据已分别保存到: results_transnet_variable_coefficient_a*_all_shapes.csv')



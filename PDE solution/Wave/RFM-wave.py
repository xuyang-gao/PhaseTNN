# RFM for Wave equation (1D space + time)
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
        
        # 计算基函数值 σ(w_i x + b_i) 及其导数
        z_pre = np.matmul(x_in, weight.T) + bias  # (N, basis_num+1)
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

def rhs(x_in):
    """Wave equation右端项为0。这里返回零向量。"""
    return np.zeros((x_in.shape[0], 1))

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

def predict_in_batches(basis, coef, x_in, batch_size=10000):
    """分批计算预测值，避免一次性分配过大内存。"""
    outputs = []
    for idx in range(0, len(x_in), batch_size):
        batch = x_in[idx:idx + batch_size]
        basis_batch = basis.eval_basis(x_in=batch, eval_list=['u'])['u']
        outputs.append(np.matmul(basis_batch, coef))
    return np.concatenate(outputs)


def check_sol(coef, x_test, target_test, basis, batch_size=10000):
    y_hat = predict_in_batches(basis, coef, x_in=x_test, batch_size=batch_size)
    mse = np.mean((y_hat - target_test) ** 2)

    info = {}
    info['fitted'] = y_hat
    return mse, info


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

    # RFM: 固定基函数数量
    basis_num = 100000

    # 遍历均匀分布初始化参数 (a=b)
    ab_range = np.arange(81, 102, 10)   # 权重和偏置的均匀分布范围参数

    all_results = []  # 存储所有参数的结果摘要

    print("使用RFM（随机特征方法）求解波动方程")
    print(f'固定 basis_num = {basis_num}')
    print('=' * 60)
    print(f'将遍历范围参数 a=b: {ab_range.tolist()}\n')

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

    # 测试样本
    x_test = sample_mesh_2d(t_mesh=N_t_test, x_mesh=N_x_test,
                           t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max)
    target_test = u_true(x_test, a=a, b=b)
    print('\tTest points: x_test', x_test.shape)
    print(f'\tWave方程参数: a={a}, b={b}, c={c:.6e}')

    time_tuning_start = time.time()

    best_rel_l2 = float('inf')
    best_data = None

    # 遍历 a=b 参数
    for ab_val in ab_range:
        # 构建RFM basis - 使用均匀分布初始化
        my_basis = TransNet(x_dim=2, basis_num=basis_num, include_const=True, nlin_type='tanh')
        my_basis.init_unif(a=ab_val, b=ab_val)  # 使用均匀分布初始化，a=b
        my_basis.set_eval_range(np.array([[t_min, t_max], [x_min, x_max]]))

        # get LS features:
        col_num = (basis_num + 1) * 1
        row_pde = x_pde.shape[0]
        row_bd = x_bd.shape[0]
        row_ic_u = x_ic.shape[0]
        row_ic_ut = x_ic.shape[0]
        row_num = row_pde + row_bd + row_ic_u + row_ic_ut

        # 构造行索引
        ind_pde = np.ones(row_pde, dtype=np.int32) * 1
        ind_bd = np.ones(row_bd, dtype=np.int32) * 2
        ind_ic_u = np.ones(row_ic_u, dtype=np.int32) * 3
        ind_ic_ut = np.ones(row_ic_ut, dtype=np.int32) * 4
        ind_all = np.concatenate([ind_pde, ind_bd, ind_ic_u, ind_ic_ut], axis=0)
        mask_pde = ind_all == 1
        mask_bd = ind_all == 2
        mask_ic_u = ind_all == 3
        mask_ic_ut = ind_all == 4

        # initialize LS matrix
        feature_all = np.zeros((row_num, col_num))
        target_all = np.zeros((row_num, 1))

        # PDE residual: u_tt - c u_xx = 0
        basis_eval_pde = my_basis.eval_basis(x_in=x_pde, eval_list=['u00', 'u11'])
        feature_pde = basis_eval_pde['u00'] - c * basis_eval_pde['u11']
        target_pde = rhs(x_pde)
        feature_all[mask_pde, :] = feature_pde
        target_all[mask_pde, :] = target_pde
        del basis_eval_pde, feature_pde, target_pde
        gc.collect()

        # Boundary (Dirichlet): u(t, x_bd) = u_true(t, x_bd) - 使用真值约束
        basis_bd = my_basis.eval_basis(x_in=x_bd, eval_list=['u'])['u']
        feature_all[mask_bd, :] = basis_bd
        target_all[mask_bd, :] = target_bd
        del basis_bd
        gc.collect()

        # Initial displacement: u(x,0) = u_true(x,0)
        basis_ic_u = my_basis.eval_basis(x_in=x_ic, eval_list=['u'])['u']
        feature_all[mask_ic_u, :] = basis_ic_u
        target_all[mask_ic_u, :] = target_ic
        del basis_ic_u
        gc.collect()

        # Initial velocity: u_t(x,0) = u_t_true(x,0) 
        basis_ic_ut = my_basis.eval_basis(x_in=x_ic, eval_list=['u0'])['u0']
        feature_all[mask_ic_ut, :] = basis_ic_ut
        target_all[mask_ic_ut, :] = target_ic_ut
        del basis_ic_ut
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
    csv_filename = f'results_rfm_wave_basis{basis_num}.csv'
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
        npz_filename = f'rfm_wave_basis{basis_num}_best_ab{best_data["ab"]}.npz'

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
            'domain_range': np.array([[t_min, t_max], [x_min, x_max]]),
            'a': a,
            'b': b,
            'c': c,
            'basis_num': basis_num,
            'N_t_test': N_t_test,
            'N_x_test': N_x_test,
            'tuning_time': time_tuning_total,
        }

        np.savez_compressed(npz_filename, **save_dict)
        print(f'最优结果的详细数据已保存到: {npz_filename}')

    print('=' * 80)

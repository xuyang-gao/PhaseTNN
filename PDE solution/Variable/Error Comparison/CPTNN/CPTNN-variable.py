# Xuyang Gao  2026.4.5
import numpy as np
import torch
import torch.nn as nn
import gc
import time
import csv

class TransNet(object):
    def __init__(self, x_dim, basis_num, include_const=True, nlin_type='tanh', m_groups=None, frequencies=None):
        self.x_dim = x_dim
        self.include_const = include_const
        self.basis_num = basis_num  # 每组神经元数
        self.nlin_type = nlin_type
        
        # 分组和频率参数（用于正弦余弦耦合）
        self.m_groups = m_groups if m_groups is not None else 1
        self.frequencies = frequencies if frequencies is not None else np.array([0.0])
        self.total_basis_num = basis_num * self.m_groups  # 总神经元数
        
        # 如果使用分组，basis_num 必须是偶数
        if self.m_groups > 1:
            assert basis_num % 2 == 0, f'basis_num must be even when using m_groups > 1, got {basis_num}'

        # basis evaluate range
        self.eval_range = np.array([[-1, 1]]*x_dim)

        # coef in [-1,1]^n
        # weight:   (total_basis_num, x_dim)
        # bias:     (total_basis_num)
        self.weight_0 = None
        self.bias_0 = None

        # coef in problem domain
        self.weight = None
        self.bias = None

        # info container
        self.info = {}

    def __repr__(self):
        text = f'basis num per group={self.basis_num} \t total basis num={self.total_basis_num}'
        if self.m_groups > 1:
            text += f' \t m_groups={self.m_groups}'
        text += f' \t nlin_type={self.nlin_type} \t evaluate range='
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
        total_basis_num = self.total_basis_num

        # nd random unit vectors
        weight = np.random.randn(total_basis_num, x_dim)
        weight = weight/np.sqrt(np.sum(weight**2, axis=1, keepdims=True))

        # random loc in [-1,1]^n
        # b = np.linspace(0, 1, total_basis_num)*radius
        b = np.random.rand(total_basis_num)*radius
        self.set_W0_b0(W0=weight*shape, b0=b*shape)

    def init_gaussian(self, sd=1):
        # weight:   (total_basis_num, x_dim)
        # bias:     (total_basis_num)
        total_basis_num = self.total_basis_num
        x_dim = self.x_dim
        W0 = np.random.randn(total_basis_num, x_dim)*sd
        b0 = np.random.randn(total_basis_num)*sd
        self.set_W0_b0(W0=W0, b0=b0)

    def init_unif(self, a=1, b=1):
        # weight:   (total_basis_num, x_dim)
        # bias:     (total_basis_num)
        total_basis_num = self.total_basis_num
        x_dim = self.x_dim
        W0 = (np.random.rand(total_basis_num, x_dim)*2-1)*a
        b0 = (np.random.rand(total_basis_num)*2-1)*b
        self.set_W0_b0(W0=W0, b0=b0)

    def init_dnn(self, init_type='default'):
        if init_type == 'default':
            temp = nn.Linear(in_features=self.x_dim, out_features=self.total_basis_num)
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
            # weight:   (total_basis_num+1, x_dim)
            # bias:     (total_basis_num+1)
            weight = np.concatenate([self.weight, np.zeros((1, self.x_dim))], axis=0)
            bias = np.concatenate([self.bias, np.ones(1)], axis=0)
        else:
            # weight:   (total_basis_num, x_dim)
            # bias:     (total_basis_num)
            weight = self.weight
            bias = self.bias
        
        # 计算基函数值 σ(w_i x + b_i) 及其导数
        z_pre = np.matmul(x_in, weight.T) + bias  # (N, total_basis_num+1)
        z_eval = self.nonlinear(z_pre, max_order=max_order)
        
        # 如果使用分组和频率，应用正弦余弦变换
        if self.m_groups > 1 and self.frequencies is not None:
            # 提取 x 值（假设是 1D）
            x_vals = x_in[:, 0]  # (N,)
            
            # 构建带三角函数的基函数
            basis_list = []
            if self.include_const:
                # 偏置项（第一个基函数）
                basis_list.append(z_eval[0][:, -1:])  # (N, 1) - 常数项在最后
                start_basis = 0  # 基函数从索引0开始
            else:
                start_basis = 0
            
            # 对每组应用正弦余弦变换
            for j in range(self.m_groups):
                start_idx = start_basis + j * self.basis_num
                end_idx = start_basis + (j + 1) * self.basis_num
                group_weight = weight[start_idx:end_idx, :]  # (basis_num, x_dim)
                group_bias = bias[start_idx:end_idx]  # (basis_num,)
                group_z_pre = np.matmul(x_in, group_weight.T) + group_bias  # (N, basis_num)
                group_z_eval = self.nonlinear(group_z_pre, max_order=max_order)
                
                # 计算三角函数值
                freq = self.frequencies[j]
                cos_val = np.cos(2 * np.pi * freq * x_vals)  # (N,)
                sin_val = np.sin(2 * np.pi * freq * x_vals)  # (N,)
                
                half_num = self.basis_num // 2
                
                # 对每个基函数应用变换
                for i in range(self.basis_num):
                    if i < half_num:
                        # 前一半：cos(2π * f_j * x) * σ(w_i x + b_i)
                        trig_val = cos_val
                    else:
                        # 后一半：sin(2π * f_j * x) * σ(w_i x + b_i)
                        trig_val = sin_val
                    
                    # 计算基函数值及其导数
                    basis_func = trig_val[:, np.newaxis] * group_z_eval[0][:, i:i+1]  # (N, 1)
                    basis_list.append(basis_func)
            
            # 拼接所有基函数
            basis_all = np.concatenate(basis_list, axis=1)  # (N, total_basis_num+1)
            
            # 计算导数（如果需要）
            eval_all = {}
            for eval_item in eval_list:
                item_order = len(eval_item)
                if item_order == 1:
                    # u: 基函数值
                    eval_all[eval_item] = basis_all
                elif item_order == 2:
                    # u0: 一阶导数
                    diff_1 = int(eval_item[1])
                    # 需要计算 d/dx [trig(x) * σ(w_i x + b_i)]
                    # = trig'(x) * σ(w_i x + b_i) + trig(x) * σ'(w_i x + b_i) * w_i
                    basis_deriv_list = []
                    if self.include_const:
                        # 偏置项的导数为0
                        basis_deriv_list.append(np.zeros((x_in.shape[0], 1)))
                        start_basis = 0  # 基函数从索引0开始
                    else:
                        start_basis = 0
                    
                    for j in range(self.m_groups):
                        start_idx = start_basis + j * self.basis_num
                        end_idx = start_basis + (j + 1) * self.basis_num
                        group_weight = weight[start_idx:end_idx, :]
                        group_bias = bias[start_idx:end_idx]
                        group_z_pre = np.matmul(x_in, group_weight.T) + group_bias
                        group_z_eval = self.nonlinear(group_z_pre, max_order=1)
                        
                        freq = self.frequencies[j]
                        cos_val = np.cos(2 * np.pi * freq * x_vals)
                        sin_val = np.sin(2 * np.pi * freq * x_vals)
                        cos_deriv = -2 * np.pi * freq * np.sin(2 * np.pi * freq * x_vals)
                        sin_deriv = 2 * np.pi * freq * np.cos(2 * np.pi * freq * x_vals)
                        
                        half_num = self.basis_num // 2
                        for i in range(self.basis_num):
                            if i < half_num:
                                trig_val = cos_val
                                trig_deriv = cos_deriv
                            else:
                                trig_val = sin_val
                                trig_deriv = sin_deriv
                            
                            # 乘积法则
                            basis_deriv = (trig_deriv[:, np.newaxis] * group_z_eval[0][:, i:i+1] + 
                                         trig_val[:, np.newaxis] * group_z_eval[1][:, i:i+1] * group_weight[i, diff_1])
                            basis_deriv_list.append(basis_deriv)
                    
                    eval_all[eval_item] = np.concatenate(basis_deriv_list, axis=1)
                elif item_order == 3:
                    # u00: 二阶导数
                    diff_1 = int(eval_item[1])
                    diff_2 = int(eval_item[2])
                    assert diff_1 == diff_2, "For 1D case, both derivatives should be w.r.t. same variable"
                    
                    basis_deriv2_list = []
                    if self.include_const:
                        basis_deriv2_list.append(np.zeros((x_in.shape[0], 1)))
                        start_basis = 0  # 基函数从索引0开始
                    else:
                        start_basis = 0
                    
                    for j in range(self.m_groups):
                        start_idx = start_basis + j * self.basis_num
                        end_idx = start_basis + (j + 1) * self.basis_num
                        group_weight = weight[start_idx:end_idx, :]
                        group_bias = bias[start_idx:end_idx]
                        group_z_pre = np.matmul(x_in, group_weight.T) + group_bias
                        group_z_eval = self.nonlinear(group_z_pre, max_order=2)
                        
                        freq = self.frequencies[j]
                        cos_val = np.cos(2 * np.pi * freq * x_vals)
                        sin_val = np.sin(2 * np.pi * freq * x_vals)
                        cos_deriv = -2 * np.pi * freq * np.sin(2 * np.pi * freq * x_vals)
                        sin_deriv = 2 * np.pi * freq * np.cos(2 * np.pi * freq * x_vals)
                        cos_deriv2 = -(2 * np.pi * freq)**2 * np.cos(2 * np.pi * freq * x_vals)
                        sin_deriv2 = -(2 * np.pi * freq)**2 * np.sin(2 * np.pi * freq * x_vals)
                        
                        half_num = self.basis_num // 2
                        for i in range(self.basis_num):
                            if i < half_num:
                                trig_val = cos_val
                                trig_deriv = cos_deriv
                                trig_deriv2 = cos_deriv2
                            else:
                                trig_val = sin_val
                                trig_deriv = sin_deriv
                                trig_deriv2 = sin_deriv2
                            
                            w_i = group_weight[i, diff_1]
                            # 二阶导数：d^2/dx^2 [trig(x) * σ(w_i x + b_i)]
                            # = trig''(x) * σ(w_i x + b_i) + 2 * trig'(x) * σ'(w_i x + b_i) * w_i + trig(x) * σ''(w_i x + b_i) * w_i^2
                            basis_deriv2 = (trig_deriv2[:, np.newaxis] * group_z_eval[0][:, i:i+1] +
                                         2 * trig_deriv[:, np.newaxis] * group_z_eval[1][:, i:i+1] * w_i +
                                         trig_val[:, np.newaxis] * group_z_eval[2][:, i:i+1] * w_i**2)
                            basis_deriv2_list.append(basis_deriv2)
                    
                    eval_all[eval_item] = np.concatenate(basis_deriv2_list, axis=1)
            
            return eval_all
        else:
            # 原始逻辑（不使用分组）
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
    # # 固定随机种子, 不想固定就注释掉下面三行即可
    # seed = 4321
    # np.random.seed(seed)
    # torch.manual_seed(seed)

    x_min, x_max = -1, 1
    N_train = 2001
    N_test = 8000

    # basis setting
    basis_num = 2  # 每组神经元数（必须是偶数）
    shape_range = np.arange(2, 3, 2)
    radius = 1.5
    m_groups = 2000 # 组数 m，将神经元分成 m 组

    a_range = np.arange(5, 6, 100)

    # 存储所有 (a, shape) 的结果
    all_results = []

    # 训练样本
    print('Sampling:')
    x_pde = sample_1d_mesh(N_train, x_min=x_min, x_max=x_max)
    # Boundary points: x = -1 and x = 1
    x_bd = np.array([[-1.0], [1.0]])
    
    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points: x_bd', x_bd.shape)
    print(f'\n开始遍历a值: {a_range.tolist()}\n')
    print(f'对于每个a值，将遍历shape值: {shape_range.tolist()}\n')

    # 外层循环：遍历a值
    for a in a_range:
        print('=' * 60)
        print(f'处理 a = {a}')
        print('=' * 60)

        # 根据a值设置频率范围
        frequencies = np.linspace(0, 300, m_groups)
        
        x_test = sample_1d_mesh(x_mesh=N_test, x_min=x_min, x_max=x_max)
        target_test = u_true(x_test, a=a)

        total_basis_num = basis_num * m_groups
        print(f'\tUsing Coupled Phase TNN: basis_num_per_group={basis_num}, m_groups={m_groups}, total_basis_num={total_basis_num}')
        print(f'\tFrequency range: [0, {300}]')
        print('\tTest points: x_test', x_test.shape)

        # 针对当前a值的最优结果跟踪
        best_rel_l2_for_a = float('inf')
        best_shape_for_a = None
        best_test_mse_for_a = None
        best_solve_time_for_a = None
        best_coef_for_a = None
        best_fitted_test_for_a = None
        best_target_test_for_a = None
        best_x_test_for_a = None
        best_basis_weight_for_a = None
        best_basis_bias_for_a = None

        # 内层循环：遍历shape值
        for shape in shape_range:
            # construct features
            my_basis = TransNet(x_dim=1, basis_num=basis_num, m_groups=m_groups, frequencies=frequencies)
            my_basis.init_pde_basis(shape=shape, radius=radius)
            
            total_basis_num = basis_num * m_groups

            # get LS features:
            col_num = (total_basis_num + 1) * 1  # +1 for constant term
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

            # 输出：只显示shape、时间和test_mse
            print(f'  shape={shape:2d}, time={solve_time:.4f}s, test_mse={mse_test:.6e}, rel_l2={rel_l2:.6e}')
            
            # 保存当前 (a, shape) 的结果到总列表
            all_results.append({
                'a': a,
                'shape': shape,
                'test_mse': mse_test,
                'rel_l2': rel_l2,
                'solve_time': solve_time
            })

            # 如果当前结果更优（针对当前a值），保存最优数据
            if rel_l2 < best_rel_l2_for_a:
                best_rel_l2_for_a = rel_l2
                best_test_mse_for_a = mse_test
                best_shape_for_a = shape
                best_solve_time_for_a = solve_time
                best_coef_for_a = coef.copy()
                best_fitted_test_for_a = fitted_test.copy()
                best_target_test_for_a = target_test.copy()
                best_x_test_for_a = x_test.copy()
                best_basis_weight_for_a = my_basis.weight.copy() if my_basis.weight is not None else None
                best_basis_bias_for_a = my_basis.bias.copy() if my_basis.bias is not None else None
            
            # 清理内存
            del my_basis, feature_all, target_all, coef
            gc.collect()

        # 内层shape循环结束后，保存当前a值的最优结果到npz文件
        if best_coef_for_a is not None:
            npz_filename = f'best_result_a{a}_cptnn_variable_coefficient.npz'

            # 计算逐点误差
            pointwise_error = best_fitted_test_for_a - best_target_test_for_a
            abs_error = np.abs(pointwise_error)

            save_dict = {
                'coef': best_coef_for_a,
                'fitted_test': best_fitted_test_for_a,
                'target_test': best_target_test_for_a,
                'x_test': best_x_test_for_a,
                'pointwise_error': pointwise_error,
                'abs_error': abs_error,
                'a': a,
                'shape': best_shape_for_a,
                'test_mse': best_test_mse_for_a,
                'rel_l2': best_rel_l2_for_a,
                'solve_time': best_solve_time_for_a,
                'total_basis_num': basis_num * m_groups,
                'basis_weight': best_basis_weight_for_a,
                'basis_bias': best_basis_bias_for_a,
                'basis_num': basis_num,
                'm_groups': m_groups,
                'domain_range': np.array([[x_min, x_max]]),
                'N_test': N_test,
            }
            np.savez_compressed(npz_filename, **save_dict)
            print(f'a = {a} 的最优结果数据已保存到: {npz_filename}')

        # 清理当前a值的测试数据
        del x_test, target_test
        gc.collect()
        

    # 将所有 (a, shape) 的结果写入一个CSV文件
    csv_filename = 'results_cptnn_variable_coefficient_all.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['a', 'shape', 'test_mse', 'rel_l2', 'time_s']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                'a': r['a'],
                'shape': r['shape'],
                'test_mse': r['test_mse'],
                'rel_l2': r['rel_l2'],
                'time_s': r['solve_time']
            })
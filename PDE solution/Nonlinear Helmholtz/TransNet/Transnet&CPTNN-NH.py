# Xuyang Gao  2026.4.5
# Nonlinear Helmholtz
# 遍历a，记录单次最小二乘时间，调shape总时间
# group=1 transnet; group＞1 CPTNN
# 求解 1D 非线性方程: d²u/dx² - λu + β sin(u) = f(x)
# 其中 λ = 50, β = 10
# 真解: u(x) = sin(3πax + 3π/20) cos(4πax - 2π/5) + 3/2 + x/10
# 边界条件: u(-1) = a, u(1) = b
# f(x) = u''(x) - 50u(x) + 10 sin(u(x))
import numpy as np
import torch.nn as nn
import gc
import time
import csv

class TransNet(object):
    def __init__(self, x_dim, basis_num, include_const=True, nlin_type='tanh', m_groups=None, frequencies=None, use_trig=True):
        self.x_dim = x_dim
        self.include_const = include_const
        self.basis_num = basis_num  # neurons per group
        self.nlin_type = nlin_type
        self.use_trig = use_trig  # 是否启用正弦余弦耦合变换

        # 分组和频率参数（用于正弦余弦耦合）
        self.m_groups = m_groups if m_groups is not None else 1
        self.frequencies = frequencies
        self.total_basis_num = self.basis_num * self.m_groups

        # 如果使用分组，basis_num 必须是偶数
        if self.m_groups > 1 and self.use_trig:
            assert self.basis_num % 2 == 0, f'basis_num must be even when using m_groups > 1, got {self.basis_num}'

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
        text += f' \t nlin_type={self.nlin_type} \t use_trig={self.use_trig} \t evaluate range='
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
            weight = self.weight
            bias = self.bias
        
        # 计算基函数值 σ(w_i x + b_i) 及其导数
        z_pre = np.matmul(x_in, weight.T) + bias
        z_eval = self.nonlinear(z_pre, max_order=max_order)
        
        # 如果使用分组和频率，应用正弦余弦变换
        if self.use_trig and self.m_groups > 1 and self.frequencies is not None:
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

    # 网络类型切换
    # use_trig = True  # True: 使用CPTNN (正弦余弦耦合), False: 使用TransNet (原始)
    use_trig = False

    # CPTNN参数 (use_trig=True时使用)
    basis_num_per_group_cptnn = 4  # 每组神经元数（必须是偶数）
    m_groups_cptnn = 500           # 组数
    freq_min = 0                    # 频率范围最小值
    freq_max = 5

    # TransNet参数 (use_trig=False时使用)
    total_basis_num_transnet = 100000  # TransNet总基函数数 (= basis_num_per_group_cptnn * m_groups_cptnn)

    # 基函数初始化参数
    shape_range = np.arange(152, 201, 2) # shape参数范围（遍历）
    radius = 1.5
    
    # Picard迭代参数
    iter_picard = 10               # Picard迭代次数
    
    # 遍历a值的范围
    a_range = np.arange(50, 201, 2000)
    
    # ============================================================================
    
    # 根据use_trig设置网络参数
    if use_trig:
        # CPTNN：分组 + 正弦/余弦调制
        basis_num_per_group = basis_num_per_group_cptnn
        m_groups = m_groups_cptnn
        total_basis_num = basis_num_per_group * m_groups
        print(f"使用 CPTNN (正弦余弦耦合): basis_num_per_group={basis_num_per_group}, m_groups={m_groups}, total_basis_num={total_basis_num}")
    else:
        # TransNet：不使用分组，基函数总数与CPTNN相同
        basis_num_per_group = total_basis_num_transnet
        m_groups = 1
        total_basis_num = basis_num_per_group
        print(f"使用 TransNet (原始): basis_num={basis_num_per_group}, m_groups={m_groups}, total_basis_num={total_basis_num}")
    
    # 存储每个a值的最优结果
    final_results = []
    
    # 训练样本
    print('Sampling:')
    x_pde = sample_1d_mesh(N_train, x_min=x_min, x_max=x_max)
    # Boundary points: x = -1 and x = 1
    x_bd = np.array([[-1.0], [1.0]])
    
    print('\tCollocation points: x_pde ', x_pde.shape)
    print('\tBoundary points: x_bd', x_bd.shape)
    print(f'\n开始遍历a值: {a_range.tolist()}\n')
    print(f'对于每个a值，将遍历shape值: {shape_range.tolist()}\n')

    for a_param in a_range:
        print('=' * 60)
        print(f'处理 a = {a_param}')
        print('=' * 60)
        
        # 记录当前a值遍历所有shape的开始时间
        time_start_all_shapes = time.time()
        
        # 存储当前a值下所有shape的结果
        results = []
        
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

        # 根据a值设置频率范围（仅CPTNN需要）
        if use_trig:
            frequencies = np.linspace(freq_min, freq_max * a_param, m_groups)  # 使用参数区定义的频率范围
        else:
            frequencies = None  # TransNet不需要频率
        
        # 测试样本（每个a值都需要重新生成）
        x_test = sample_1d_mesh(x_mesh=N_test, x_min=x_min, x_max=x_max)
        target_test = u_true(x_test, a_param)
        
        # 计算并显示边界条件值
        u_at_minus1 = u_true(np.array([[-1.0]]), a_param)[0, 0]
        u_at_plus1 = u_true(np.array([[1.0]]), a_param)[0, 0]
        print(f'\tBoundary condition: u(-1) = {u_at_minus1:.10f}, u(1) = {u_at_plus1:.10f}')

        if use_trig:
            print(f'\tUsing CPTNN: basis_num_per_group={basis_num_per_group}, m_groups={m_groups}, total_basis_num={total_basis_num}')
        else:
            print(f'\tUsing TransNet: basis_num={basis_num_per_group}, m_groups={m_groups}, total_basis_num={total_basis_num}')

        for shape in shape_range:
            # construct features
            my_basis = TransNet(
                x_dim=1,
                basis_num=basis_num_per_group,
                m_groups=m_groups,
                frequencies=frequencies,
                use_trig=use_trig
            )
            my_basis.init_pde_basis(shape=shape, radius=radius)

            # get LS features:
            col_num = my_basis.total_basis_num + (1 if my_basis.include_const else 0)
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
            
            print(f'    shape={shape:2d}, time={solve_time:.4f}s, test_mse={mse_test:.6e}, rel_l2={rel_l2:.6e}')
            
            # 保存当前 (a, shape) 的结果到当前a的结果列表
            results.append({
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
                # 保存系数和预测值（深拷贝）
                best_coef_for_a = coef.copy()
                best_fitted_test_for_a = fitted_test.copy()
                best_target_test_for_a = target_test.copy()
                best_x_test_for_a = x_test.copy()
                # 保存basis的关键参数（用于重建basis）
                best_basis_weight_for_a = my_basis.weight.copy() if my_basis.weight is not None else None
                best_basis_bias_for_a = my_basis.bias.copy() if my_basis.bias is not None else None
            
            # 清理内存
            del my_basis, feature_all, target_all, coef
            gc.collect()
        
        # 计算当前a值遍历所有shape的总时间
        time_end_all_shapes = time.time()
        total_time = time_end_all_shapes - time_start_all_shapes
        
        # 当前a值遍历完成，输出该a值的最优结果
        print('\n' + '-' * 60)
        print(f'a = {a_param} 的最优结果:')
        print(f'  最优 Shape: {best_shape_for_a}')
        print(f'  Test MSE: {best_test_mse_for_a:.6e}')
        print(f'  Rel L2: {best_rel_l2_for_a:.6e}')
        print(f'  该shape的时间: {best_solve_time_for_a:.4f}s')
        print(f'  所有shape总时间: {total_time:.4f}s')
        print('-' * 60 + '\n')
        
        # 保存到最终结果摘要
        final_results.append({
            'a': a_param,
            'best_shape': best_shape_for_a,
            'test_mse': best_test_mse_for_a,
            'rel_l2': best_rel_l2_for_a,
            'time': best_solve_time_for_a,
            'total_time': total_time
        })
        
        # 将当前a值下所有shape的详细数据写入单独的CSV文件
        csv_filename_a = f'results_a{a_param}_cptnn_nonlinear_all_shapes.csv' if use_trig else f'results_a{a_param}_transnet_nonlinear_all_shapes.csv'
        with open(csv_filename_a, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['a', 'shape', 'test_mse', 'rel_l2', 'time(s)']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for r in results:
                writer.writerow({
                    'a': a_param,
                    'shape': r['shape'],
                    'test_mse': r['test_mse'],
                    'rel_l2': r['rel_l2'],
                    'time(s)': r['solve_time']
                })
        print(f'a = {a_param} 的所有shape数据已保存到: {csv_filename_a}')
        
        # 保存当前a值的最优结果到npz文件
        if best_coef_for_a is not None:
            npz_filename = f'best_result_a{a_param}_cptnn_nonlinear.npz' if use_trig else f'best_result_a{a_param}_transnet_nonlinear.npz'
            
            # 计算逐点误差
            pointwise_error = best_fitted_test_for_a - best_target_test_for_a
            abs_error = np.abs(pointwise_error)
            
            # 保存所有数据
            save_dict = {
                'coef': best_coef_for_a,  # 最优系数
                'fitted_test': best_fitted_test_for_a,  # 预测值
                'target_test': best_target_test_for_a,  # 真值
                'x_test': best_x_test_for_a,  # 测试点坐标
                'pointwise_error': pointwise_error,  # 逐点误差
                'abs_error': abs_error,  # 绝对误差
                'a': a_param,  # a参数
                'shape': best_shape_for_a,  # 最优shape参数
                'test_mse': best_test_mse_for_a,  # 测试MSE
                'rel_l2': best_rel_l2_for_a,  # 相对L2误差
                'solve_time': best_solve_time_for_a,  # 求解时间
                'total_basis_num': total_basis_num,  # 总基函数数
                'basis_weight': best_basis_weight_for_a,  # basis权重（用于重建basis）
                'basis_bias': best_basis_bias_for_a,  # basis偏置
                'use_trig': use_trig,  # 是否使用三角函数耦合
                'basis_num': basis_num_per_group,  # 每组基函数数
                'm_groups': m_groups,  # 组数
                'domain_range': np.array([[x_min, x_max]]),  # 域范围
                'lambda_val': lambda_val,  # 方程参数λ
                'beta_val': beta_val,  # 方程参数β
                'N_test': N_test,  # 测试点数
                'iter_picard': iter_picard,  # Picard迭代次数
            }
            
            np.savez_compressed(npz_filename, **save_dict)
            print(f'a = {a_param} 的最优结果数据已保存到: {npz_filename}\n')
        
        # 清理内存
        del x_test, target_test, results
        gc.collect()

    # 输出最终结果摘要
    print('\n' + '=' * 80)
    print('最终结果摘要（每个a值对应的最佳shape和误差）:')
    print('=' * 80)
    print(f"{'a':<6} {'Best Shape':<12} {'Test MSE':<20} {'Rel L2':<20} {'Time(s)':<15} {'Total Time(s)':<15}")
    print('-' * 80)
    for r in final_results:
        print(f"{r['a']:<6} {r['best_shape']:<12} {r['test_mse']:<20.6e} {r['rel_l2']:<20.6e} {r['time']:<15.4f} {r['total_time']:<15.4f}")
    
    # 将最佳结果写入CSV文件
    csv_filename_best = 'results_cptnn_nonlinear_best.csv' if use_trig else 'results_transnet_nonlinear_best.csv'
    with open(csv_filename_best, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['a', 'best_shape', 'test_mse', 'rel_l2', 'time(s)', 'total_time(s)']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for r in final_results:
            writer.writerow({
                'a': r['a'],
                'best_shape': r['best_shape'],
                'test_mse': r['test_mse'],
                'rel_l2': r['rel_l2'],
                'time(s)': r['time'],
                'total_time(s)': r['total_time']
            })
    
    print(f'\n最佳结果已保存到: {csv_filename_best}')
    network_type = 'CPTNN' if use_trig else 'TransNet'
    print(f'每个a值的详细数据已分别保存到: results_a*_{network_type.lower()}_nonlinear_all_shapes.csv')
    print(f'每个a值的最优结果数据已分别保存到: best_result_a*_{network_type.lower()}_nonlinear.npz')
    print('=' * 80)


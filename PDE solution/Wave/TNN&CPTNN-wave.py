# Xuyang Gao  2026.4.5
import numpy as np
import torch.nn as nn
import gc
import time
import csv

class TransNet(object):
    def __init__(self, x_dim, basis_num, include_const=True, nlin_type='tanh', m_groups=None, frequencies=None, use_trig=True):
        self.x_dim = x_dim
        self.include_const = include_const
        self.basis_num = basis_num  # 每组神经元数
        self.nlin_type = nlin_type
        self.use_trig = use_trig  # 是否启用正弦余弦耦合变换
        
        # 分组和频率参数（用于正弦余弦耦合）
        self.m_groups = m_groups if m_groups is not None else 1
        self.frequencies = frequencies if frequencies is not None else None
        self.total_basis_num = basis_num * self.m_groups  # 总神经元数
        
        # 如果使用分组，basis_num 必须是偶数
        if self.m_groups > 1:
            assert basis_num % 2 == 0, f'basis_num must be even when using m_groups > 1, got {basis_num}'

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
            # weight:   (total_basis_num, x_dim)
            # bias:     (total_basis_num)
            weight = self.weight
            bias = self.bias
        
        # 计算基函数值 σ(w_i x + b_i) 及其导数
        z_pre = np.matmul(x_in, weight.T) + bias  # (N, total_basis_num+1)
        z_eval = self.nonlinear(z_pre, max_order=max_order)
        
        # 如果使用分组和频率，应用正弦余弦变换（2D版本）
        if self.use_trig and self.m_groups > 1 and self.frequencies is not None:
            # 提取 x 值（2D）
            x0_vals = x_in[:, 0]  # (N,)
            x1_vals = x_in[:, 1]  # (N,)
            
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
                
                # 计算三角函数值（2D版本：使用频率对 (j1, j2)）
                j1, j2 = self.frequencies[j]  # (j1, j2) 频率对
                x_vals = j1 * x0_vals + j2 * x1_vals  # (N,)
                cos_val = np.cos(2 * np.pi * x_vals)  # (N,)
                sin_val = np.sin(2 * np.pi * x_vals)  # (N,)
                
                half_num = self.basis_num // 2
                
                # 对每个基函数应用变换
                for i in range(self.basis_num):
                    if i < half_num:
                        # 前一半：cos(2π * (j1*x0 + j2*x1)) * σ(w_i x + b_i)
                        trig_val = cos_val
                    else:
                        # 后一半：sin(2π * (j1*x0 + j2*x1)) * σ(w_i x + b_i)
                        trig_val = sin_val
                    
                    # 计算基函数值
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
                    # u0 或 u1: 一阶导数
                    diff_1 = int(eval_item[1])
                    # 需要计算 d/dx_diff_1 [trig(x) * σ(w_i x + b_i)]
                    # = trig'(x) * σ(w_i x + b_i) + trig(x) * σ'(w_i x + b_i) * w_i[diff_1]
                    basis_deriv_list = []
                    if self.include_const:
                        # 偏置项的导数为0
                        basis_deriv_list.append(np.zeros((x_in.shape[0], 1)))
                        start_basis = 0
                    else:
                        start_basis = 0
                    
                    for j in range(self.m_groups):
                        start_idx = start_basis + j * self.basis_num
                        end_idx = start_basis + (j + 1) * self.basis_num
                        group_weight = weight[start_idx:end_idx, :]
                        group_bias = bias[start_idx:end_idx]
                        group_z_pre = np.matmul(x_in, group_weight.T) + group_bias
                        group_z_eval = self.nonlinear(group_z_pre, max_order=1)
                        
                        j1, j2 = self.frequencies[j]
                        x_vals = j1 * x0_vals + j2 * x1_vals
                        cos_val = np.cos(2 * np.pi * x_vals)
                        sin_val = np.sin(2 * np.pi * x_vals)
                        # 计算三角函数的导数（对 x_diff_1）
                        if diff_1 == 0:
                            cos_deriv = -2 * np.pi * j1 * np.sin(2 * np.pi * x_vals)
                            sin_deriv = 2 * np.pi * j1 * np.cos(2 * np.pi * x_vals)
                        else:  # diff_1 == 1
                            cos_deriv = -2 * np.pi * j2 * np.sin(2 * np.pi * x_vals)
                            sin_deriv = 2 * np.pi * j2 * np.cos(2 * np.pi * x_vals)
                        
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
                    # u00, u11, u01: 二阶导数
                    diff_1 = int(eval_item[1])
                    diff_2 = int(eval_item[2])
                    
                    basis_deriv2_list = []
                    if self.include_const:
                        basis_deriv2_list.append(np.zeros((x_in.shape[0], 1)))
                        start_basis = 0
                    else:
                        start_basis = 0
                    
                    for j in range(self.m_groups):
                        start_idx = start_basis + j * self.basis_num
                        end_idx = start_basis + (j + 1) * self.basis_num
                        group_weight = weight[start_idx:end_idx, :]
                        group_bias = bias[start_idx:end_idx]
                        group_z_pre = np.matmul(x_in, group_weight.T) + group_bias
                        group_z_eval = self.nonlinear(group_z_pre, max_order=2)
                        
                        j1, j2 = self.frequencies[j]
                        x_vals = j1 * x0_vals + j2 * x1_vals
                        cos_val = np.cos(2 * np.pi * x_vals)
                        sin_val = np.sin(2 * np.pi * x_vals)
                        
                        # 计算三角函数的一阶导数（对 x0 和 x1）
                        cos_deriv_x0 = -2 * np.pi * j1 * np.sin(2 * np.pi * x_vals)
                        sin_deriv_x0 = 2 * np.pi * j1 * np.cos(2 * np.pi * x_vals)
                        cos_deriv_x1 = -2 * np.pi * j2 * np.sin(2 * np.pi * x_vals)
                        sin_deriv_x1 = 2 * np.pi * j2 * np.cos(2 * np.pi * x_vals)
                        
                        # 根据 diff_1 选择对应的一阶导数（用于同变量二阶导数）
                        if diff_1 == 0:
                            cos_deriv1 = cos_deriv_x0
                            sin_deriv1 = sin_deriv_x0
                        else:  # diff_1 == 1
                            cos_deriv1 = cos_deriv_x1
                            sin_deriv1 = sin_deriv_x1
                        
                        # 计算三角函数的二阶导数
                        if diff_1 == diff_2:
                            # u00 或 u11: 对同一变量的二阶导数
                            if diff_1 == 0:
                                cos_deriv2_val = -(2 * np.pi * j1)**2 * np.cos(2 * np.pi * x_vals)
                                sin_deriv2_val = -(2 * np.pi * j1)**2 * np.sin(2 * np.pi * x_vals)
                            else:  # diff_1 == 1
                                cos_deriv2_val = -(2 * np.pi * j2)**2 * np.cos(2 * np.pi * x_vals)
                                sin_deriv2_val = -(2 * np.pi * j2)**2 * np.sin(2 * np.pi * x_vals)
                        else:
                            # u01 或 u10: 混合二阶导数 d^2/dx0 dx1
                            # d^2/dx0 dx1 [cos(2π * (j1*x0 + j2*x1))] = -(2π)^2 * j1 * j2 * cos(2π * (j1*x0 + j2*x1))
                            cos_deriv2_val = -(2 * np.pi)**2 * j1 * j2 * np.cos(2 * np.pi * x_vals)
                            sin_deriv2_val = -(2 * np.pi)**2 * j1 * j2 * np.sin(2 * np.pi * x_vals)
                        
                        half_num = self.basis_num // 2
                        for i in range(self.basis_num):
                            if i < half_num:
                                trig_val = cos_val
                                trig_deriv1 = cos_deriv1
                                trig_deriv2 = cos_deriv2_val
                            else:
                                trig_val = sin_val
                                trig_deriv1 = sin_deriv1
                                trig_deriv2 = sin_deriv2_val
                            
                            w_i_diff1 = group_weight[i, diff_1]
                            w_i_diff2 = group_weight[i, diff_2]
                            
                            # 二阶导数：d^2/dx_diff1 dx_diff2 [trig(x) * σ(w_i x + b_i)]
                            if diff_1 == diff_2:
                                # = trig''(x) * σ(w_i x + b_i) + 2 * trig'(x) * σ'(w_i x + b_i) * w_i + trig(x) * σ''(w_i x + b_i) * w_i^2
                                basis_deriv2 = (trig_deriv2[:, np.newaxis] * group_z_eval[0][:, i:i+1] +
                                             2 * trig_deriv1[:, np.newaxis] * group_z_eval[1][:, i:i+1] * w_i_diff1 +
                                             trig_val[:, np.newaxis] * group_z_eval[2][:, i:i+1] * w_i_diff1**2)
                            else:
                                # 混合导数：d^2/dx0 dx1 [trig(x) * σ(w_i x + b_i)]
                                # = trig''(x) * σ(w_i x + b_i) + trig'(x)对x0 * σ'(w_i x + b_i) * w_i0 + trig'(x)对x1 * σ'(w_i x + b_i) * w_i1 + trig(x) * σ''(w_i x + b_i) * w_i0 * w_i1
                                # 使用已经计算好的对 x0 和 x1 的一阶导数
                                if i < half_num:  # cos
                                    trig_deriv_x0 = cos_deriv_x0
                                    trig_deriv_x1 = cos_deriv_x1
                                else:  # sin
                                    trig_deriv_x0 = sin_deriv_x0
                                    trig_deriv_x1 = sin_deriv_x1
                                
                                # d^2/dx0 dx1 = trig''(x) * σ + trig'(x)对x0 * σ' * w_i1 + trig'(x)对x1 * σ' * w_i0 + trig(x) * σ'' * w_i0 * w_i1
                                # 注意：根据链式法则，先对 diff_1 求导再对 diff_2 求导，所以权重需要交叉使用
                                basis_deriv2 = (trig_deriv2[:, np.newaxis] * group_z_eval[0][:, i:i+1] +
                                             trig_deriv_x0[:, np.newaxis] * group_z_eval[1][:, i:i+1] * w_i_diff2 +
                                             trig_deriv_x1[:, np.newaxis] * group_z_eval[1][:, i:i+1] * w_i_diff1 +
                                             trig_val[:, np.newaxis] * group_z_eval[2][:, i:i+1] * w_i_diff1 * w_i_diff2)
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
                    eval_all[eval_item] = z_eval[item_order-1]*weight[:, diff_1]*weight[:, diff_2]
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


def check_sol(coef, x_test, target_test, basis):
    basis_test = basis.eval_basis(x_in=x_test, eval_list=['u'])['u']
    y_hat = np.matmul(basis_test, coef)
    mse = np.mean((y_hat - target_test) ** 2)

    info={}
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

    # basis setting
    basis_num_per_group = 10  # 每组神经元数（必须是偶数）
    # shape_range = np.arange(2, 3, 2)
    shape_range = np.arange(2, 351, 2)
    radius = 1.5
    # use_trig = True  # 切换正弦余弦耦合：True 启用 CPTNN，False 使用原始 TransNet
    use_trig = False

    m_groups_per_dim = 20  # 每个方向的频率数
    j1_vals = np.linspace(-20, 20, m_groups_per_dim)  # t 方向的频率
    j2_vals = np.linspace(-20, 20, m_groups_per_dim)  # x 方向的频率
    j_list = [(j1, j2) for j1 in j1_vals for j2 in j2_vals]
    total_m_groups_trig = len(j_list)  # 总组数，等于频率对的个数
    total_basis_num_trig = basis_num_per_group * total_m_groups_trig
    
    if use_trig:
        # CPTNN：分组 + 正弦/余弦调制
        basis_num = basis_num_per_group
        m_groups = total_m_groups_trig
        frequencies = j_list
        total_basis_num = total_basis_num_trig
    else:
        # TNN：基函数个数与CPTNN总基函数相同
        basis_num = total_basis_num_trig
        m_groups = 1
        frequencies = None
        total_basis_num = basis_num

    # 存储结果
    results = []
    
    # 保存最优结果的数据（按相对误差rel_l2衡量）
    best_coef = None
    best_fitted_test = None
    best_target_test = None
    best_x_test = None
    best_shape = None
    best_basis_weight = None
    best_basis_bias = None
    best_test_mse = None
    best_rel_l2 = float('inf')
    best_solve_time = None
    
    if use_trig:
        print(f"每个方向的频率数: {m_groups_per_dim}")
        print(f"频率对总个数: {total_m_groups_trig}")
        print(f"频率对列表: {frequencies}")
    else:
        print("使用原始 TransNet（未启用正弦/余弦耦合），基函数数目与CPTNN基函数总数保持一致")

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
    if use_trig:
        print(f'\tUsing Coupled Phase TNN 2D: basis_num_per_group={basis_num}, m_groups={m_groups}, total_basis_num={total_basis_num}')
    else:
        print(f'\tUsing Transnet 2D (no trig): basis_num_per_group={basis_num}, m_groups={m_groups}, total_basis_num={total_basis_num}')


    # 测试样本
    x_test = sample_mesh_2d(t_mesh=N_t_test, x_mesh=N_x_test,
                           t_min=t_min, t_max=t_max, x_min=x_min, x_max=x_max)
    target_test = u_true(x_test, a=a, b=b)
    print('\tTest points: x_test', x_test.shape)
    print(f'\tWave方程参数: a={a}, b={b}, c={c:.6e}')

    print(f'\n开始遍历shape值: {shape_range.tolist()}\n')

    # 遍历shape值
    for shape in shape_range:
        # construct features
        my_basis = TransNet(x_dim=2, basis_num=basis_num, m_groups=m_groups, frequencies=frequencies, use_trig=use_trig)
        my_basis.init_pde_basis(shape=shape, radius=radius)
        my_basis.set_eval_range(np.array([[t_min, t_max], [x_min, x_max]]))

        # get LS features:
        col_num = (total_basis_num + 1) * 1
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

        # 输出：只显示shape、时间、test_mse和rel_l2
        print(f'shape={shape:2d}, time={solve_time:.4f}s, test_mse={mse_test:.6e}, rel_l2={rel_l2:.6e}')

        # 保存结果
        results.append({
            'shape': shape,
            'test_mse': mse_test,
            'rel_l2': rel_l2,
            'solve_time': solve_time,
            'total_basis_num': total_basis_num
        })

        # 如果当前结果更优（按相对误差rel_l2衡量），保存最优数据（用于后续绘图）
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

    # 输出结果摘要
    print('\n' + '=' * 60)
    print('结果摘要:')
    print('=' * 60)
    print(f"{'Shape':<8} {'Test MSE':<20} {'Rel L2':<20} {'Time(s)':<10}")
    print('-' * 60)
    for r in results:
        print(f"{r['shape']:<8} {r['test_mse']:<20.6e} {r['rel_l2']:<20.6e} {r['solve_time']:<10.4f}")

    # 找到最佳结果（按相对误差rel_l2衡量）
    best_result = min(results, key=lambda x: x['rel_l2'])
    print('\n最佳结果 (最小rel_l2相对误差):')
    print(f"  Shape: {best_result['shape']}")
    print(f"  Test MSE: {best_result['test_mse']:.6e}")
    print(f"  Rel L2: {best_result['rel_l2']:.6e}")
    print(f"  Time: {best_result['solve_time']:.4f}s")

    # 将结果写入CSV文件
    csv_filename = 'results_cptnn_wave1d.csv' if use_trig else 'results_transnet_wave1d.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['shape', 'test_mse', 'rel_l2', 'total_basis_num']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for r in results:
            writer.writerow({
                'shape': r['shape'],
                'test_mse': r['test_mse'],
                'rel_l2': r['rel_l2'],
                'total_basis_num': r['total_basis_num']
            })

    print(f'\n结果已保存到: {csv_filename}')

    # 保存最优结果的所有数据（用于后续绘图）
    if best_coef is not None:
        npz_filename = 'best_result_cptnn_wave1d.npz' if use_trig else 'best_result_transnet_wave1d.npz'
        
        # 计算逐点误差
        pointwise_error = best_fitted_test - best_target_test
        abs_error = np.abs(pointwise_error)
                
        # 保存所有数据
        save_dict = {
            'coef': best_coef,  # 最优系数
            'fitted_test': best_fitted_test,  # 预测值
            'target_test': best_target_test,  # 真值
            'x_test': best_x_test,  # 测试点坐标 [t, x]
            'pointwise_error': pointwise_error,  # 逐点误差
            'abs_error': abs_error,  # 绝对误差
            'shape': best_shape,  # 最优shape参数
            'test_mse': best_test_mse,  # 测试MSE
            'rel_l2': best_rel_l2,  # 相对L2误差
            'solve_time': best_solve_time,  # 求解时间
            'total_basis_num': total_basis_num,  # 总基函数数
            'basis_weight': best_basis_weight,  # basis权重（用于重建basis）
            'basis_bias': best_basis_bias,  # basis偏置
            'use_trig': use_trig,  # 是否使用三角函数耦合
            'basis_num': basis_num,  # 每组基函数数
            'm_groups': m_groups,  # 组数
            'frequencies': np.array(frequencies, dtype=np.float64) if frequencies is not None else None,  # 频率列表 (N, 2) 或 None
            'm_groups_per_dim': m_groups_per_dim if use_trig else None,  # 每个方向的频率数（仅CPTNN）
            'domain_range': np.array([[t_min, t_max], [x_min, x_max]]),  # 域范围
            'a': a,  # 真解参数a
            'b': b,  # 真解参数b
            'c': c,  # 波速系数
            'N_t_test': N_t_test,  # 测试时间网格数
            'N_x_test': N_x_test,  # 测试空间网格数
        }
        
        np.savez_compressed(npz_filename, **save_dict)
        print(f'\n最优结果数据已保存到: {npz_filename} (按rel_l2相对误差选择)')
        print(f'  最优参数: shape={best_shape}, rel_l2={best_rel_l2:.6e}, test_mse={best_test_mse:.6e}')
        print('  包含数据: coef, fitted_test, target_test, x_test, pointwise_error, abs_error')
        print('  以及参数: shape, test_mse, rel_l2, basis_weight, basis_bias, domain_range, a, b, c等')
    else:
        print('\n警告: 未找到最优结果数据')

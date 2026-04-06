# 2D Transnet vs CPTNN
# Elliptic interface problem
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


# ============================================================
# 界面问题辅助函数
# 区域: Omega = [0,2]^2
# 界面: Gamma = {(x,y) | (x-1)^2 + (y-1)^2 = 0.5}
# Omega_1: 圆内, Omega_2: 圆外
# 真解: u1 = (x-1)^2 + (y-1)^2            在 Omega_1
#       u2 = cos(2*pi*b*x)*cos(2*pi*b*y)   在 Omega_2
# beta_1 = 1, beta_2 = 10
# ============================================================
INTERFACE_CX = 1.0
INTERFACE_CY = 1.0
INTERFACE_R2 = 0.5
INTERFACE_R  = np.sqrt(INTERFACE_R2)
BETA_1 = 1.0
BETA_2 = 10.0


def in_omega1(xy):
    """判断点是否在 Omega_1（圆内），返回 bool 数组 (N,)"""
    dx = xy[:, 0] - INTERFACE_CX
    dy = xy[:, 1] - INTERFACE_CY
    return (dx ** 2 + dy ** 2) < INTERFACE_R2


def u_true_omega1(xy, a=1.0):
    """Omega_1 内真解: (x-1)^2 + (y-1)^2, 返回 (N,1)（参数 a 保留但不使用）"""
    x, y = xy[:, [0]], xy[:, [1]]
    return (x - 1.0) ** 2 + (y - 1.0) ** 2


def u_true_omega2(xy, b=1.0):
    """Omega_2 内真解: cos(2*pi*b*x)*cos(2*pi*b*y), 返回 (N,1)"""
    x, y = xy[:, [0]], xy[:, [1]]
    return np.cos(2 * np.pi * b * x) * np.cos(2 * np.pi * b * y)


def u_true_full(xy, a=1.0, b=1.0):
    """全域真解，返回 (N,1)"""
    mask1 = in_omega1(xy)
    u = np.where(mask1[:, None], u_true_omega1(xy, a=a), u_true_omega2(xy, b=b))
    return u


def f_omega1(xy, a=1.0):
    """
    u1 = (x-1)^2 + (y-1)^2
    Delta u1 = 4
    -div(beta1 * grad u1) = -beta1 * 4 = -4 * BETA_1
    （参数 a 保留但不使用）
    """
    return np.full((xy.shape[0], 1), -4.0 * BETA_1)


def f_omega2(xy, b=1.0):
    """
    -div(beta2*grad u2) = 2*beta2*(2*pi*b)^2 * cos(2*pi*b*x)*cos(2*pi*b*y)
    """
    x, y = xy[:, [0]], xy[:, [1]]
    coef = 2.0 * BETA_2 * (2 * np.pi * b) ** 2
    return coef * np.cos(2 * np.pi * b * x) * np.cos(2 * np.pi * b * y)


def g_boundary(xy, b=1.0):
    """外边界值 g = cos(2*pi*b*x)*cos(2*pi*b*y)（外边界全在 Omega_2 上），返回 (N,1)"""
    x, y = xy[:, [0]], xy[:, [1]]
    return np.cos(2 * np.pi * b * x) * np.cos(2 * np.pi * b * y)


def h1_interface(xy, a=1.0, b=1.0):
    """
    跳跃条件1: [u] = u1 - u2
             = (x-1)^2 + (y-1)^2 - cos(2*pi*b*x)*cos(2*pi*b*y)
    返回 (N,1)（参数 a 保留但不使用）
    """
    x, y = xy[:, [0]], xy[:, [1]]
    return ((x - 1.0) ** 2 + (y - 1.0) ** 2
            - np.cos(2 * np.pi * b * x) * np.cos(2 * np.pi * b * y))


def h2_interface(xy, nx, ny, a=1.0, b=1.0):
    """
    跳跃条件2: [beta grad u . n] = beta1*(grad u1 . n) - beta2*(grad u2 . n)
    grad u1 = (2*(x-1), 2*(y-1))
    grad u2 = (-2*pi*b*sin(2*pi*b*x)*cos(2*pi*b*y), -2*pi*b*cos(2*pi*b*x)*sin(2*pi*b*y))
    n 从 Omega1 指向 Omega2（单位外法向量）
    返回 (N,1)（参数 a 保留但不使用）
    """
    x, y = xy[:, 0], xy[:, 1]
    cb = 2 * np.pi * b
    # beta1 * grad u1 . n = BETA_1 * (2*(x-1)*nx + 2*(y-1)*ny)
    gu1n = BETA_1 * (2.0 * (x - 1.0) * nx + 2.0 * (y - 1.0) * ny)
    # beta2 * grad u2 . n
    gu2n = BETA_2 * cb * (-np.sin(cb * x) * np.cos(cb * y) * nx - np.cos(cb * x) * np.sin(cb * y) * ny)
    return (gu1n - gu2n)[:, None]


def sample_interface_points(N_gamma):
    """
    在圆 (x-1)^2+(y-1)^2=0.5 上均匀采样 N_gamma 个点
    返回: xy (N_gamma,2), nx (N_gamma,), ny (N_gamma,)  单位外法向量
    """
    theta = np.linspace(0, 2 * np.pi, N_gamma, endpoint=False)
    x = INTERFACE_CX + INTERFACE_R * np.cos(theta)
    y = INTERFACE_CY + INTERFACE_R * np.sin(theta)
    # 外法向量（从圆心指向外）
    nx = np.cos(theta)
    ny = np.sin(theta)
    xy = np.stack([x, y], axis=1)
    return xy, nx, ny


def sample_domain_points(x_min=0.0, x_max=2.0, n_x=100, n_y=100):
    """
    在 Omega1（圆内）和 Omega2（圆外）各采样若干点（等距网格采样）
    返回: xy1 (??,2), xy2 (??,2)
    """
    # 生成等距网格
    x_1d = np.linspace(x_min, x_max, n_x)
    y_1d = np.linspace(x_min, x_max, n_y)
    x_2d, y_2d = np.meshgrid(x_1d, y_1d)
    xy_all = np.stack([x_2d.flatten(), y_2d.flatten()], axis=1)
    
    # 按区域分类
    mask1 = in_omega1(xy_all)
    xy1 = xy_all[mask1]
    xy2 = xy_all[~mask1]
    
    return xy1, xy2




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

def run_interface_problem():
    x_min, x_max = 0.0, 2.0

    # 真解频率参数
    a_freq = 1.0     # Omega_1 真解为 (x-1)^2+(y-1)^2，不使用 a，保留兼容
    b_freq = 8.0     # Omega_2 内真解频率参数 b

    # 采样点数
    n_x = 100        # 域内采样：x方向网格数
    n_y = 100        # 域内采样：y方向网格数
    n_bd = 100       # 边界采样：每条边的网格数
    n_gamma = 300    # 界面采样点数
    n_test = 200     # 测试点每个方向的网格数

    # 基函数参数
    basis_num_per_group = 5
    # shape_range = np.arange(2, 11, 2)

    shape_range1 = np.arange(2, 11, 2)
    shape_range2 = np.arange(2, 31, 2)


    radius = 1.5
    # use_trig = True  # 切换正弦余弦耦合：True 启用 CPTNN，False 使用原始 TransNet
    use_trig = False

    m_groups_per_dim = 100  # 每个方向的频率数
    j1_vals = np.linspace(-10, 10, m_groups_per_dim)  # x 方向的频率
    j2_vals = np.linspace(-10, 10, m_groups_per_dim)  # y 方向的频率
    j_list = [(j1, j2) for j1 in j1_vals for j2 in j2_vals]
    total_m_groups_trig = len(j_list)  # 总组数，等于频率对的个数
    total_basis_num_trig = basis_num_per_group * total_m_groups_trig

    if use_trig:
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

    col_num = total_basis_num + 1

    # loss 各项权重
    lam_pde1 = 1.0
    lam_pde2 = 1.0
    lam_bd = 10.0
    lam_h1 = 10.0
    lam_h2 = 10.0

    print('Sampling...')
    xy1, xy2 = sample_domain_points(x_min, x_max, n_x=n_x, n_y=n_y)
    xy_gamma, nx_gamma, ny_gamma = sample_interface_points(n_gamma)

    # 边界点采样：在标准域[-1,1]^2边界采样，然后映射到实际域
    domain_range = np.array([[x_min, x_max], [x_min, x_max]])
    xy_bd_standard = sample_nd_mesh_bd(mesh_vec=[n_bd, n_bd])
    xy_bd = shift2range(xy_bd_standard, domain_range)
    
    xy_test = sample_mesh_2d(n_test, n_test, x_min, x_max, x_min, x_max)

    target_pde1 = f_omega1(xy1, a=a_freq)
    target_pde2 = f_omega2(xy2, b=b_freq)
    target_h1 = h1_interface(xy_gamma, a=a_freq, b=b_freq)
    target_h2 = h2_interface(xy_gamma, nx_gamma, ny_gamma, a=a_freq, b=b_freq)
    target_bd = g_boundary(xy_bd, b=b_freq)
    target_test = u_true_full(xy_test, a=a_freq, b=b_freq)

    print(f'Omega1={xy1.shape[0]}, Omega2={xy2.shape[0]}, Gamma={xy_gamma.shape[0]}, BD={xy_bd.shape[0]}, Test={xy_test.shape[0]}')
    print(f'use_trig={use_trig}, basis_num_per_group={basis_num_per_group}, m_groups={m_groups}, total_basis={total_basis_num}')

    all_results = []
    best_rel_l2 = float('inf')
    best_shape1 = None
    best_shape2 = None
    best_coef1 = None
    best_coef2 = None
    best_fitted = None

    for shape1 in shape_range1:
        for shape2 in shape_range2:
            basis1 = TransNet(x_dim=2, basis_num=basis_num, m_groups=m_groups, frequencies=frequencies, use_trig=use_trig)
            basis1.init_pde_basis(shape=shape1, radius=radius)
            basis1.set_eval_range(np.array([[x_min, x_max], [x_min, x_max]]))

            basis2 = TransNet(x_dim=2, basis_num=basis_num, m_groups=m_groups, frequencies=frequencies, use_trig=use_trig)
            basis2.init_pde_basis(shape=shape2, radius=radius)
            basis2.set_eval_range(np.array([[x_min, x_max], [x_min, x_max]]))

            ev1 = basis1.eval_basis(xy1, eval_list=['u00', 'u11'])
            L1 = -BETA_1 * (ev1['u00'] + ev1['u11'])
            del ev1

            ev2 = basis2.eval_basis(xy2, eval_list=['u00', 'u11'])
            L2 = -BETA_2 * (ev2['u00'] + ev2['u11'])
            del ev2

            phi2_bd = basis2.eval_basis(xy_bd, eval_list=['u'])['u']
            phi1_gamma = basis1.eval_basis(xy_gamma, eval_list=['u'])['u']
            phi2_gamma = basis2.eval_basis(xy_gamma, eval_list=['u'])['u']

            ev1g = basis1.eval_basis(xy_gamma, eval_list=['u0', 'u1'])
            ev2g = basis2.eval_basis(xy_gamma, eval_list=['u0', 'u1'])
            flux1 = ev1g['u0'] * nx_gamma[:, None] + ev1g['u1'] * ny_gamma[:, None]
            flux2 = ev2g['u0'] * nx_gamma[:, None] + ev2g['u1'] * ny_gamma[:, None]
            del ev1g, ev2g

            z21 = np.zeros((xy1.shape[0], col_num))
            z12 = np.zeros((xy2.shape[0], col_num))
            z1b = np.zeros((xy_bd.shape[0], col_num))

            feature_all = np.concatenate([
                np.sqrt(lam_pde1) * np.concatenate([L1, z21], axis=1),
                np.sqrt(lam_pde2) * np.concatenate([z12, L2], axis=1),
                np.sqrt(lam_bd) * np.concatenate([z1b, phi2_bd], axis=1),
                np.sqrt(lam_h1) * np.concatenate([phi1_gamma, -phi2_gamma], axis=1),
                np.sqrt(lam_h2) * np.concatenate([BETA_1 * flux1, -BETA_2 * flux2], axis=1),
            ], axis=0)

            target_all = np.concatenate([
                np.sqrt(lam_pde1) * target_pde1,
                np.sqrt(lam_pde2) * target_pde2,
                np.sqrt(lam_bd) * target_bd,
                np.sqrt(lam_h1) * target_h1,
                np.sqrt(lam_h2) * target_h2,
            ], axis=0)

            t1 = time.time()
            coef_all, _, _, _ = np.linalg.lstsq(feature_all, target_all, rcond=None)
            solve_time = time.time() - t1

            coef1 = coef_all[:col_num]
            coef2 = coef_all[col_num:]

            mask1 = in_omega1(xy_test)
            fitted_test = np.zeros((xy_test.shape[0], 1))
            if mask1.any():
                fitted_test[mask1] = predict_in_batches(basis1, coef1, xy_test[mask1])
            if (~mask1).any():
                fitted_test[~mask1] = predict_in_batches(basis2, coef2, xy_test[~mask1])

            err = fitted_test - target_test
            test_mse = np.mean(err ** 2)
            rel_l2 = np.linalg.norm(err) / np.linalg.norm(target_test)

            print(f'shape1={shape1:2d}, shape2={shape2:2d}, time={solve_time:.4f}s, test_mse={test_mse:.6e}, rel_l2={rel_l2:.6e}')
            all_results.append({'shape1': shape1, 'shape2': shape2, 'test_mse': test_mse, 'rel_l2': rel_l2, 'time': solve_time})

            if rel_l2 < best_rel_l2:
                best_rel_l2 = rel_l2
                best_shape1 = shape1
                best_shape2 = shape2
                best_coef1 = coef1.copy()
                best_coef2 = coef2.copy()
                best_fitted = fitted_test.copy()

            del basis1, basis2, feature_all, target_all, coef_all, coef1, coef2
            gc.collect()

    print('\n' + '=' * 60)
    print(f'best shape1={best_shape1}, best shape2={best_shape2}, best rel_l2={best_rel_l2:.6e}')

    csv_filename = 'results_cptnn_interface2d.csv' if use_trig else 'results_tnn_interface2d.csv'
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['shape1', 'shape2', 'test_mse', 'rel_l2', 'time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f'results saved: {csv_filename}')

    if best_coef1 is not None:
        npz_name = 'best_cptnn_interface2d.npz' if use_trig else 'best_tnn_interface2d.npz'
        pointwise_error = best_fitted - target_test
        abs_error = np.abs(pointwise_error)
        
        save_dict = {
            'coef1': best_coef1,
            'coef2': best_coef2,
            'fitted_test': best_fitted,
            'target_test': target_test,
            'x_test': xy_test,
            'pointwise_error': pointwise_error,
            'abs_error': abs_error,
            'best_shape1': best_shape1,
            'best_shape2': best_shape2,
            'best_rel_l2': best_rel_l2,
            'use_trig': use_trig,
            'basis_num': basis_num,
            'm_groups': m_groups,
            'frequencies': np.array(frequencies, dtype=np.float64) if frequencies is not None else None,
            'domain_range': np.array([[x_min, x_max], [x_min, x_max]])
        }
        np.savez_compressed(npz_name, **save_dict)
        print(f'best data saved: {npz_name}')


if __name__ == "__main__":
    run_interface_problem()


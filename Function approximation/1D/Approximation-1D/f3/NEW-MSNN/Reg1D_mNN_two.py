# Xuyang Gao 2026.3.23

import tensorflow as tf
import numpy as np
import time
import csv
from RegNN_basic import PhysicsInformedNN
from scipy.io import savemat

# GPU configuration
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f'GPU available: {len(gpus)} GPU(s) detected')
    print(f'Using GPU: {gpus[0].name}')
    # Explicitly set GPU as default device
    tf.config.set_visible_devices(gpus[0], 'GPU')
else:
    print('No GPU detected, using CPU')

np.random.seed(234)
tf.random.set_seed(234)

N_eval = 8000
layers = [1, 20, 20, 20, 1]
layers2 = [1, 30, 30, 30, 1]
kappa = 1


def exact_y(x_np):
    """分段函数。输入: 1D numpy array，输出: 1D numpy array"""
    y = np.zeros_like(x_np)
    mask1 = (x_np >= -1) & (x_np < 0)
    mask2 = (x_np >= 0) & (x_np <= 1)
    y[mask1] = np.sin(x_np[mask1]) + np.sin(3 * x_np[mask1])
    y[mask2] = np.sin(23 * x_np[mask2]) + np.sin(137 * x_np[mask2]) + np.sin(203 * x_np[mask2])
    return y


# ===================== training data =====================
t = np.linspace(-1, 1, 1501)
x_train_all = exact_y(t)

x_train_left_mask = t < 0
x_train_right_mask = t >= 0

t_train_left = tf.cast(t[x_train_left_mask][:, None], dtype=tf.float64)
t_train_right = tf.cast(t[x_train_right_mask][:, None], dtype=tf.float64)
x_train_left = tf.cast(x_train_all[x_train_left_mask][:, None], dtype=tf.float64)
x_train_right = tf.cast(x_train_all[x_train_right_mask][:, None], dtype=tf.float64)

# Domain bounds（分段各自的域）
lt_left = t[x_train_left_mask].min()
ut_left = t[x_train_left_mask].max()
lt_right = t[x_train_right_mask].min()
ut_right = t[x_train_right_mask].max()

# ===================== testing data =====================
t_eval = np.linspace(-1, 1, N_eval)
x_eval = exact_y(t_eval)  # 1D numpy array

t_eval_left_mask = t_eval < 0
t_eval_right_mask = t_eval >= 0
t_eval_left_indices = np.where(t_eval_left_mask)[0]
t_eval_right_indices = np.where(t_eval_right_mask)[0]

t_eval_left = tf.cast(t_eval[t_eval_left_mask][:, None], dtype=tf.float64)
t_eval_right = tf.cast(t_eval[t_eval_right_mask][:, None], dtype=tf.float64)

'''
First stage of training
'''
# acts = 0 indicates selecting tanh as the activation function
model_left = PhysicsInformedNN(t_train_left, x_train_left, layers, kappa, lt_left, ut_left, acts=0)
model_right = PhysicsInformedNN(t_train_right, x_train_right, layers, kappa, lt_right, ut_right, acts=0)

total_start_time = time.time()
stage1_start_time = time.time()
model_left.train(3000, 1)
model_left.train(10000, 2)
model_right.train(3000, 1)
model_right.train(10000, 2)
stage1_time = time.time() - stage1_start_time

# 全域拼接预测
x_pred = np.zeros_like(t_eval)
x_pred[t_eval_left_indices] = model_left.predict(t_eval_left).numpy().squeeze()
x_pred[t_eval_right_indices] = model_right.predict(t_eval_right).numpy().squeeze()

'''
Second stage of training
'''
# calculate the residue for the second stage
x_train2_left = x_train_left - model_left.predict(t_train_left)
x_train2_right = x_train_right - model_right.predict(t_train_right)

# get the scale factor approximately by finding the number of zeros of the residues
idxZero_left = np.where(x_train2_left[0:-1, 0] * x_train2_left[1:, 0] < 0)[0]
idxZero_right = np.where(x_train2_right[0:-1, 0] * x_train2_right[1:, 0] < 0)[0]
kappa2_left = 3 * idxZero_left.shape[0]
kappa2_right = 3 * idxZero_right.shape[0]

model2_left = PhysicsInformedNN(t_train_left, x_train2_left, layers, kappa2_left, lt_left, ut_left, acts=1)
model2_right = PhysicsInformedNN(t_train_right, x_train2_right, layers, kappa2_right, lt_right, ut_right, acts=1)
stage2_start_time = time.time()
model2_left.train(5000, 1)
model2_left.train(20000, 2)
model2_right.train(5000, 1)
model2_right.train(20000, 2)
stage2_time = time.time() - stage2_start_time

x_p = np.zeros_like(t_eval)
x_p[t_eval_left_indices] = (model_left.predict(t_eval_left) + model2_left.predict(t_eval_left)).numpy().squeeze()
x_p[t_eval_right_indices] = (model_right.predict(t_eval_right) + model2_right.predict(t_eval_right)).numpy().squeeze()

'''
Third stage of training
'''
# increase the data points for the third stage (assuming it is available)
t2 = np.linspace(-1, 1, 4801)
x_train_all2 = exact_y(t2)

t3_left_mask = t2 < 0
t3_right_mask = t2 >= 0
t_train2_left = tf.cast(t2[t3_left_mask][:, None], dtype=tf.float64)
t_train2_right = tf.cast(t2[t3_right_mask][:, None], dtype=tf.float64)
lt2_left = t2[t3_left_mask].min()
ut2_left = t2[t3_left_mask].max()
lt2_right = t2[t3_right_mask].min()
ut2_right = t2[t3_right_mask].max()

# calculate the residue for the third stage
x_train3_left = tf.cast(x_train_all2[t3_left_mask][:, None], dtype=tf.float64) - model_left.predict(t_train2_left) - model2_left.predict(t_train2_left)
x_train3_right = tf.cast(x_train_all2[t3_right_mask][:, None], dtype=tf.float64) - model_right.predict(t_train2_right) - model2_right.predict(t_train2_right)

# get the scale factor approximately by finding the number of zeros of the residues
idxZero3_left = np.where(x_train3_left[0:-1, 0] * x_train3_left[1:, 0] < 0)[0]
idxZero3_right = np.where(x_train3_right[0:-1, 0] * x_train3_right[1:, 0] < 0)[0]
kappa3_left = 3 * idxZero3_left.shape[0]
kappa3_right = 3 * idxZero3_right.shape[0]

model3_left = PhysicsInformedNN(t_train2_left, x_train3_left, layers2, kappa3_left, lt2_left, ut2_left, acts=1)
model3_right = PhysicsInformedNN(t_train2_right, x_train3_right, layers2, kappa3_right, lt2_right, ut2_right, acts=1)
stage3_start_time = time.time()
model3_left.train(5000, 1)
model3_left.train(30000, 2)
model3_right.train(5000, 1)
model3_right.train(30000, 2)
stage3_time = time.time() - stage3_start_time

x_p2 = np.zeros_like(t_eval)
x_p2[t_eval_left_indices] = (model_left.predict(t_eval_left) + model2_left.predict(t_eval_left) + model3_left.predict(t_eval_left)).numpy().squeeze()
x_p2[t_eval_right_indices] = (model_right.predict(t_eval_right) + model2_right.predict(t_eval_right) + model3_right.predict(t_eval_right)).numpy().squeeze()

'''
Forth stage of training
'''
# calculate the residue for the forth stage
x_train4_left = tf.cast(x_train_all2[t3_left_mask][:, None], dtype=tf.float64) - model_left.predict(t_train2_left) - model2_left.predict(t_train2_left) - model3_left.predict(t_train2_left)
x_train4_right = tf.cast(x_train_all2[t3_right_mask][:, None], dtype=tf.float64) - model_right.predict(t_train2_right) - model2_right.predict(t_train2_right) - model3_right.predict(t_train2_right)

# get the scale factor approximately by finding the number of zeros of the residues
idxZero4_left = np.where(x_train4_left[0:-1, 0] * x_train4_left[1:, 0] < 0)[0]
idxZero4_right = np.where(x_train4_right[0:-1, 0] * x_train4_right[1:, 0] < 0)[0]
kappa4_left = 3 * idxZero4_left.shape[0]
kappa4_right = 3 * idxZero4_right.shape[0]

model4_left = PhysicsInformedNN(t_train2_left, x_train4_left, layers2, kappa4_left, lt2_left, ut2_left, acts=1)
model4_right = PhysicsInformedNN(t_train2_right, x_train4_right, layers2, kappa4_right, lt2_right, ut2_right, acts=1)
stage4_start_time = time.time()
model4_left.train(5000, 1)
model4_left.train(40000, 2)
model4_right.train(5000, 1)
model4_right.train(40000, 2)
stage4_time = time.time() - stage4_start_time

x_p3 = np.zeros_like(t_eval)
x_p3[t_eval_left_indices] = (model_left.predict(t_eval_left) + model2_left.predict(t_eval_left) + model3_left.predict(t_eval_left) + model4_left.predict(t_eval_left)).numpy().squeeze()
x_p3[t_eval_right_indices] = (model_right.predict(t_eval_right) + model2_right.predict(t_eval_right) + model3_right.predict(t_eval_right) + model4_right.predict(t_eval_right)).numpy().squeeze()

total_time = time.time() - total_start_time


#%%
# combine the loss of all four stages of training
loss = np.array(model_left.loss + model2_left.loss + model3_left.loss + model4_left.loss +
                model_right.loss + model2_right.loss + model3_right.loss + model4_right.loss)

error_x = np.linalg.norm(x_eval - x_pred, 2) / np.linalg.norm(x_eval, 2)
print('Error u: %e' % (error_x))

error_x2 = np.linalg.norm(x_eval - x_p, 2) / np.linalg.norm(x_eval, 2)
print('Error u: %e' % (error_x2))

error_x3 = np.linalg.norm(x_eval - x_p2, 2) / np.linalg.norm(x_eval, 2)
print('Error u: %e' % (error_x3))

error_x4 = np.linalg.norm(x_eval - x_p3, 2) / np.linalg.norm(x_eval, 2)
print('Error u: %e' % (error_x4))

# Print training times (in minutes)
print('\n' + '='*50)
print('Training Time Summary (in minutes):')
print('='*50)
print(f'Stage 1 training time: {stage1_time/60:.2f} min')
print(f'Stage 2 training time: {stage2_time/60:.2f} min')
print(f'Stage 3 training time: {stage3_time/60:.2f} min')
print(f'Stage 4 training time: {stage4_time/60:.2f} min')
print(f'Total training time (4 stages): {total_time/60:.2f} min')
print('='*50 + '\n')

# Write results to CSV file
csv_filename = 'MultistageNN_results.csv'
results_list = [
    ['Stage', 'Test_Error', 'Training_Time_seconds'],
    ['Stage_1', error_x, stage1_time],
    ['Stage_2', error_x2, stage2_time],
    ['Stage_3', error_x3, stage3_time],
    ['Stage_4', error_x4, stage4_time],
    ['Total', error_x4, total_time]
]

with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerows(results_list)

print(f'Results saved to {csv_filename}')

mdic = {"t": t_eval[:, None], "x_g": x_eval[:, None],
        "x0": x_pred[:, None], "x1": x_p[:, None],
        "x2": x_p2[:, None], "x3": x_p3[:, None],
        'loss': loss}
FileName = 'Reg_mNN_1D_64bit.mat'
savemat(FileName, mdic)


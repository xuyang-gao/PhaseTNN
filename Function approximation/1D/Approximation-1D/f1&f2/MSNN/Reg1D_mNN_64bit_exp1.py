# Xuyang Gao  2026.4.5

import tensorflow as tf
import numpy as np
# import matplotlib.pyplot as plt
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


def fun_test(t):
    # customize the function by the user
    # x = tf.math.log(t+2) * tf.cos(2*t + t**3)   # example 1
    x = tf.sin(2*t+1) + 0.2*tf.exp(1.3*t)  # example 2
    # x = (1 - 0.5 * t**2) * tf.cos(30 * (t + 0.5 * t ** 3))
    # x = t * tf.sin(100 * t)
    return x




t = np.linspace(-1.02, 1.02, 1501)[:, None]
t_train = tf.cast(t, dtype=tf.float64)
x_train = fun_test(t_train)

# Domain bounds
lt = t.min(0)
ut = t.max(0)

t_eval = np.linspace(-1, 1, N_eval)[:, None]
t_eval = tf.cast(t_eval, dtype=tf.float64)
x_eval = fun_test(t_eval)

'''
First stage of training
'''
# acts = 0 indicates selecting tanh as the activation function
model = PhysicsInformedNN(t_train, x_train, layers, kappa, lt, ut, acts=0)
# start the first stage training
total_start_time = time.time()
stage1_start_time = time.time()
model.train(3000, 1)     # mode 1 use Adam
model.train(10000, 2)    # mode 2 use L-bfgs
stage1_time = time.time() - stage1_start_time
x_pred = model.predict(t_eval)

'''
Second stage of training
'''
# calculate the residue for the second stage
x_train2 = x_train - model.predict(t_train)
# get the scale factor approximately by finding the number of zeros of the residues)
# (more official way is to use the fourier transform and get dominant frequency)
idxZero = np.where(x_train2[0:-1, 0] * x_train2[1:, 0] < 0)[0]
NumZero = idxZero.shape[0]
kappa2 = 3*NumZero

# (acts = 1 indicates selecting sin as the activation function)
model2 = PhysicsInformedNN(t_train, x_train2, layers, kappa2, lt, ut, acts=1)
# start the second stage training
stage2_start_time = time.time()
model2.train(5000, 1)    # mode 1 use Adam
model2.train(20000, 2)   # mode 2 use L-bfgs
stage2_time = time.time() - stage2_start_time
x_pred2 = model2.predict(t_eval)
# combining the result from first and second stage
x_p = x_pred + x_pred2

'''
Third stage of training
'''
# increase the data points for the third stage (assuming it is available)
t2 = np.linspace(-1.02, 1.02, 4801)[:, None]
t_train2 = tf.cast(t2, dtype=tf.float64)
x_train = fun_test(t_train2)
# calculate the residue for the third stage
x_train3 = x_train - model.predict(t_train2) - model2.predict(t_train2)
# get the scale factor approximately by finding the number of zeros of the residues)
idxZero = np.where(x_train3[0:-1, 0] * x_train3[1:, 0] < 0)[0]
NumZero2 = idxZero.shape[0]
kappa3 = 3*NumZero2

# (acts = 1 indicates selecting sin as the activation function)
model3 = PhysicsInformedNN(t_train2, x_train3, layers2, kappa3, lt, ut, acts=1)
# start the third stage training
stage3_start_time = time.time()
model3.train(5000, 1)      # mode 1 use Adam
model3.train(30000, 2)     # mode 2 use L-bfgs
stage3_time = time.time() - stage3_start_time
x_pred3 = model3.predict(t_eval)
# combining the result from first, second and third stages
x_p2 = x_pred + x_pred2 + x_pred3


'''
Forth stage of training
'''
# calculate the residue for the forth stage
x_train4 = x_train - model.predict(t_train2) - model2.predict(t_train2) - model3.predict(t_train2)
# get the scale factor approximately by finding the number of zeros of the residues)
idxZero = np.where(x_train4[0:-1, 0] * x_train4[1:, 0] < 0)[0]
NumZero3 = idxZero.shape[0]
kappa4 = 3*NumZero3

# (acts = 1 indicates selecting sin as the activation function)
model4 = PhysicsInformedNN(t_train2, x_train4, layers2, kappa4, lt, ut, acts=1)
# start the forth stage training
stage4_start_time = time.time()
model4.train(5000, 1)
model4.train(40000, 2)
stage4_time = time.time() - stage4_start_time
x_pred4 = model4.predict(t_eval)
# combining the result from all stages
x_p3 = x_pred + x_pred2 + x_pred3 + x_pred4

# Calculate total training time
total_time = time.time() - total_start_time


#%%
# combine the loss of all four stages of training
loss = np.array(model.loss + model2.loss + model3.loss + model4.loss)

residue = x_train4 - model4.predict(t_train2)

error_x = np.linalg.norm(x_eval-x_pred, 2)/np.linalg.norm(x_eval, 2)
print('Error u: %e' % (error_x))

error_x2 = np.linalg.norm(x_eval-x_p, 2)/np.linalg.norm(x_eval, 2)
print('Error u: %e' % (error_x2))

error_x3 = np.linalg.norm(x_eval-x_p2, 2)/np.linalg.norm(x_eval, 2)
print('Error u: %e' % (error_x3))

error_x4 = np.linalg.norm(x_eval-x_p3, 2)/np.linalg.norm(x_eval, 2)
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

mdic = {"t": t_eval.numpy(), "x_g": x_eval.numpy(), "x0": x_pred.numpy(),
        "x1": x_pred2.numpy(), "x2": x_pred3.numpy(), 'x3': x_pred4.numpy(),
        "err": residue.numpy(), 'loss': loss}
FileName = 'Reg_mNN_1D_64bit.mat'
savemat(FileName, mdic)


# ######################################################################
# ############################# Plotting ###############################
# ######################################################################
#
# xmin = x_eval.numpy().min()
# xmax = x_eval.numpy().max()
#
# fig = plt.figure(figsize=[10, 16], dpi=100)
#
# ax = plt.subplot(411)
# ax.plot(t_eval, x_eval, 'b-', linewidth = 2, label = 'Exact')
# ax.plot(t_eval, x_p, 'r--', linewidth = 2, label = 'Prediction')
# ax.set_ylabel('$x$', fontsize=15, rotation = 0)
# ax.set_title('Function', fontsize=10)
# ax.set_xlim([-1.05, 1.05])
# ax.set_ylim([xmin,xmax])
#
#
# ax1 = plt.subplot(412)
# ax1.plot(t_train, x_train2, 'b.', linewidth=2, label='Exact')
# ax1.plot(t_eval, x_pred2, 'r--', linewidth=2, label='Prediction')
# ax1.set_ylabel('$x$', fontsize=15, rotation=0)
# ax1.set_title('Residue order 1', fontsize=10)
# ax1.set_xlim([-1.05, 1.05])
#
#
# ax2 = plt.subplot(413)
# ax2.plot(t_train2, x_train3, 'b-', linewidth=2, label='Exact')
# ax2.plot(t_eval, x_pred3, 'r--', linewidth=2, label='Prediction')
# # ax2.plot(t_train, tf.zeros(t_train.shape[0]), 'kx', linewidth = 1, label = 'Exact')
# ax2.set_ylabel('$x$', fontsize = 15, rotation = 0)
# ax2.set_title('Residue order 2', fontsize = 10)
# ax2.set_xlim([-1.05, 1.05])
#
#
# ax3 = plt.subplot(414)
# ax3.plot(t_train2, x_train4, 'b-', linewidth = 2, label = 'Prediction')
# ax3.plot(t_eval, x_pred4, 'r--', linewidth=2, label='Prediction')
# ax3.set_xlabel('$t$', fontsize = 15)
# ax3.set_ylabel('$x$', fontsize = 15, rotation = 0)
# ax3.set_title('Residue order 3', fontsize = 10)
# ax3.set_xlim([-1.05, 1.05])
#
# plt.show()

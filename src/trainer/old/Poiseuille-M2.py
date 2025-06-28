import sys
import os
import numpy as np
import pandas as pd
import time
import tensorflow as tf
from pyDOE import lhs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import scipy.io
import random
import h5py  # for loading matlab data
import sys
import time
import glob
import json
import mat4py
import matplotlib.gridspec as gridspec
import h5py  # for loading matlab data
from datetime import datetime
from mpl_toolkits.axes_grid1 import ImageGrid
from mpl_toolkits.axes_grid1 import ImageGrid
from  matplotlib.animation import PillowWriter
import matplotlib
matplotlib.rcParams["mpl_toolkits.legacy_colorbar"] = False

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.animation as mpa

import logging
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# Setup GPU for training (use tensorflow v1.9 for CuDNNLSTM)
import tensorflow as tf

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # CPU:-1; GPU0: 1; GPU1: 0;
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
random.seed(1234)
np.random.seed(1234)
tf.set_random_seed(1234)
###############################
os.environ["KMP_WARNINGS"] = "FALSE" 
import matplotlib.tri as tri

import timeit
import seaborn as sns
from utility_Poiseuille2 import *

class neural_net(object):
    def __init__(self, inputs, layers , AF  , ExistModel= 0):
        
        self.layers = layers
        self.num_layers = len(self.layers)
        self.AF = AF
        self.model =  os.path.isfile(ExistModel)
            
        if inputs.shape[1] == 0:
            in_dim = self.layers[0]
            self.X_mean = np.zeros([1, in_dim])
            self.X_std = np.ones([1, in_dim])
        else:
            X = inputs #np.concatenate(inputs, 1)
            self.X_mean = X.mean(0, keepdims=True)
            self.X_std = X.std(0, keepdims=True)
            
        if self.model:
            self.weights , self.biases , self.gammas = self.load_NN(ExistModel)
        else:
            print(" no previous model exists!.. creating new model")
            self.weights = [] 
            self.biases = []
            self.gammas = []
        
        
        for l in range(0,self.num_layers-1):
            in_dim = self.layers[l]
            out_dim = self.layers[l+1]
            W = np.random.normal(size=[in_dim, out_dim])
            b = np.zeros([1, out_dim])
            g = np.ones([1, out_dim])
            # tensorflow variables
            if ~self.model:
                self.weights.append(tf.Variable(W, dtype=tf.float32, trainable=True))
                self.biases.append(tf.Variable(b, dtype=tf.float32, trainable=True))
                self.gammas.append(tf.Variable(g, dtype=tf.float32, trainable=True))
            
    def __call__(self ,  inputs):
                
        H = (inputs - self.X_mean)/self.X_std
#         H = (tf.concat(inputs, 1) - self.X_mean)/self.X_std
#         print('H:' , H)
    
        for l in range(0, self.num_layers-1):
            W = self.weights[l]
            b = self.biases[l]
            g = self.gammas[l]
            # weight normalization
            V = W/tf.norm(W, axis = 0, keepdims=True)
            # matrix multiplication
            H = tf.matmul(H, V)
            # add bias
            H = g*H + b
            # activation
            if l < self.num_layers-2:
                if(self.AF == 'xsig'):
                    H = H*tf.sigmoid(H)
                elif self.AF == 'hard-swish':
                    H = H * tf.nn.relu6(H+3) * 0.16666667
                else:
                    H = tf.tanh(H)

        Y = tf.split(H, num_or_size_splits=H.shape[1], axis=1)
    
        return Y
    
    def load_NN(self, modelDir):
        weights = []
        biases = []
        gammas = []

        num_layers = len(self.layers)
        with open(modelDir, 'rb') as f:
            uv_weights, uv_biases , uv_gammas = pickle.load(f)

            # Stored model must has the same # of layers
            assert num_layers == (len(uv_weights)+1)

            for num in range(0, num_layers - 1):
                W = tf.Variable(uv_weights[num], dtype=tf.float32)
                b = tf.Variable(uv_biases[num], dtype=tf.float32)
                g = tf.Variable(uv_biases[num], dtype=tf.float32)

                weights.append(W)
                biases.append(b)
                gammas.append(g)
            print(" - Load NN parameters successfully...")
        return weights, biases , gammas
    
    def initialize_NN(self):
        weights = []
        biases = []
        gammas = []

        num_layers = len(self.layers)
        if ~self.model:
            for l in range(0, num_layers - 1):
                W = self.xavier_init(size=[self.layers[l], self.layers[l + 1]])
                b = tf.Variable(tf.zeros([1, self.layers[l + 1]], dtype=tf.float32), dtype=tf.float32)
                weights.append(W)
                biases.append(b)
                gammas.append(g)
            return weights, biases , gammas
        else:
            return self.weights, self.biases , self.gammas


    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
        return tf.Variable(tf.truncated_normal([in_dim, out_dim],  stddev=xavier_stddev,  dtype=tf.float32),dtype=tf.float32)
#######################################


###########################################
class TwoD_BFS_Slip_PINN:
    # Initialize the class
    def __init__(self, data , Collo, INLET, OUTLET, WALL, INITIAL , layers  , AF , mode , starter_learning_rate = 1.0e-3 , ExistModel=0):
        
        # Count for callback function
        self.layers = layers
        self.count=0
        self.mode = mode

        self.dirname, logpath = self.make_output_dir()
        self.logger = self.get_logger(logpath)     
        self.AF = AF

        # Bounds

        # Mat. properties
        self.rho = 1.0
        self.mu = 0.02

        # Collocation point
        self.t_d = data[:, 0:1]
        self.x_d = data[:, 1:2]
        self.y_d = data[:, 2:3]
        
        self.t_f = Collo[:, 0:1]
        self.x_f = Collo[:, 1:2]
        self.y_f = Collo[:, 2:3]

        self.t_INLET = INLET[:, 0:1]
        self.x_INLET = INLET[:, 1:2]
        self.y_INLET = INLET[:, 2:3]
        self.u_INLET = INLET[:, 3:4]
        self.v_INLET = INLET[:, 4:5]
        self.p_INLET = INLET[:, 5:6]

        self.t_OUTLET = OUTLET[:, 0:1]
        self.x_OUTLET = OUTLET[:, 1:2]
        self.y_OUTLET = OUTLET[:, 2:3]
        self.u_OUTLET = OUTLET[:, 3:4]
        self.v_OUTLET = OUTLET[:, 4:5]
        self.p_OUTLET = OUTLET[:, 5:6]
        
        self.t_WALL = WALL[:, 0:1]
        self.x_WALL = WALL[:, 1:2]
        self.y_WALL = WALL[:, 2:3]
        self.u_WALL = WALL[:, 3:4]
        self.v_WALL = WALL[:, 4:5]
        self.p_WALL = WALL[:, 5:6]
        
        self.t_INITIAL = INITIAL[:, 0:1]
        self.x_INITIAL = INITIAL[:, 1:2]
        self.y_INITIAL = INITIAL[:, 2:3]
        self.u_INITIAL = INITIAL[:, 3:4]
        self.v_INITIAL = INITIAL[:, 4:5]
        self.p_INITIAL = INITIAL[:, 5:6]
        
        # Define layers

        self.loss_rec = []
        self.adaptive_constant_INITIAL_val = np.array(1.0)
        self.adaptive_constant_INLET_val = np.array(1.0)
        self.adaptive_constant_OUTLET_val = np.array(1.0)
        self.adaptive_constant_WALL_val = np.array(1.0)
        self.beta = 0.9


        # tf placeholders
        self.t_INITIAL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.x_INITIAL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.y_INITIAL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.u_INITIAL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.v_INITIAL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.p_INITIAL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        
        self.t_tf = tf.placeholder(tf.float32, shape=[None, self.t_d.shape[1]])
        self.x_tf = tf.placeholder(tf.float32, shape=[None, self.x_d.shape[1]])
        self.y_tf = tf.placeholder(tf.float32, shape=[None, self.y_d.shape[1]])

        self.t_INLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.x_INLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.y_INLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.u_INLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.v_INLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.p_INLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        
        self.t_OUTLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.x_OUTLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.y_OUTLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.u_OUTLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.v_OUTLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.p_OUTLET_tf = tf.placeholder(tf.float32, shape=(None, 1))
        
        self.t_WALL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.x_WALL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.y_WALL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.u_WALL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.v_WALL_tf = tf.placeholder(tf.float32, shape=(None, 1))
        self.p_WALL_tf = tf.placeholder(tf.float32, shape=(None, 1))

        self.t_c_tf = tf.placeholder(tf.float32, shape=[None, self.t_f.shape[1]])
        self.x_c_tf = tf.placeholder(tf.float32, shape=[None, self.x_f.shape[1]])
        self.y_c_tf = tf.placeholder(tf.float32, shape=[None, self.y_f.shape[1]])
        
        self.adaptive_constant_WALL_tf = tf.placeholder(tf.float32, shape=self.adaptive_constant_WALL_val.shape)
        self.adaptive_constant_INITIAL_tf = tf.placeholder(tf.float32, shape=self.adaptive_constant_INITIAL_val.shape)
        self.adaptive_constant_INLET_tf = tf.placeholder(tf.float32, shape=self.adaptive_constant_INLET_val.shape)
        self.adaptive_constant_OUTLET_tf = tf.placeholder(tf.float32, shape=self.adaptive_constant_OUTLET_val.shape)


        # tf graphs
        #def __init__(self, *inputs, layers , modelDir  , ExistModel= 0):
        self.net_cuvwp = neural_net(np.concatenate([self.t_d, self.x_d, self.y_d], 1), layers =self.layers , AF = self.AF , ExistModel=ExistModel)
        
        [self.u_pred, self.v_pred, self.p_pred] = self.net_cuvwp(tf.concat([self.t_tf, self.x_tf, self.y_tf] , 1))
        
        
        [self.u_WALL_pred, self.v_WALL_pred, self.p_WALL_pred] = self.net_cuvwp(tf.concat([self.t_WALL_tf,
                                                                                self.x_WALL_tf,
                                                                                self.y_WALL_tf] , 1)) #Non-slip conditions are enforced on the wall and cylinder boundaries
        
        [self.u_INLET_pred, self.v_INLET_pred, self.p_INLET_pred] = self.net_cuvwp(tf.concat([self.t_INLET_tf,
                                                                                     self.x_INLET_tf,
                                                                                     self.y_INLET_tf] , 1)) # A parabolic velocity profile is applied on the inlet
        [self.u_OUTLET_pred, self.v_OUTLET_pred,  self.p_OUTLET_pred ]= self.net_cuvwp(tf.concat([self.t_OUTLET_tf,
                                                                                       self.x_OUTLET_tf,
                                                                                       self.y_OUTLET_tf] , 1))
        
        [self.u_INITIAL_pred, self.v_INITIAL_pred,  self.p_INITIAL_pred ]= self.net_cuvwp(tf.concat([self.t_INITIAL_tf,
                                                                                       self.x_INITIAL_tf,
                                                                                       self.y_INITIAL_tf] , 1))
        # zero pressure at the outlet
        ##################################################################################################
        
        [self.f_u, self.f_v, self.f_e] = self.net_f(self.t_c_tf ,self.x_c_tf ,self.y_c_tf)
        self.loss_res = tf.reduce_mean(tf.square(self.f_u))     + tf.reduce_mean(tf.square(self.f_v))+ tf.reduce_mean(tf.square(self.f_e))
        
        ##############################################################################

#         self.loss_WALL =  tf.reduce_mean(tf.square(tf.gradients(self.p_WALL_pred, self.y_WALL_tf)[0])) + tf.reduce_mean(tf.square(self.u_WALL_pred)) + tf.reduce_mean(tf.square(self.v_WALL_pred)) 
       
        self.loss_WALL = tf.reduce_mean(tf.square(self.u_WALL_pred - self.u_WALL_tf)) + tf.reduce_mean(tf.square(self.v_WALL_pred - self.v_WALL_tf)) +  tf.reduce_mean(tf.square(self.p_WALL_pred - self.p_WALL_tf)) #+ \
#         tf.reduce_mean(tf.square(tf.gradients(self.p_WALL_pred, self.y_WALL_tf)[0])) + tf.reduce_mean(tf.square(tf.gradients(self.v_WALL_pred, self.y_WALL_tf)[0]))
        
        
#         self.loss_INLET = tf.reduce_mean(tf.square(self.u_INLET_pred - 0.2)) + tf.reduce_mean(tf.square(tf.gradients(self.p_INLET_pred, self.x_INLET_tf)[0])) + tf.reduce_mean(tf.square(self.v_INLET_pred)) 
        self.loss_INLET = tf.reduce_mean(tf.square(self.u_INLET_pred - self.u_INLET_tf)) +  tf.reduce_mean(tf.square(self.v_INLET_pred - self.v_INLET_tf)) + tf.reduce_mean(tf.square(self.p_INLET_pred - self.p_INLET_tf)) #+\
#     tf.reduce_mean(tf.square(tf.gradients(self.p_INLET_pred, self.x_INLET_tf)[0]))
        
#         self.loss_OUTLET = tf.reduce_mean(tf.square(tf.gradients(self.u_OUTLET_pred , self.x_OUTLET_tf)[0])) + tf.reduce_mean(tf.square(tf.gradients(self.v_OUTLET_pred , self.x_OUTLET_tf)[0])) + \
#         tf.reduce_mean(tf.square(self.p_OUTLET_pred))
        self.loss_OUTLET =   tf.reduce_mean(tf.square(self.p_OUTLET_pred - self.p_OUTLET_tf)) + tf.reduce_mean(tf.square(self.u_OUTLET_pred - self.u_OUTLET_tf)) +  tf.reduce_mean(tf.square(self.v_OUTLET_pred - self.v_OUTLET_tf)) #+\
#     tf.reduce_mean(tf.square(tf.gradients(self.u_OUTLET_pred , self.x_OUTLET_tf)[0])) + tf.reduce_mean(tf.square(tf.gradients(self.v_OUTLET_pred , self.x_OUTLET_tf)[0]))


        self.loss_INITIAL = tf.reduce_mean(tf.square(self.u_INITIAL_pred - self.u_INITIAL_tf)) +  tf.reduce_mean(tf.square(self.v_INITIAL_pred - self.v_INITIAL_tf)) +  tf.reduce_mean(tf.square(self.p_INITIAL_pred - self.p_INITIAL_tf))

        #self.INLET_pred + self.OUTLET_pred  + 
        self.loss_WALL = self.adaptive_constant_WALL_tf * self.loss_WALL 
        self.loss_INITIAL = self.adaptive_constant_INITIAL_tf * self.loss_INITIAL        
        self.loss_INLET = self.adaptive_constant_INLET_tf * self.loss_INLET        
        self.loss_OUTLET = self.adaptive_constant_OUTLET_tf * self.loss_OUTLET        

        self.loss = self.loss_res + self.loss_WALL + self.loss_INLET + self.loss_OUTLET + self.loss_INITIAL

        # Optimizer for solution
        self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss,
                                                                var_list=self.net_cuvwp.weights + \
                                                                self.net_cuvwp.biases + self.net_cuvwp.gammas,
                                                                method='L-BFGS-B',
                                                                options={'maxiter': 1000000,
                                                                         'maxfun': 1000000,
                                                                         'maxcor': 50,
                                                                         'maxls': 50,
                                                                         'ftol': 1*np.finfo(float).eps})

        self.global_step = tf.Variable(0, trainable=False)
        self.learning_rate = tf.train.exponential_decay(starter_learning_rate, self.global_step, 5000, 0.96, staircase=False)
        
        self.optimizer_Adam = tf.train.AdamOptimizer(learning_rate = self.learning_rate)
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss , global_step=self.global_step , var_list=self.net_cuvwp.weights + \
                                                          self.net_cuvwp.biases + self.net_cuvwp.gammas)

 
        
        # DEFINING LISTS AND DICTIONARIES FOR TRACKING LOSSES AND SPECIFIC TENSORS
        self.loss_tensor_list = [self.loss,  self.loss_OUTLET,  self.loss_INLET , self.loss_WALL, self.loss_res] 
        self.loss_list = ["Total_loss", "loss_OUTLET" , "loss_INLET", "loss_WALL" , "loss_res"]
        self.epoch_loss = dict.fromkeys(self.loss_list, 0)
        self.loss_history = dict((loss, []) for loss in self.loss_list)
#         # Logger
        self.loss_res_log = []
        self.loss_WALL_log = []
        self.loss_INITIAL_log = []
        self.loss_INLET_log = []
        self.loss_OUTLET_log = []
        self.saver = tf.train.Saver()

#         # Generate dicts for gradients storage
        self.dict_gradients_res_layers = self.generate_grad_dict()
        self.dict_gradients_WALL_layers = self.generate_grad_dict()
        self.dict_gradients_INITIAL_layers = self.generate_grad_dict()
        self.dict_gradients_INLET_layers = self.generate_grad_dict()
        self.dict_gradients_OUTLET_layers = self.generate_grad_dict()

#         # Gradients Storage
        self.grad_res = []
        self.grad_WALL = []
        self.grad_INITIAL = []
        self.grad_INLET = []
        self.grad_OUTLET = []

        for i in range(len(self.layers) - 1):
            self.grad_res.append(tf.gradients(self.loss_res, self.net_cuvwp.weights[i])[0])
            self.grad_WALL.append(tf.gradients(self.loss_WALL, self.net_cuvwp.weights[i])[0])
            self.grad_INITIAL.append(tf.gradients(self.loss_INITIAL, self.net_cuvwp.weights[i])[0])
            self.grad_INLET.append(tf.gradients(self.loss_INLET, self.net_cuvwp.weights[i])[0])
            self.grad_OUTLET.append(tf.gradients(self.loss_OUTLET, self.net_cuvwp.weights[i])[0])

        self.adpative_constant_WALL_list = []
        self.adpative_constant_WALL_log = []
        
        self.adpative_constant_INITIAL_list = []
        self.adpative_constant_INITIAL_log = []  

        self.adpative_constant_INLET_list = []
        self.adpative_constant_INLET_log = []  
        
        self.adpative_constant_OUTLET_list = []
        self.adpative_constant_OUTLET_log = []  
        
        
        for i in range(len(self.layers) - 1):
            self.adpative_constant_WALL_list.append(tf.reduce_max(tf.abs(self.grad_res[i])) / tf.reduce_mean(tf.abs(self.grad_WALL[i])))
            self.adpative_constant_INITIAL_list.append(tf.reduce_max(tf.abs(self.grad_res[i])) / tf.reduce_mean(tf.abs(self.grad_INITIAL[i])))
            self.adpative_constant_INLET_list.append(tf.reduce_max(tf.abs(self.grad_res[i])) / tf.reduce_mean(tf.abs(self.grad_INLET[i])))
            self.adpative_constant_OUTLET_list.append(tf.reduce_max(tf.abs(self.grad_res[i])) / tf.reduce_mean(tf.abs(self.grad_OUTLET[i])))

            
        self.adaptive_constant_WALL = tf.reduce_max(tf.stack(self.adpative_constant_WALL_list))
        self.adaptive_constant_INITIAL = tf.reduce_max(tf.stack(self.adpative_constant_INITIAL_list))
        self.adaptive_constant_INLET = tf.reduce_max(tf.stack(self.adpative_constant_INLET_list))
        self.adaptive_constant_OUTLET = tf.reduce_max(tf.stack(self.adpative_constant_OUTLET_list))

        #         # Initialize Tensorflow variables

        # tf session
        #         self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=False,log_device_placement=False))

        #         config = tf.ConfigProto()
        # #         config.gpu_options.allow_growth = True
        #         self.sess  = tf.Session(config=config)
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True, log_device_placement=False))
        init = tf.global_variables_initializer()
        self.sess.run(init)
        #         gpu_options = tf.GPUOptions(per_process_gpu_memory_fraction=0.4)
        #         self.sess = tf.Session(config=tf.ConfigProto(gpu_options=gpu_options))

   
    def plot_loss_history(self , path):

        fig, ax = plt.subplots()
        fig.set_size_inches([15,8])
        for key in self.loss_history:
            self.print("Final loss %s: %e" % (key, self.loss_history[key][-1]))
            ax.semilogy(self.loss_history[key], label=key)
        ax.set_xlabel("epochs", fontsize=15)
        ax.set_ylabel("loss", fontsize=15)
        ax.tick_params(labelsize=15)
        ax.legend()
        plt.savefig(path)
        #plt.show()

    def save_NN(self):

        uv_weights = self.sess.run(self.net_cuvwp.weights)
        uv_biases = self.sess.run(self.net_cuvwp.biases)
        uv_gammas = self.sess.run(self.net_cuvwp.gammas)

        with open(os.path.join(self.dirname,'model.pickle'), 'wb') as f:
            pickle.dump([uv_weights, uv_biases , uv_gammas], f)
            self.print("Save uv NN parameters successfully in %s ..." , self.dirname)

        with open(os.path.join(self.dirname,'loss_history_BFS.pickle'), 'wb') as f:
            pickle.dump(self.loss_rec, f)
        with open(os.path.join(self.dirname,'loss_history_BFS.png'), 'wb') as f:
            self.plot_loss_history(f)

        return self.dirname
    
############################################################
  
############################################################
    def net_f(self, t , x, y ):
        mu = 905
        density = 1060
        [u, v, p] =  self.net_cuvwp(tf.concat([t, x , y] , 1))

        u_t = tf.gradients(u, t)[0]
        u_x = tf.gradients(u, x)[0]
        u_y = tf.gradients(u, y)[0]
        u_xx = tf.gradients(u_x, x)[0]
        u_yy = tf.gradients(u_y,y)[0]

        v_t = tf.gradients(v, t)[0]
        v_x = tf.gradients(v, x)[0]
        v_y = tf.gradients(v, y)[0]
        v_xx = tf.gradients(v_x, x)[0]
        v_yy = tf.gradients(v_y , y)[0]

        p_t = tf.gradients(p, t)[0]
        p_x = tf.gradients(p, x)[0]
        p_y = tf.gradients(p, y)[0]

        f_u = u_t + (u * u_x + v * u_y ) + 1.0/density * p_x - mu *(u_xx + u_yy )
        f_v = v_t + (u * v_x + v * v_y ) + 1.0/density * p_y - mu *(v_xx + v_yy )
        f_e = u_x + v_y 
        
        return  f_u, f_v, f_e


    def train(self, iterations=10000):

        start_time = time.time()
        running_time = 0
        it = 0
        tf_dict = {self.t_c_tf: self.t_f, 
                   self.x_c_tf: self.x_f,
                   self.y_c_tf: self.y_f,
                   self.t_WALL_tf: self.t_WALL,
                   self.x_WALL_tf: self.x_WALL,
                   self.y_WALL_tf: self.y_WALL,
                   self.u_WALL_tf: self.u_WALL,
                   self.v_WALL_tf: self.v_WALL,
                   self.p_WALL_tf: self.p_WALL,
                   self.t_INLET_tf: self.t_INLET,
                   self.x_INLET_tf: self.x_INLET,
                   self.y_INLET_tf: self.y_INLET,
                   self.u_INLET_tf: self.u_INLET,
                   self.v_INLET_tf: self.v_INLET,
                   self.p_INLET_tf: self.p_INLET,
                   self.t_OUTLET_tf: self.t_OUTLET,
                   self.x_OUTLET_tf: self.x_OUTLET,
                   self.y_OUTLET_tf: self.y_OUTLET,
                   self.u_OUTLET_tf: self.u_OUTLET,
                   self.v_OUTLET_tf: self.v_OUTLET,
                   self.p_OUTLET_tf: self.p_OUTLET,
                   self.t_INITIAL_tf: self.t_INITIAL,
                   self.x_INITIAL_tf: self.x_INITIAL,
                   self.y_INITIAL_tf: self.y_INITIAL,
                   self.u_INITIAL_tf: self.u_INITIAL,
                   self.v_INITIAL_tf: self.v_INITIAL,
                   self.p_INITIAL_tf: self.p_INITIAL,
                   self.adaptive_constant_INITIAL_tf: self.adaptive_constant_INITIAL_val,
                   self.adaptive_constant_WALL_tf: self.adaptive_constant_WALL_val,
                   self.adaptive_constant_INLET_tf: self.adaptive_constant_INLET_val,
                   self.adaptive_constant_OUTLET_tf: self.adaptive_constant_OUTLET_val}

        while it < iterations:
            _, batch_losses = self.sess.run([self.train_op_Adam, self.loss_tensor_list] ,tf_dict)

            # Print
            if it % 100 == 0:
                elapsed = time.time() - start_time
                running_time += elapsed/3600.0
                [lv, fLoss, wLoss, inLoss, outLoss,lINITIAL, LR] = self.sess.run([self.loss, self.loss_res,
                                                                                  self.loss_WALL ,
                                                                                  self.loss_INLET ,
                                                                                  self.loss_OUTLET ,
                                                                                  self.loss_INITIAL ,
                                                                                  self.learning_rate],
                                                                                 tf_dict)
                self.print('It: %d| Loss: %.3e| fLoss: %.3e | wLoss: %.3e | Loss_INITIAL: %.3e | inLoss: %.3e | outLoss: %.3e |Time: %.2fs | rTime: %.2fh | LR: %.3e'
                      %(it, lv, fLoss, wLoss, lINITIAL , inLoss , outLoss , elapsed, running_time, LR))
                
                self.loss_INITIAL_log.append(lINITIAL)
                self.loss_INLET_log.append(inLoss)
                self.loss_OUTLET_log.append(outLoss)
                self.loss_res_log.append(fLoss)
                self.loss_WALL_log.append(wLoss)

                if self.mode in ['M2', 'M4']:
                    # Compute the adaptive constant
                    adaptive_constant_INITIAL_val = self.sess.run(self.adaptive_constant_INITIAL, tf_dict)
                    adaptive_constant_INLET_val = self.sess.run(self.adaptive_constant_INLET, tf_dict)
                    adaptive_constant_OUTLET_val = self.sess.run(self.adaptive_constant_OUTLET, tf_dict)
                    adaptive_constant_WALL_val = self.sess.run(self.adaptive_constant_WALL,tf_dict)

                    if it % 1000 == 0:

                        self.adaptive_constant_INITIAL_val = self.adaptive_constant_INITIAL_val * (1.0 - self.beta) + \
                        self.beta * adaptive_constant_INITIAL_val

                        self.adaptive_constant_WALL_val = self.adaptive_constant_WALL_val * (1.0 - self.beta) + \
                        self.beta * adaptive_constant_WALL_val

                        self.adaptive_constant_INLET_val = self.adaptive_constant_INLET_val * (1.0 - self.beta) + \
                        self.beta * adaptive_constant_INLET_val

                        self.adaptive_constant_OUTLET_val = self.adaptive_constant_OUTLET_val * (1.0 - self.beta) + \
                        self.beta * adaptive_constant_OUTLET_val
                        #self.adaptive_constant_DOMAIN_val = self.adaptive_constant_DOMAIN_val * (1.0 - self.beta) + \
                        #self.beta * adaptive_constant_DOMAIN_val

                        self.adpative_constant_INITIAL_log.append(self.adaptive_constant_INITIAL_val)
                        self.adpative_constant_INLET_log.append(self.adaptive_constant_INLET_val)
                        self.adpative_constant_OUTLET_log.append(self.adaptive_constant_OUTLET_val)
                        self.adpative_constant_WALL_log.append(self.adaptive_constant_WALL_val)

                    if it % 1000 == 0:
                        self.print("adaptive_constant_INITIAL_val: {:.3f}".format(self.adaptive_constant_INITIAL_val))
                        self.print("adaptive_constant_INLET_val: {:.3f}".format(self.adaptive_constant_INLET_val))
                        self.print("adaptive_constant_OUTLET_val: {:.3f}".format(self.adaptive_constant_OUTLET_val))
                        self.print("adaptive_constant_WALL_val: {:.3f}".format(self.adaptive_constant_WALL_val))

                sys.stdout.flush()
                start_time = time.time()
            it += 1
            self.assign_batch_losses(batch_losses)
            for key in self.loss_history:
                self.loss_history[key].append(self.epoch_loss[key])
            self.save_gradients(tf_dict)
#             self.print("Gradients information stored ...")
##################################################################
    def trainmb(self, nIter=10000, batch_size=300):
        start_time = time.time()
        N_r = self.t_d.shape[0]
        N_c = self.t_f.shape[0]
        N_INITIAL = self.t_INITIAL.shape[0]
        N_INLET = self.t_INLET.shape[0]
        N_OUTLET = self.t_OUTLET.shape[0]
        N_WALL = self.t_WALL.shape[0]
        running_time = 0
        it = 0
        
        for it in range(nIter):
            idx_r = np.random.choice( N_r,  np.min([N_r , batch_size]), replace=False)
            idx_c = np.random.choice( N_c,  np.min([N_c , batch_size]), replace=False)
            idx_INITIAL = np.random.choice(N_INITIAL, np.min([N_INITIAL , batch_size]), replace=False)
            idx_INLET = np.random.choice(N_INLET, np.min([N_INLET , batch_size]), replace=False)
            idx_OUTLET = np.random.choice(N_OUTLET, np.min([N_OUTLET , batch_size]), replace=False)
            idx_WALL = np.random.choice(N_WALL, np.min([N_WALL,batch_size]), replace=False)

            (t_f_batch,
             x_f_batch,
             y_f_batch) = (self.t_f[idx_c],self.x_f[idx_c],self.y_f[idx_c])

            (t_INITIAL_batch,
             x_INITIAL_batch,
             y_INITIAL_batch,
             u_INITIAL_batch,
             v_INITIAL_batch,
             p_INITIAL_batch,) = (self.t_INITIAL[idx_INITIAL],
                                  self.x_INITIAL[idx_INITIAL],
                                  self.y_INITIAL[idx_INITIAL],
                                  self.u_INITIAL[idx_INITIAL],
                                  self.v_INITIAL[idx_INITIAL],
                                  self.p_INITIAL[idx_INITIAL])

            (t_INLET_batch,
             x_INLET_batch,
             y_INLET_batch,
             u_INLET_batch,
             v_INLET_batch,
             p_INLET_batch) = (self.t_INLET[idx_INLET],
                              self.x_INLET[idx_INLET],
                              self.y_INLET[idx_INLET],
                              self.u_INLET[idx_INLET],
                              self.v_INLET[idx_INLET],
                              self.p_INLET[idx_INLET])

            (t_OUTLET_batch,
             x_OUTLET_batch,
             y_OUTLET_batch,
             u_OUTLET_batch,
             v_OUTLET_batch,
             p_OUTLET_batch) = (self.t_OUTLET[idx_OUTLET],
                                self.x_OUTLET[idx_OUTLET],
                                self.y_OUTLET[idx_OUTLET],
                                self.u_OUTLET[idx_OUTLET],
                                self.v_OUTLET[idx_OUTLET],
                                self.p_OUTLET[idx_OUTLET])

            (t_WALL_batch,
             x_WALL_batch,
             y_WALL_batch,
             u_WALL_batch,
             v_WALL_batch,
             p_WALL_batch) = (self.t_WALL[idx_WALL],
                              self.x_WALL[idx_WALL],
                              self.y_WALL[idx_WALL],
                              self.u_WALL[idx_WALL],
                              self.v_WALL[idx_WALL],
                              self.p_WALL[idx_WALL])
            
            tf_dict = {self.t_c_tf: t_f_batch, 
                       self.x_c_tf: x_f_batch,
                       self.y_c_tf: y_f_batch,
                       self.t_WALL_tf: t_WALL_batch,
                       self.x_WALL_tf: x_WALL_batch,
                       self.y_WALL_tf: y_WALL_batch,
                       self.u_WALL_tf: u_WALL_batch,
                       self.v_WALL_tf: v_WALL_batch,
                       self.p_WALL_tf: p_WALL_batch,
                       self.t_INLET_tf: t_INLET_batch,
                       self.x_INLET_tf: x_INLET_batch,
                       self.y_INLET_tf: y_INLET_batch,
                       self.u_INLET_tf: u_INLET_batch,
                       self.v_INLET_tf: v_INLET_batch,
                       self.p_INLET_tf: p_INLET_batch,
                       self.t_OUTLET_tf: t_OUTLET_batch,
                       self.x_OUTLET_tf: x_OUTLET_batch,
                       self.y_OUTLET_tf: y_OUTLET_batch,
                       self.u_OUTLET_tf: u_OUTLET_batch,
                       self.v_OUTLET_tf: v_OUTLET_batch,
                       self.p_OUTLET_tf: p_OUTLET_batch,
                       self.t_INITIAL_tf: t_INITIAL_batch,
                       self.x_INITIAL_tf: x_INITIAL_batch,
                       self.y_INITIAL_tf: y_INITIAL_batch,
                       self.u_INITIAL_tf: u_INITIAL_batch,
                       self.v_INITIAL_tf: v_INITIAL_batch,
                       self.p_INITIAL_tf: p_INITIAL_batch,
                       self.adaptive_constant_INITIAL_tf: self.adaptive_constant_INITIAL_val,
                       self.adaptive_constant_WALL_tf: self.adaptive_constant_WALL_val,
                       self.adaptive_constant_INLET_tf: self.adaptive_constant_INLET_val,
                       self.adaptive_constant_OUTLET_tf: self.adaptive_constant_OUTLET_val}

            _, batch_losses = self.sess.run([self.train_op_Adam, self.loss_tensor_list] ,tf_dict)

            # Print
            if it % 100 == 0:
                elapsed = time.time() - start_time
                running_time += elapsed/3600.0
                [lv, fLoss, wLoss, inLoss, outLoss,lINITIAL, LR] = self.sess.run([self.loss, self.loss_res,
                                                                                  self.loss_WALL ,
                                                                                  self.loss_INLET ,
                                                                                  self.loss_OUTLET ,
                                                                                  self.loss_INITIAL ,
                                                                                  self.learning_rate],
                                                                                 tf_dict)
                self.print('It: %d| Loss: %.3e| fLoss: %.3e | wLoss: %.3e | Loss_INITIAL: %.3e | inLoss: %.3e | outLoss: %.3e |Time: %.2fs | rTime: %.2fh | LR: %.3e'
                      %(it, lv, fLoss, wLoss, lINITIAL , inLoss , outLoss , elapsed, running_time, LR))
                
                self.loss_INITIAL_log.append(lINITIAL)
                self.loss_INLET_log.append(inLoss)
                self.loss_OUTLET_log.append(outLoss)
                self.loss_res_log.append(fLoss)
                self.loss_WALL_log.append(wLoss)

                if self.mode in ['M2', 'M4']:
                    # Compute the adaptive constant
                    adaptive_constant_INITIAL_val = self.sess.run(self.adaptive_constant_INITIAL, tf_dict)
                    adaptive_constant_INLET_val = self.sess.run(self.adaptive_constant_INLET, tf_dict)
                    adaptive_constant_OUTLET_val = self.sess.run(self.adaptive_constant_OUTLET, tf_dict)
                    adaptive_constant_WALL_val = self.sess.run(self.adaptive_constant_WALL,tf_dict)

                    if it % 1000 == 0:

                        self.adaptive_constant_INITIAL_val = self.adaptive_constant_INITIAL_val * (1.0 - self.beta) + \
                        self.beta * adaptive_constant_INITIAL_val

                        self.adaptive_constant_WALL_val = self.adaptive_constant_WALL_val * (1.0 - self.beta) + \
                        self.beta * adaptive_constant_WALL_val

                        self.adaptive_constant_INLET_val = self.adaptive_constant_INLET_val * (1.0 - self.beta) + \
                        self.beta * adaptive_constant_INLET_val

                        self.adaptive_constant_OUTLET_val = self.adaptive_constant_OUTLET_val * (1.0 - self.beta) + \
                        self.beta * adaptive_constant_OUTLET_val
                        #self.adaptive_constant_DOMAIN_val = self.adaptive_constant_DOMAIN_val * (1.0 - self.beta) + \
                        #self.beta * adaptive_constant_DOMAIN_val

                        self.adpative_constant_INITIAL_log.append(self.adaptive_constant_INITIAL_val)
                        self.adpative_constant_INLET_log.append(self.adaptive_constant_INLET_val)
                        self.adpative_constant_OUTLET_log.append(self.adaptive_constant_OUTLET_val)
                        self.adpative_constant_WALL_log.append(self.adaptive_constant_WALL_val)

                    if it % 1000 == 0:
                        self.print("adaptive_constant_INITIAL_val: {:.3f}".format(self.adaptive_constant_INITIAL_val))
                        self.print("adaptive_constant_INLET_val: {:.3f}".format(self.adaptive_constant_INLET_val))
                        self.print("adaptive_constant_OUTLET_val: {:.3f}".format(self.adaptive_constant_OUTLET_val))
                        self.print("adaptive_constant_WALL_val: {:.3f}".format(self.adaptive_constant_WALL_val))

                sys.stdout.flush()
                start_time = time.time()
            it += 1
            self.assign_batch_losses(batch_losses)
            for key in self.loss_history:
                self.loss_history[key].append(self.epoch_loss[key])
            self.save_gradients(tf_dict)
#             self.print("Gradients information stored ...")
    
    
############################################################################### 
    def save_gradients(self, tf_dict):
        num_layers = len(self.layers)
        for i in range(num_layers - 1):

            grv, gwv, giv, gInv, gov= self.sess.run([self.grad_res[i],
                                                     self.grad_WALL[i],
                                                     self.grad_INITIAL[i],
                                                     self.grad_INLET[i],
                                                     self.grad_OUTLET[i]],
                                                    feed_dict=tf_dict)
            
            self.dict_gradients_res_layers['layer_' + str(i + 1)].append(grv.flatten())
            self.dict_gradients_WALL_layers['layer_' + str(i + 1)].append(gwv.flatten())
            self.dict_gradients_INITIAL_layers['layer_' + str(i + 1)].append(giv.flatten())
            self.dict_gradients_INLET_layers['layer_' + str(i + 1)].append(gInv.flatten())
            self.dict_gradients_OUTLET_layers['layer_' + str(i + 1)].append(gov.flatten())

    
    def assign_batch_losses(self, batch_losses):
        for loss_values, key in zip(batch_losses, self.epoch_loss):
            self.epoch_loss[key] = loss_values
            
    def train_bfgs(self):

        tf_dict = {self.t_c_tf: self.t_f, 
                   self.x_c_tf: self.x_f,
                   self.y_c_tf: self.y_f,
                   self.t_WALL_tf: self.t_WALL,
                   self.x_WALL_tf: self.x_WALL,
                   self.y_WALL_tf: self.y_WALL,
                   self.u_WALL_tf: self.u_WALL,
                   self.v_WALL_tf: self.v_WALL,
                   self.p_WALL_tf: self.p_WALL,
                   self.t_INLET_tf: self.t_INLET,
                   self.x_INLET_tf: self.x_INLET,
                   self.y_INLET_tf: self.y_INLET,
                   self.u_INLET_tf: self.u_INLET,
                   self.v_INLET_tf: self.v_INLET,
                   self.p_INLET_tf: self.p_INLET,
                   self.t_OUTLET_tf: self.t_OUTLET,
                   self.x_OUTLET_tf: self.x_OUTLET,
                   self.y_OUTLET_tf: self.y_OUTLET,
                   self.u_OUTLET_tf: self.u_OUTLET,
                   self.v_OUTLET_tf: self.v_OUTLET,
                   self.p_OUTLET_tf: self.p_OUTLET,
                   self.t_INITIAL_tf: self.t_INITIAL,
                   self.x_INITIAL_tf: self.x_INITIAL,
                   self.y_INITIAL_tf: self.y_INITIAL,
                   self.u_INITIAL_tf: self.u_INITIAL,
                   self.v_INITIAL_tf: self.v_INITIAL,
                   self.p_INITIAL_tf: self.p_INITIAL,
                   self.adaptive_constant_INITIAL_tf: self.adaptive_constant_INITIAL_val,
                   self.adaptive_constant_WALL_tf: self.adaptive_constant_WALL_val,
                   self.adaptive_constant_INLET_tf: self.adaptive_constant_INLET_val,
                   self.adaptive_constant_OUTLET_tf: self.adaptive_constant_OUTLET_val}

        self.optimizer.minimize(self.sess,
                                feed_dict=tf_dict,
                                fetches=[self.loss_tensor_list],
                                loss_callback=self.callback)


    def callback(self, batch_losses):
        self.count = self.count+1
        self.assign_batch_losses(batch_losses)
        for key in self.loss_history:
            self.loss_history[key].append(self.epoch_loss[key])

        self.loss_rec.append(batch_losses[0])
        model.print('{} th iterations, Loss: {}'.format(self.count, batch_losses[0]))
        
    def predict(self, t_star, x_star , y_star):
        tf_dict = {self.t_tf: t_star, self.x_tf: x_star , self.y_tf: y_star}
        u_star = self.sess.run(self.u_pred, tf_dict)
        v_star = self.sess.run(self.v_pred, tf_dict)
        p_star = self.sess.run(self.p_pred, tf_dict)
        return u_star, v_star, p_star

############################################################


   ############################################################
    def make_output_dir(self):
        
        if not os.path.exists("checkpoints"):
            os.mkdir("checkpoints")
        text = datetime.now().strftime("%b-%d-%Y_%H-%M-%S-%f_") + self.mode
        dirname = os.path.abspath(os.path.join("checkpoints", text))
        os.mkdir(dirname)
        text = 'output.log'
        logpath = os.path.join(dirname, text)
        return dirname, logpath

    def get_logger(self, logpath):
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.DEBUG)
        sh = logging.StreamHandler()
        sh.setLevel(logging.DEBUG)        
        sh.setFormatter(logging.Formatter('%(message)s'))
        fh = logging.FileHandler(logpath)
        logger.addHandler(sh)
        logger.addHandler(fh)
        return logger
    
    def print(self, *args):
        for word in args:
            if len(args) == 1:
                self.logger.info(word)
            elif word != args[-1]:
                for handler in self.logger.handlers:
                    handler.terminator = ""
                if type(word) == float or type(word) == np.float64 or type(word) == np.float32: 
                    self.logger.info("%.4e" % (word))
                else:
                    self.logger.info(word)
            else:
                for handler in self.logger.handlers:
                    handler.terminator = "\n"
                if type(word) == float or type(word) == np.float64 or type(word) == np.float32:
                    self.logger.info("%.4e" % (word))
                else:
                    self.logger.info(word)
                    
                    
    #########################################
    def generate_grad_dict(self):
        num = len(self.layers) - 1
        grad_dict = {}
        for i in range(num):
            grad_dict['layer_{}'.format(i + 1)] = []
        return grad_dict
    


    def plot_lambda(self):
        ## Adaptive Constant
        adaptive_constant_WALL = self.adpative_constant_WALL_log
        adaptive_constant_INITIAL = self.adpative_constant_INITIAL_log

        fig_3 = plt.figure(3)
        ax = fig_3.add_subplot(1, 1, 1)
        ax.plot(adaptive_constant_WALL, label='$\lambda_{u_{WALL}}$')
        ax.plot(adaptive_constant_INITIAL, label='$\lambda_{u_{INITIAL}}$')

        ax.set_xlabel('iterations')
        plt.legend()
        plt.tight_layout()
        text = 'lambda.png' 
        plt.savefig(os.path.join(self.dirname,text))
        plt.close("all")
        #######################
    def plot_layerLoss(self):
        ## Gradients #
        data_gradients_res = self.dict_gradients_res_layers
        data_gradients_WALL = self.dict_gradients_WALL_layers
        data_gradients_INITIAL = self.dict_gradients_INITIAL_layers

        num_hidden_layers = len(self.layers) -1
        cnt = 1
        fig_4 = plt.figure(4, figsize=(13, 4))
        for j in range(num_hidden_layers):
            ax = plt.subplot(1, num_hidden_layers, cnt)
            ax.set_title('Layer {}'.format(j + 1))
            ax.set_yscale('symlog')
            gradients_res = data_gradients_res['layer_' + str(j + 1)][-1]
            gradients_WALL = data_gradients_WALL['layer_' + str(j + 1)][-1]
            gradients_INITIAL = data_gradients_INITIAL['layer_' + str(j + 1)][-1]

            sns.distplot(gradients_res, hist=False,kde_kws={"shade": False},norm_hist=True, 
                         label=r'$\nabla_\theta \mathcal{L}_r$')
            sns.distplot(gradients_WALL, hist=False,kde_kws={"shade": False},norm_hist=True, 
                         label=r'$\nabla_\theta \mathcal{L}_{u_{WALL}}$')
            sns.distplot(gradients_INITIAL, hist=False,kde_kws={"shade": False},norm_hist=True, 
                         label=r'$\nabla_\theta \mathcal{L}_{u_{INITIAL}}$')


            #ax.get_legend().remove()
            ax.set_xlim([-1.0, 1.0])
            ax.set_ylim([0, 150])
            cnt += 1
        handles, labels = ax.get_legend_handles_labels()

        fig_4.legend(handles, labels, loc="upper right",
                     bbox_to_anchor=(0.35, -0.01),borderaxespad=0, 
                     bbox_transform=fig_4.transFigure, ncol=2)
        plt.tight_layout()
        plt.legend()
        text = 'layerLoss.png' 
        plt.savefig(os.path.join(self.dirname,text))
        plt.close("all")
        
####################################################################




path = '/okyanus/users/afarea/dataDir/PP17082023.mat'
#path = '/media/afrah2/MyWork/files2023/dataset/PP17082023.mat'

modelPath = ''


pINLET = 0.25
pOUTLET= 0.25
pWALL =  0.005
pDomain = 0.001
pInitial = 0.01
dist =  "Sobol"

[coll , INLET , OUTLET, WALL, INITIAL , total] = get_training_dataset(path , pINLET , pOUTLET , pWALL , pDomain , pInitial , dist)

XY_c = np.concatenate([coll , WALL, INLET , OUTLET], 0) 



# # Define model
mode = 'M2'

input_dimension = 3
output_dimension = 3
n_hidden_layers = 6
neurons = 256
AF = 'hard-swish'

starter_learning_rate = float(0.01)
n_epochs = 1
layers = [input_dimension] + n_hidden_layers*[neurons] + [output_dimension]

batch_size= 300

iterations = 10000

method  = "mini_batch"

#     config = tf.ConfigProto(allow_soft_placement=False,log_device_placement=False)
#     config.gpu_options.allow_growth = True
#     session = tf.Session(config=config)

###############################################################
model = TwoD_BFS_Slip_PINN(XY_c, coll , INLET, OUTLET, WALL, INITIAL , layers  , AF , mode , starter_learning_rate , ExistModel = modelPath)


model.print("Using mode: " , model.mode)
model.print("neural network: " , model.layers )
model.print("collocation Training data size : " ,coll.shape[0], " (" ,str(pDomain*100) , "%)")
model.print("Wall Training data size: " ,WALL.shape[0], " (" ,str(pWALL*100) , "%)")
model.print("Initial Training data size: " ,INITIAL.shape[0], " (" ,str(pInitial*100) , "%)")
model.print("INLET Training data size: " ,INLET.shape[0], " (" ,str(pINLET*100) , "%)")
model.print("OUTLET Training data size: " ,OUTLET.shape[0], " (" ,str(pOUTLET*100) , "%)")

model.print("Total training datset size: " ,XY_c.shape[0], " (" ,str((XY_c.shape[0] / total)*100) , "%)")
model.print("Activation function: " , AF)
model.print("number of iterations: " , iterations)

model.print("Method desciption : learning rates: Exponential decay  with initial value: ", starter_learning_rate)


model.print("File directory: " , model.dirname)

#save_data_to_matlab(os.path.join(model.dirname,'slipwall_02_Z0slice_2D_training.mat') ,coll , INLET , OUTLET , WALL ,INITIAL )

plot_dataset( model.dirname , WALL , INLET , OUTLET , coll , INITIAL , XY_c , dist)

if method == "mini_batch":
    model.print("Method desciption :Adam with minibatch method is used with batch size: " ,  str(batch_size), " .")
    model.trainmb( nIter=iterations, batch_size=batch_size)
else:

    model.print("Method desciption :Adam with full_batch method is used  .")
    model.train (iterations )


model.train_bfgs()
#############################################################################################
def lp_error2(pred, exact , text , model , p , printTxt = False):
    num = np.mean(np.abs(pred - exact)**p)
    result = ((num)**(1/p))*100
    if(printTxt):
        model.print("%s : %5.3e %%" %(text , result))
    return result

#############################################################################################
def l1l2Erorr(text , u_preda ,v_preda , p_preda , ufa , vfa , pfa , model ):
    
    #########################################
    model.print("\n  L2 ERROR:")
    lp_error2(u_preda , ufa , (text + " U velocity ") , model , 2 , True)
    lp_error2(v_preda , vfa , (text + " V velocity ") , model , 2 , True)
    lp_error2(p_preda , pfa , (text + " P Pressure ") , model , 2 , True)

    model.print("\n  l1 error")

    lp_error2(u_preda , ufa, (text + " U velocity ") , model, 1, True)
    lp_error2(v_preda , vfa, (text + " V velocity ") , model, 1, True)
    lp_error2(p_preda , pfa, (text + " P Pressure ") , model, 1, True)
# with tf.device('/device:GPU:0'):


######################################
DirName = model.save_NN()
##############################################
# model.plot_loss_history()
model.plot_lambda()
model.plot_layerLoss()
##############################################

# ##############################################
# plot_lambda(model)
# plot_layerLoss(model)
##############################################

# plot_loss_history2(model)

########################################



tstep = 101

part = 'INLET'
N_data = 62
[INLET , OUTLET , WALL , INITIAL , domain] = get_testing_dataset(path   , part=part)
[tf , xf , yf , ufa , vfa  , pfa, u_preda , v_preda, p_preda]  = predict_result(model , INLET ,  N_data ,  tstep  ,  text='INLET' , stm = False)
l1l2Erorr(part , u_preda ,v_preda , p_preda , ufa , vfa , pfa , model)



part = 'OUTLET'
N_data = 62
test_data_outlet = get_testing_dataset(path    , part=part)
[tf , xf , yf , ufa , vfa  , pfa, u_preda , v_preda, p_preda]  = predict_result(model , OUTLET ,  N_data ,  tstep  , text='OUTLET' , stm = False)
l1l2Erorr(part , u_preda ,v_preda , p_preda , ufa , vfa , pfa , model)



part = 'WALL'
N_data = 8004
test_data_wall = get_testing_dataset(path   ,  part=part)
[tf , xf , yf , ufa , vfa  , pfa, u_preda , v_preda, p_preda]  = predict_result(model , WALL ,  N_data ,  tstep  , text='WALL' , stm = False)
l1l2Erorr(part , u_preda ,v_preda , p_preda , ufa , vfa , pfa , model)

part = 'all'
allData = get_testing_dataset(path   , part=part)

N_data = 124062
test_data = get_testing_dataset(path   , part=part)
[tf , xf , yf , ufa , vfa  , pfa, u_preda , v_preda, p_preda]  = predict_result(model , allData ,  N_data ,  tstep  , text='all' , stm = False)
l1l2Erorr(part , u_preda ,v_preda , p_preda , ufa , vfa , pfa , model)
#def predict_result(model , test_data , N_data , tstep  , text = 'all'  , stm = False):

#[tf, xf, yf, ufa, vfa, pfa, u_preda, v_preda , p_preda] = predict_result(model, test_data, N_data ,tstep ,text='domain',stm = False)

#ave_data_to_matlab(os.path.join(model.dirname,'slipwall_02_Z0slice_2D_testing.mat') ,test_data , 
#                    test_data_inlet , test_data_outlet ,test_data_wall ,test_data )




#########################################
N_data = 115942

#def predict_result(model , test_data , N_data , tstep  , text = 'all'  , stm = False):
part = 'domain'
test_data_innerdomain = get_testing_dataset(path    ,  part=part)
[tf , xf , yf , ufa , vfa  , pfa, u_preda , v_preda, p_preda]   = predict_result(model , domain , N_data ,  tstep ,  text='domain' ,  stm = False)
l1l2Erorr(part , u_preda ,v_preda , p_preda , ufa , vfa , pfa , model)

## drawing velocity profile
xValues = [5.000e-04 , 0.2275, 9.995e-01]
# UVelocity_profile(model , xValues , xf , u_preda)

tstep =101
x = xf.reshape(tstep,N_data)[0,:]
y = yf.reshape(tstep,N_data)[0,:]
t = tf.reshape(tstep,N_data)[:,0].T
ufa = ufa.reshape(tstep,N_data)
vfa = vfa.reshape(tstep,N_data)
pfa = pfa.reshape(tstep,N_data)
u_preda = u_preda.reshape(tstep,N_data)
v_preda = v_preda.reshape(tstep,N_data)
p_preda = p_preda.reshape(tstep,N_data)
error_u =  np.abs(ufa - u_preda) # (u - u_pred) / u # np.abs(u - u_pred)
error_v =  np.abs(vfa - v_preda) # (v - v_pred) / v # np.abs(v - v_pred)
error_p =  np.abs(pfa - p_preda) # (p - p_pred) / p # np.abs(p - p_pred)

data = [u_preda, v_preda , p_preda , ufa, vfa , pfa , error_u ,  error_v ,error_p ]
titles = ['$u$ (m/s)Pred', '$v$ (m/s)Pred'  , 'Pressure (Pa)Pred' ,  '$u$ (m/s)' , '$v$ (m/s)','Pressure (Pa)' ,'$error_u$' , '$error_v$','error_p']

plot_time_profile(model , x , y , t , ufa , u_preda)

draw_contourf(t , x , y , data , model)


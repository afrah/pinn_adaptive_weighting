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
import glob
import json
import mat4py
import matplotlib.gridspec as gridspec
import h5py  # for loading matlab data
from datetime import datetime
from mpl_toolkits.axes_grid1 import ImageGrid
from  matplotlib.animation import PillowWriter
matplotlib.rcParams["mpl_toolkits.legacy_colorbar"] = False

from matplotlib.animation import FuncAnimation
import logging
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# Setup GPU for training (use tensorflow v1.9 for CuDNNLSTM)

os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # CPU:-1; GPU0: 1; GPU1: 0;
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
random.seed(1234)
np.random.seed(1234)
tf.set_random_seed(1234)
###############################
os.environ["KMP_WARNINGS"] = "FALSE" 
import matplotlib.tri as tri
import seaborn as sns
import matplotlib.animation as mpa


class neural_net(object):
    def __init__(self, *inputs, layers , AF  , modelDir  , ExistModel= 0):
        
        self.layers = layers
        self.num_layers = len(self.layers)
        self.AF = AF
        if len(inputs) == 0:
            in_dim = self.layers[0]
            self.X_mean = np.zeros([1, in_dim])
            self.X_std = np.ones([1, in_dim])
        else:
            X = np.concatenate(inputs, 1)
            self.X_mean = X.mean(0, keepdims=True)
            self.X_std = X.std(0, keepdims=True)
            
        if ExistModel== 1:
            self.weights , self.biases , self.gammas = load_NN(modelDir)
        else:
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
            if ExistModel== 0:
                self.weights.append(tf.Variable(W, dtype=tf.float32, trainable=True))
                self.biases.append(tf.Variable(b, dtype=tf.float32, trainable=True))
                self.gammas.append(tf.Variable(g, dtype=tf.float32, trainable=True))
            
    def __call__(self ,  *inputs):
                
        H = (tf.concat(inputs, 1) - self.X_mean)/self.X_std
    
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
                else:
                    #print(self.AF)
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
        for l in range(0, num_layers - 1):
            W = self.xavier_init(size=[self.layers[l], self.layers[l + 1]])
            b = tf.Variable(tf.zeros([1, self.layers[l + 1]], dtype=tf.float32), dtype=tf.float32)
            weights.append(W)
            biases.append(b)
            gammas.append(g)
        return weights, biases , gammas

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
        return tf.Variable(tf.truncated_normal([in_dim, out_dim],  stddev=xavier_stddev,  dtype=tf.float32),dtype=tf.float32)
#######################################

###########################################
class TwoD_BFS_No_Slip_PINN:
    # Initialize the class
    def __init__(self, data , Collo, INLET, OUTLET, WALL, INITIAL , mode, AF ,dir1 , layers , starter_learning_rate = 1.0e-3 , ExistModel=0):


        # Count for callback function
        self.layers = layers
        self.count=0
        self.mode = mode
        self.dir1 = dir1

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
        self.net_cuvwp = neural_net(self.t_d, self.x_d, self.y_d, 
                                    layers =self.layers , AF = self.AF , modelDir = self.dirname , ExistModel=0)
        
        [self.u_pred, self.v_pred, self.p_pred] = self.net_cuvwp(self.t_tf, self.x_tf, self.y_tf )
        
        
        [self.u_WALL_pred, self.v_WALL_pred, self.p_WALL_pred] = self.net_cuvwp(self.t_WALL_tf,
                                                                                self.x_WALL_tf,
                                                                                self.y_WALL_tf) #Non-slip conditions are enforced on the wall and cylinder boundaries
        
        [self.u_INLET_pred, self.v_INLET_pred, self.p_INLET_pred] = self.net_cuvwp(self.t_INLET_tf,
                                                                                     self.x_INLET_tf,
                                                                                     self.y_INLET_tf) # A parabolic velocity profile is applied on the inlet
        [self.u_OUTLET_pred, self.v_OUTLET_pred,  self.p_OUTLET_pred ]= self.net_cuvwp(self.t_OUTLET_tf,
                                                                                       self.x_OUTLET_tf,
                                                                                       self.y_OUTLET_tf)
        
        [self.u_INITIAL_pred, self.v_INITIAL_pred,  self.p_INITIAL_pred ]= self.net_cuvwp(self.t_INITIAL_tf,
                                                                                       self.x_INITIAL_tf,
                                                                                       self.y_INITIAL_tf) 
        # zero pressure at the outlet
        ##################################################################################################
        
        [self.f_u, self.f_v, self.f_e] = self.net_f(self.t_c_tf ,self.x_c_tf ,self.y_c_tf)
        self.loss_res = tf.reduce_mean(tf.square(self.f_u)) \
        + tf.reduce_mean(tf.square(self.f_v))\
        + tf.reduce_mean(tf.square(self.f_e))
        ##############################################################################

        self.loss_WALL = tf.reduce_mean(tf.square(self.u_WALL_pred)) + \
        tf.reduce_mean(tf.square(self.v_WALL_pred)) + \
        tf.reduce_mean(tf.square(tf.gradients(self.p_WALL_pred, self.y_WALL_tf)[0])) 
        
        
        self.loss_INLET = tf.reduce_mean(tf.square(self.u_INLET_pred - 0.2)) + \
        tf.reduce_mean(tf.square(self.v_INLET_pred)) + \
        tf.reduce_mean(tf.square(tf.gradients(self.p_INLET_pred, self.x_INLET_tf)[0]))
        
        self.loss_OUTLET = tf.reduce_mean(tf.square(tf.gradients(self.u_OUTLET_pred , self.x_OUTLET_tf)[0]))+ \
        tf.reduce_mean(tf.square(tf.gradients(self.v_OUTLET_pred , self.y_OUTLET_tf)[0])) + \
        tf.reduce_mean(tf.square(self.p_OUTLET_pred))

        self.loss_INITIAL = tf.reduce_mean(tf.square(self.u_INITIAL_pred - self.u_INITIAL_tf))+ \
        tf.reduce_mean(tf.square(self.v_INITIAL_pred - self.v_INITIAL_tf)) + \
        tf.reduce_mean(tf.square(self.p_INITIAL_pred - self.p_INITIAL_tf))

        #self.INLET_pred + self.OUTLET_pred  + 
        self.loss_WALL = self.adaptive_constant_WALL_tf * self.loss_WALL 
        self.loss_INITIAL = self.adaptive_constant_INITIAL_tf * self.loss_INITIAL        
        self.loss_INLET = self.adaptive_constant_INLET_tf * self.loss_INLET        
        self.loss_OUTLET = self.adaptive_constant_OUTLET_tf * self.loss_OUTLET        


        self.loss = self.loss_res + 2*(self.loss_WALL + self.loss_INLET + 
                                       self.loss_OUTLET + self.loss_INITIAL)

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
        self.learning_rate = tf.train.exponential_decay(starter_learning_rate, self.global_step,
                                                        1000, 0.9, staircase=False)
        
        self.optimizer_Adam = tf.train.AdamOptimizer(learning_rate = self.learning_rate)
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss , global_step=self.global_step , 
                                                         var_list=self.net_cuvwp.weights + \
                                                          self.net_cuvwp.biases + self.net_cuvwp.gammas)

        # tf session
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=False,
                                                     log_device_placement=False))
        
        # DEFINING LISTS AND DICTIONARIES FOR TRACKING LOSSES AND SPECIFIC TENSORS
        self.loss_tensor_list = [self.loss,  self.loss_OUTLET,  self.loss_INLET , self.loss_WALL, self.loss_res] 
        self.loss_list = ["Total_loss", "loss_OUTLET" , "loss_INLET", "loss_WALL" , "loss_res"]
        self.epoch_loss = dict.fromkeys(self.loss_list, 0)
        self.loss_history = dict((loss, []) for loss in self.loss_list)
        # Logger
        self.loss_res_log = []
        self.loss_WALL_log = []
        self.loss_INITIAL_log = []
        self.loss_INLET_log = []
        self.loss_OUTLET_log = []
        self.saver = tf.train.Saver()

        # Generate dicts for gradients storage
        self.dict_gradients_res_layers = self.generate_grad_dict()
        self.dict_gradients_WALL_layers = self.generate_grad_dict()
        self.dict_gradients_INITIAL_layers = self.generate_grad_dict()
        self.dict_gradients_INLET_layers = self.generate_grad_dict()
        self.dict_gradients_OUTLET_layers = self.generate_grad_dict()

        # Gradients Storage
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

        # Initialize Tensorflow variables

        init = tf.global_variables_initializer()
        self.sess.run(init)
   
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
    

    def net_f(self, t , x, y ):
        mu = 0.00345
        density = 1056
        [u, v, p] = self.net_cuvwp(t, x , y)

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
        tf_dict = {self.t_tf: self.t_d, 
                   self.x_tf: self.x_d,
                   self.y_tf: self.y_d,
                   self.t_c_tf: self.t_f, 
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
            if it % 10 == 0:
                elapsed = time.time() - start_time
                running_time += elapsed/3600.0
                [lv, fLoss, wLoss, inLoss, outLoss,lINITIAL, LR] = self.sess.run([self.loss, self.loss_res,
                                                                                  self.loss_WALL ,
                                                                                  self.loss_INLET ,
                                                                                  self.loss_OUTLET ,
                                                                                  self.loss_INITIAL ,
                                                                                  self.learning_rate],
                                                                                 tf_dict)
                self.print('It: %d, Loss: %.3e, fLoss: %.3e, wLoss: %.3e,Loss_INITIAL: %.3e, inLoss: %.3e, outLoss: %.3e,Time: %.2fs, rTime: %.2fh, LR: %.1e'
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

                    if it % 10 == 0:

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
                        #self.adpative_constant_DOMAIN_log.append(self.adaptive_constant_DOMAIN_val)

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
                #self.print("Gradients information stored ...")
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

            (t_d_batch,
             x_d_batch,
             y_d_batch) = (self.t_d[idx_r],self.x_d[idx_r],self.y_d[idx_r])
            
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
            
            tf_dict = {self.t_tf: t_d_batch, 
                       self.x_tf: x_d_batch,
                       self.y_tf: y_d_batch,
                       self.t_c_tf: t_f_batch, 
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
            if it % 10 == 0:
                elapsed = time.time() - start_time
                running_time += elapsed/3600.0
                [lv, fLoss, wLoss, inLoss, outLoss,lINITIAL, LR] = self.sess.run([self.loss, self.loss_res,
                                                                                  self.loss_WALL ,
                                                                                  self.loss_INLET ,
                                                                                  self.loss_OUTLET ,
                                                                                  self.loss_INITIAL ,
                                                                                  self.learning_rate],
                                                                                 tf_dict)
                self.print('It: %d, Loss: %.3e, fLoss: %.3e, wLoss: %.3e,Loss_INITIAL: %.3e, inLoss: %.3e, outLoss: %.3e,Time: %.2fs, rTime: %.2fh, LR: %.1e'
                      %(it, lv, fLoss, wLoss, lINITIAL , inLoss , outLoss , elapsed, running_time, lv))
                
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

                    if it % 10 == 0:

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
                        #self.adpative_constant_DOMAIN_log.append(self.adaptive_constant_DOMAIN_val)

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
                #self.print("Gradients information stored ...")
                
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

        return None
    
    def assign_batch_losses(self, batch_losses):
        for loss_values, key in zip(batch_losses, self.epoch_loss):
            self.epoch_loss[key] = loss_values
            
    def train_bfgs(self):

        tf_dict = {self.t_tf: self.t_d, 
                   self.x_tf: self.x_d,
                   self.y_tf: self.y_d,
                   self.t_c_tf: self.t_f, 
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
                                fetches=[self.loss],
                                loss_callback=self.callback)

    def callback(self, loss):
        self.count = self.count+1
        self.loss_rec.append(loss)
        self.print('{} th iterations, Loss: {}'.format(self.count, loss))


    def predict(self, t_star, x_star , y_star):
        tf_dict = {self.t_tf: t_star, self.x_tf: x_star , self.y_tf: y_star}
        u_star = self.sess.run(self.u_pred, tf_dict)
        v_star = self.sess.run(self.v_pred, tf_dict)
        p_star = self.sess.run(self.p_pred, tf_dict)
        return u_star, v_star, p_star

############################################################
   ############################################################
    def make_output_dir( self):

        text = "PINN_" + self.mode
        dirname = os.path.join(self.dir1, text)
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
    

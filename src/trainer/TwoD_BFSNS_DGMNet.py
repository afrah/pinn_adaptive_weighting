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
from utilities import *




# CLASS DEFINITIONS FOR NEURAL NETWORKS USED IN DEEP GALERKIN METHOD

#%% import needed packages
#%% LSTM-like layer used in DGM (see Figure 5.3 and set of equations on p. 45) - modification of Keras layer class

class LSTMLayer(tf.keras.layers.Layer):
    
    # constructor/initializer function (automatically called when new instance of class is created)
    def __init__(self, output_dim, input_dim, trans1 = "tanh", trans2 = "tanh"):    
        
        # create an instance of a Layer object (call initialize function of superclass of LSTMLayer)
        super(LSTMLayer, self).__init__()
        
        # add properties for layer including activation functions used inside the layer  
        self.output_dim = output_dim
        self.input_dim = input_dim
        
        if trans1 == "tanh":
            self.trans1 = tf.nn.tanh
        elif trans1 == "relu":
            self.trans1 = tf.nn.relu
        elif trans1 == "sigmoid":
            self.trans1 = tf.nn.sigmoid
        
        if trans2 == "tanh":
            self.trans2 = tf.nn.tanh
        elif trans2 == "relu":
            self.trans2 = tf.nn.relu
        elif trans2 == "sigmoid":
            self.trans2 = tf.nn.sigmoid
        
        ### define LSTM layer parameters (use Xavier initialization)
        # u vectors (weighting vectors for inputs original inputs x)
        self.Uz = self.add_variable("Uz", shape=[self.input_dim, self.output_dim], initializer = tf.contrib.layers.xavier_initializer())
        self.Ug = self.add_variable("Ug", shape=[self.input_dim ,self.output_dim], initializer = tf.contrib.layers.xavier_initializer())
        self.Ur = self.add_variable("Ur", shape=[self.input_dim, self.output_dim],initializer = tf.contrib.layers.xavier_initializer())
        self.Uh = self.add_variable("Uh", shape=[self.input_dim, self.output_dim], initializer = tf.contrib.layers.xavier_initializer())
        
        # w vectors (weighting vectors for output of previous layer)        
        self.Wz = self.add_variable("Wz", shape=[self.output_dim, self.output_dim],initializer = tf.contrib.layers.xavier_initializer())
        self.Wg = self.add_variable("Wg", shape=[self.output_dim, self.output_dim], initializer = tf.contrib.layers.xavier_initializer())
        self.Wr = self.add_variable("Wr", shape=[self.output_dim, self.output_dim],initializer = tf.contrib.layers.xavier_initializer())
        self.Wh = self.add_variable("Wh", shape=[self.output_dim, self.output_dim],initializer = tf.contrib.layers.xavier_initializer())
        
        # bias vectors
        self.bz = self.add_variable("bz", shape=[1, self.output_dim])
        self.bg = self.add_variable("bg", shape=[1, self.output_dim])
        self.br = self.add_variable("br", shape=[1, self.output_dim])
        self.bh = self.add_variable("bh", shape=[1, self.output_dim])
    
    
    # main function to be called 
    def call(self, S, X):
        
        # compute components of LSTM layer output (note H uses a separate activation function)
        Z = self.trans1(tf.add(tf.add(tf.matmul(X,self.Uz), tf.matmul(S,self.Wz)), self.bz))
        G = self.trans1(tf.add(tf.add(tf.matmul(X,self.Ug), tf.matmul(S, self.Wg)), self.bg))
        R = self.trans1(tf.add(tf.add(tf.matmul(X,self.Ur), tf.matmul(S, self.Wr)), self.br))
        
        H = self.trans2(tf.add(tf.add(tf.matmul(X,self.Uh), tf.matmul(tf.multiply(S, R), self.Wh)), self.bh))
        
        # compute LSTM layer output
        S_new = tf.add(tf.multiply(tf.subtract(tf.ones_like(G), G), H), tf.multiply(Z,S))
        
        return S_new

#%% Fully connected (dense) layer - modification of Keras layer class



   
class DenseLayer(tf.keras.layers.Layer):
    
    # constructor/initializer function (automatically called when new instance of class is created)
    def __init__(self, output_dim, input_dim, transformation=None):
        
        # create an instance of a Layer object (call initialize function of superclass of DenseLayer)
        super(DenseLayer,self).__init__()
        self.output_dim = output_dim
        self.input_dim = input_dim
        
        ### define dense layer parameters (use Xavier initialization)
        # w vectors (weighting vectors for output of previous layer)
        self.W = self.add_variable("W", shape=[self.input_dim, self.output_dim], initializer = tf.contrib.layers.xavier_initializer())
        
        # bias vectors
        self.b = self.add_variable("b", shape=[1, self.output_dim])
        
        if transformation:
            if transformation == "tanh":
                self.transformation = tf.tanh
            elif transformation == "relu":
                self.transformation = tf.nn.relu
            elif transformation == "xsig":
                self.transformation = tf.sigmoid
        else:
            self.transformation = transformation
    
    
    # main function to be called 
    def call(self,X):
        '''Compute output of a dense layer for a given input X 

        Args:                        
            X: input to layer            
        '''
        # compute dense layer output
        S = tf.add(tf.matmul(X, self.W), self.b)
                
        if self.transformation:
            if self.transformation == "xsig":
                S = S*self.transformation(S)
            else:
                S = self.transformation(S)
        return S
    

#%% Neural network architecture used in DGM - modification of Keras Model class



    
class DGMNet(tf.keras.Model):
    
    # constructor/initializer function (automatically called when new instance of class is created)
    def __init__(self,  *inputs , input_dim , output_dim , layer_width, n_layers, transformation=None):
        # create an instance of a Model object (call initialize function of superclass of DGMNet)
        super(DGMNet,self).__init__() 
        if len(inputs) == 0:
            in_dim = input_dim
            self.X_mean = np.zeros([1, in_dim])
            self.X_std = np.ones([1, in_dim])
        else:
            X = np.concatenate(inputs, 1)
            self.X_mean = X.mean(0, keepdims=True)
            self.X_std = X.std(0, keepdims=True)
            
        self.initial_layer = DenseLayer(layer_width, input_dim+1, transformation = "tanh")
        
        # define intermediate LSTM layers
        self.n_layers = n_layers
        self.LSTMLayerList = []
                
        for _ in range(self.n_layers):
            self.LSTMLayerList.append(LSTMLayer(layer_width, input_dim+1))
        
        # define final layer as fully connected with a single output (function value)
        self.final_layer = DenseLayer(output_dim, layer_width, transformation = transformation)
    
    
    # main function to be called  
    def call(self,t,x , y):
        # define input vector as time-space pairs
        X = tf.concat([t,x , y ],1)
        X = (X - self.X_mean)/self.X_std

        # call initial layer
        S = self.initial_layer.call(X)
        
        # call intermediate LSTM layers
        for i in range(self.n_layers):
            S = self.LSTMLayerList[i].call(S,X)
        
        # call final LSTM layers
        result = self.final_layer.call(S)
        Y = tf.split(result, num_or_size_splits= X.shape[1], axis=1)

        return Y


###########################################
class TwoDBFS_NoSlip_DGM:
    # Initialize the class
    def __init__(self, data , Collo, INLET, OUTLET, WALL, INITIAL , mode , AF , dir1 , input_dim ,output_dim , layer_width , n_layers ,  starter_learning_rate = 1.0e-3 , ExistModel=0):
        
        
#         model = TwoDBFS_NoSlip_DGM(XY_c , domain , INLET , OUTLET, WALL, INITIAL, mode  , AF , dir1 ,  input_dim , output_dim , layer_width ,  n_layers , starter_learning_rate , dir1, ExistModel = 0)

        # Count for callback function
        self.count=0
        self.layers = [input_dim + 1] + n_layers*[layer_width] + [output_dim]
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
        self.net_cuvwp = DGMNet( self.t_d, self.x_d, self.y_d,  input_dim=input_dim, output_dim=output_dim, layer_width=layer_width,  n_layers=n_layers ,  transformation=AF)
        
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

        self.loss_WALL = tf.reduce_mean(tf.square(self.u_WALL_pred - self.u_WALL_tf)) + \
        tf.reduce_mean(tf.square(self.v_WALL_pred - self.v_WALL_tf)) + \
        tf.reduce_mean(tf.square(self.p_WALL_pred - self.p_WALL_tf))
        
        
        self.loss_INLET = tf.reduce_mean(tf.square(self.u_INLET_pred - self.u_INLET_tf)) + \
        tf.reduce_mean(tf.square(self.v_INLET_pred - self.v_INLET_tf)) + \
        tf.reduce_mean(tf.square(self.p_INLET_pred - self.p_INLET_tf))
        
        self.loss_OUTLET = tf.reduce_mean(tf.square(self.u_OUTLET_pred - self.u_OUTLET_tf))+ \
        tf.reduce_mean(tf.square(self.v_OUTLET_pred - self.v_OUTLET_tf)) + \
        tf.reduce_mean(tf.square(self.p_OUTLET_pred - self.p_OUTLET_tf))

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
                                                                var_list=self.net_cuvwp.weights,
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
                                                         var_list=self.net_cuvwp.weights )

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

        with open(os.path.join(self.dirname,'model.pickle'), 'wb') as f:
            pickle.dump([uv_weights], f)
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
            start_time = time.time()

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

    def make_output_dir(self):
        if not os.path.exists("checkpoints"):
            os.mkdir("checkpoints")
        dirname = os.path.abspath(os.path.join("checkpoints", datetime.now().strftime("%b-%d-%Y_%H-%M-%S")))
        os.mkdir(dirname)
        return dirname
############################################################
   ############################################################
    def make_output_dir( self):

        text = "DGM_" + self.mode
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
    


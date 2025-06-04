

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


import logging

# from Common import NeuralNet
# from scipy.stats import qmc


from matplotlib.animation import FuncAnimation
import logging
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# Setup GPU for training (use tensorflow v1.9 for CuDNNLSTM)


random.seed(1234)
np.random.seed(1234)

###############################
os.environ["KMP_WARNINGS"] = "FALSE" 
import matplotlib.tri as tri
import seaborn as sns
import matplotlib.animation as mpa
from common import *

def get_training_dataset(path , pINLET , pOUTLET , pWALL , pDomain , pInitial , dist):
    
    data =h5py.File(path , 'r')  # load dataset from matlab

    PP17082023 = np.transpose(data['PP17082023'], axes=range(len(data['PP17082023'].shape) - 1,-1, -1)).astype(np.float32)


    idxinlet = np.where(PP17082023[:,1] == PP17082023[:,1].min())[0]
    INLET = PP17082023[idxinlet,:] 

    idxoutlet = np.where(PP17082023[:,1] == PP17082023[:,1].max())[0]
    OUTLET = PP17082023[idxoutlet,:] 

    idxlWall = np.where(PP17082023[:,2] == PP17082023[:,2].min())[0]
    lWall = PP17082023[idxlWall,:] 

    idxrWall = np.where(PP17082023[:,2] == PP17082023[:,2].max())[0]
    uWall = PP17082023[idxrWall,:] 
    
    WALL = np.concatenate([lWall , uWall],0) 


    idx_initd = np.where(PP17082023[:,0] == PP17082023[:,0].min())[0]
    INITIAL = PP17082023[idx_initd,:] # initial doamin corressponds to all values where t is zero

    domain = np.delete(PP17082023 , np.concatenate([idxinlet , idxoutlet , idxlWall , idxrWall , idx_initd ],0) , 0)  

    np.random.seed(1234)
    
    if dist == "Sobol":
        idxi = generate_sobol_sequence(0 , INLET.shape[0] ,  int(INLET.shape[0] * pINLET)) 
        INLET = INLET[idxi, :]
        idxi = generate_sobol_sequence(0 , OUTLET.shape[0] ,  int(OUTLET.shape[0] * pOUTLET)) 
        OUTLET = OUTLET[idxi, :]
        idxi = generate_sobol_sequence(0 , INITIAL.shape[0] ,  int(INITIAL.shape[0] * pInitial)) 
        INITIAL = INITIAL[idxi, :]
        idxi = generate_sobol_sequence(0 , WALL.shape[0] ,  int(WALL.shape[0] * pWALL)) 
        WALL = WALL[idxi, :]
        idxi = generate_sobol_sequence(0 , domain.shape[0] ,  int(domain.shape[0] * pDomain)) 
        domain = domain[idxi, :]
    else:
        idxi = np.random.choice(INLET.shape[0], int(INLET.shape[0] * pINLET), replace=False)
        INLET = INLET[idxi, :]
        idxi = np.random.choice(OUTLET.shape[0], int(OUTLET.shape[0] * pOUTLET), replace=False)
        OUTLET = OUTLET[idxi, :]
        idxi = np.random.choice(INITIAL.shape[0], int(INITIAL.shape[0] * pInitial), replace=False)
        INITIAL = INITIAL[idxi, :]
        idxi = np.random.choice(WALL.shape[0], int(WALL.shape[0] * pWALL), replace=False)
        WALL = WALL[idxi, :]
        idxi = np.random.choice(domain.shape[0], int(domain.shape[0] * pDomain), replace=False)
        domain = domain[idxi, :]

    #########################################
    return [domain , INLET , OUTLET, WALL, INITIAL , PP17082023.shape[0]]



def plot_dataset(file , WALL , INLET , OUTLET , coll , INITIAL , XY_c , dist):
    
    plt.figure(figsize=(16, 8), dpi=150)
    plt.scatter(WALL[:, 1], WALL[:, 0], label="WALL Points")
    plt.scatter(INLET[:, 1], INLET[:, 0], label="INLET Points")
    plt.scatter(OUTLET[:, 1], OUTLET[:, 0], label="OUTLET Points")
#     plt.scatter(coll[:, 1], coll[:, 0], label="Interior Points")
    plt.scatter(INITIAL[:, 1], INITIAL[:, 0], label="Initial Points")
#     plt.scatter(XY_c[:, 1].detach().numpy(), XY_c[:, 0].detach().numpy(), label="Sensors Points", marker="*")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.legend()
    text = str(dist)+ "_distribution.png"
    plt.title(text)
    plt.savefig( os.path.join(file , text))
    plt.close()
    



def get_testing_dataset(path  , part='PP17082023'):
    data =h5py.File(path , 'r')  # load dataset from matlab
    PP17082023 = np.transpose(data['PP17082023'], axes=range(len(data['PP17082023'].shape) - 1,-1, -1)).astype(np.float32)

    if part == 'all':
          return PP17082023        

    idxinlet = np.where(PP17082023[:,1] == PP17082023[:,1].min())[0]
    INLET = PP17082023[idxinlet,:] 

    idxoutlet = np.where(PP17082023[:,1] == PP17082023[:,1].max())[0]
    OUTLET = PP17082023[idxoutlet,:] 

    idxlWall = np.where(PP17082023[:,2] == PP17082023[:,2].min())[0]
    lWall = PP17082023[idxlWall,:] 

    idxrWall = np.where(PP17082023[:,2] == PP17082023[:,2].max())[0]
    uWall = PP17082023[idxrWall,:] 

    WALL = np.concatenate([lWall , uWall],0) 


    idx_initd = np.where(PP17082023[:,0] == PP17082023[:,0].min())[0]
    INITIAL = PP17082023[idx_initd,:] # initial doamin corressponds to all values where t is zero

    domain = np.delete(PP17082023 , np.concatenate([idxinlet , idxoutlet , idxlWall , idxrWall ],0) , 0)  

    return [INLET , OUTLET , WALL , INITIAL , domain]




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
# matplotlib.rcParams["mpl_toolkits.legacy_colorbar"] = False

from utilities import *
from matplotlib.animation import FuncAnimation
import logging
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# Setup GPU for training (use tensorflow v1.9 for CuDNNLSTM)

os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # CPU:-1; GPU0: 1; GPU1: 0;
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
random.seed(1234)
np.random.seed(1234)
# tf.set_random_seed(1234)
###############################
os.environ["KMP_WARNINGS"] = "FALSE" 
import matplotlib.tri as tri
import seaborn as sns
import matplotlib.animation as mpa

from  TwoD_BFSNS_DGMNet import TwoDBFS_NoSlip_DGM
from TwoD_BFSNS_PINN import TwoD_BFS_No_Slip_PINN

def make_output_dir():

    if not os.path.exists("checkpoints"):
        os.mkdir("checkpoints")
    text = datetime.now().strftime("%b_%d_%Y_%H_%M_%S_%f")
    dirname = os.path.abspath(os.path.join("checkpoints", text))
    os.mkdir(dirname)
    return dirname



path = './noslipwall_02_Z0slice_2D.mat'
pINLET = 0.5
pOUTLET= 0.5
pWALL =  0.05
pDomain = 0.005
pInitial = 0.5

input_dim = 2
output_dim = 3
layer_width = 3 #50 
n_layers = 1

[domain , INLET , OUTLET, WALL, INITIAL , total] = get_training_dataset(path , pINLET , pOUTLET , pWALL , pDomain , pInitial)
XY_c = np.concatenate([domain , WALL, INLET , OUTLET], 0) 



# # Define model
mode = 'M1'
layers = [input_dim + 1] + n_layers*[layer_width] + [output_dim]
#layers = [3,  128 , 128 , 128 , 128 , 128 , 128 ,  2]
AF = 'tanh' #  'xsig(x)'
batch_size= 300 # 600

starter_learning_rate = 1.0e-3
iterations = 40

dir1 = make_output_dir()



###############################################################



print("Using mode: " , mode)
print("neural network: " , layers )
print("collocation Training data size : " ,domain.shape[0], " (" ,str(pDomain*100) , "%)")
print("Wall Training data size : " ,WALL.shape[0], " (" ,str(pWALL*100) , "%)")
print("Initial Training data size : " ,INITIAL.shape[0], " (" ,str(pInitial*100) , "%)")
print("INLET Training data size : " ,INLET.shape[0], " (" ,str(pINLET*100) , "%)")
print("OUTLET Training data size : " ,OUTLET.shape[0], " (" ,str(pOUTLET*100) , "%)")

print("Total training datset size : " ,XY_c.shape[0], " (" ,str((XY_c.shape[0] / total)*100) , "%)")
print("Activation function: " , AF)
print("number of iterations: " , iterations)
print("learning_rates: " , starter_learning_rate)

print("Method desciption : gradual LR set to 1e-3.")
print("Method desciption : " ,  mode , " weighting.")
print("Method desciption : mini batch method is used with batch size" ,  batch_size, " .")

#save_data_to_matlab(os.path.join(model.dirname,'slipwall_02_Z0slice_2D_training.mat') ,coll , INLET , OUTLET , WALL ,INITIAL )

#########################################
N_data = 26006
tstep = 101

#def predict_result(model , test_data , N_data , tstep  , text = 'all'  , stm = False):
part = 'noslipwall_02_Z0slice_2D_innerdomain'
test_data= get_testing_dataset(path   ,  part=part)


def  get_model_result(solver , trainig_data , test_data , layers, mode  ,  input_dim , output_dim , layer_width ,  n_layers , AF , iterations  , tstep , xstep , ExistModel = 0):
    
    [XY_c, domain , INLET, OUTLET, WALL, INITIAL] = trainig_data
    
    if solver == "DGM":
#         layers = [input_dim+1] + 3*[20] + [output_dim]
        model = TwoDBFS_NoSlip_DGM(XY_c , domain , INLET , OUTLET, WALL, INITIAL, mode  , AF , dir1 ,  input_dim , output_dim , layer_width ,  n_layers , starter_learning_rate, ExistModel = 0)
    elif solver == "PINN":
        model = TwoD_BFS_No_Slip_PINN(XY_c, domain  , INLET , OUTLET, WALL, INITIAL , mode ,AF ,  dir1 , layers , starter_learning_rate  , ExistModel = 0)

        #     elif solver == "CRN":
# #         model = cavity_CRN(XY_c , domain , left, INITIAL, layers, mode  , ExistModel = 0)
#     elif solver == "FNO":
# #         model = cavity_FNO(XY_c , domain , left, INITIAL, layers, mode  , ExistModel = 0)
    else :
        print("no such " ,solver ," solver !")
        return False

    start_time = time.time()
    model.print("File directory: " , model.dirname)

#     for index in range(len(learning_rates)):
    model.train (iterations)
#         model.train_mini_batch(epochs , batch_size , iterations[index] ,  learning_rates[index])
    if  solver == "PINN":
        model.train_bfgs()

    model.save_NN()

    ##############################################
    plot_lambda(model)
    plot_layerLoss(model)
    ##############################################

    plot_loss_history2(model)

    ########################################

    #model.train_bfgs(epochs , batch_size)



    [tf , xf , yf , ufa , vfa  , pfa, u_pred , v_pred, p_pred]   = predict_result(model , 
                                                                                     test_data , 
                                                                                     N_data ,
                                                                                     tstep , 
                                                                                     text='domain' , 
                                                                                     stm = False)


    

    ## drawing velocity profile
    xValues = [5.000e-04 , 0.2275, 9.995e-01]
    UVelocity_profile(model , xValues , xf , u_pred)

    u_pred = u_pred.reshape(tstep, N_data)#.reshape(100,100)[0,:]
    v_pred = v_pred.reshape(tstep, N_data)#.reshape(100,100)[0,:]
    p_pred = p_pred.reshape(tstep, N_data)#[1,:].reshape(100,100)[0,:]
    
    ufa = ufa.reshape(tstep, N_data)
    vfa = vfa.reshape(tstep, N_data)
    pfa = pfa.reshape(tstep, N_data)
    
    error_u =  np.abs(ufa - u_pred) # (u - u_pred) / u # np.abs(u - u_pred)
    error_v =  np.abs(vfa - v_pred) # (v - v_pred) / v # np.abs(v - v_pred)
    error_p =  np.abs(pfa - p_pred) # (p - p_pred) / p # np.abs(p - p_pred)
    
    
    ######################################
    x = xf.reshape(tstep,N_data)[0,:]
    y = yf.reshape(tstep,N_data)[0,:]
    t = tf.reshape(tstep,N_data)[:,0].T

    plot_time_profile(model , x , y , t , ufa , u_pred)

#     draw_contourf(rtime , rx , ry , ru , rv , rp, uPINN , vPINN , pPINN , tstep , N_data , model)

    return [[ u_pred , v_pred  , p_pred],[error_u , error_v , error_p] , model.loss_history]



# cfdError = np.zeros(test_data['ufa'].reshape(tstep, xstep , xstep).shape)

solvers = [ "DGM", "PINN" ]#, "GCN" , "FNO"]
results = dict((s, []) for s in solvers)
# results["cfd"].append([[test_data['ufa'].reshape(tstep, xstep , xstep) , test_data['vfa'].reshape(tstep, xstep , xstep) , test_data['pfa'].reshape(tstep, xstep , xstep)] , [cfdError , cfdError, cfdError]])



for solver in solvers:
    result = get_model_result(solver , [XY_c , domain , INLET , OUTLET, WALL , INITIAL] , test_data , layers, mode  ,  input_dim , output_dim , layer_width ,  
                              n_layers , AF  , iterations , tstep , N_data , ExistModel = 0)
    results[solver].append(result)


rtime = test_data[:,0].reshape(tstep, N_data)[:,0]
x = test_data[:,1] .reshape(tstep, N_data)[0,:]
y = test_data[:,2] .reshape(tstep, N_data)[0,:]

ufa = test_data[:,3].reshape(tstep, N_data)
vfa = test_data[:,4].reshape(tstep, N_data)
pfa = test_data[:,5].reshape(tstep, N_data)
    
y_ref =30.0
x_ref =1.0
y = y * y_ref
x = x * x_ref
minmax = [x.min() , x.max()  , y.min() , y.max()]



# x = xf.reshape(tstep,N_data)[0,:]
# y = yf.reshape(tstep,N_data)[0,:]
# t = tf.reshape(tstep,N_data)[:,0].T
# ufa = ufa.reshape(tstep,N_data)
# vfa = vfa.reshape(tstep,N_data)
# pfa = pfa.reshape(tstep,N_data)


# y_ref =1.0
# x_ref =1.0
# y = y * y_ref
# x = x * x_ref
# minmax = [x.min() , x.max()  , y.min() , y.max()]

# data = [u_preda, v_preda , p_preda , ufa, vfa , pfa , error_u ,  error_v ,error_p ]
# titles = ['$u$ (m/s)Pred', '$v$ (m/s)Pred'  , 'Pressure (Pa)Pred' , 
#           '$u$ (m/s)' , '$v$ (m/s)','Pressure (Pa)' ,
#           '$error_u$' , '$error_v$','error_p']


#[tf , xf , yf , ufa , vfa  , pfa, u_preda , v_preda, p_preda] = predict_result(model,  test_data_innerdomain, N_data , tstep ,text='domain' , stm = False)

#save_data_to_matlab(os.path.join(model.dirname,'slipwall_02_Z0slice_2D_testing.mat') ,test_data , 
#                    test_data_inlet , test_data_outlet ,test_data_wall ,test_data )


data = [results['DGM'][0][0][0] , results['DGM'][0][1][0] ,results['DGM'][0][0][1] , results['DGM'][0][1][1] ,results['DGM'][0][0][2] , results['DGM'][0][1][2],
        results['PINN'][0][0][0] , results['PINN'][0][1][0],results['PINN'][0][0][1] ,results['PINN'][0][1][1] , results['PINN'][0][0][2] ,results['PINN'][0][1][2]]
#        ]

titles = ["U_DGM", "U_DGM_ERROR" ,"V_DGM" , "V_DGM_ERROR", "P_DGM", "P_DGM_ERROR"  ,
          "U_PINN", "U_PINN_ERROR" ,"V_PINN", "V_PINN_ERROR" ,"P_PINN" , "P_PINN_ERROR"]
#           "U_LSTM", "U_LSTM_ERROR" ,"V_LSTM", "V_LSTM_ERROR" ,"P_LSTM" , "P_LSTM_ERROR"]
          
nrows_ncols = (2,6)
# nrows_ncols = ( 3,3)

values = [100 , 75 , 50 , 25 , 0]
for index in values:
    file  = os.path.join(dir1,'tricontourf_' +str(index)+ '.png')
    fig, grid, pcfsets, kwargs = grid_contour_plots(data, nrows_ncols, titles, x, y ,index ,file)     



def plot_loss_history(path , loss_history):

    fig, ax = plt.subplots()
    fig.set_size_inches([15,8])
    for key in loss_history:
#         print("Final loss %s: %e" % (key, loss_history[key][-1]))
        ax.semilogy(loss_history[key][-1], label=key)
    ax.set_xlabel("epochs", fontsize=15)
    ax.set_ylabel("loss", fontsize=15)
    ax.tick_params(labelsize=15)
    ax.legend()
    plt.savefig(path)

    
loss_history = dict((s, []) for s in solvers)

for solver in solvers:
    if(results[solver][0]):
        loss_history[solver].append(results[solver][0][2]['Total_loss'])
        
loss_history = {k: v for k, v in loss_history.items() if v}
plot_loss_history(os.path.join(dir1,'loss_history.png') , loss_history)





ani = FuncAnimation(fig, update_contourf, frames=len(rtime), fargs=([x]*np.prod(nrows_ncols),  
                                                                [y]*np.prod(nrows_ncols), minmax ,data,  [ax for ax in grid], 
                                                                pcfsets, kwargs),  interval=50,
                    blit=False, repeat=False , save_count=sys.maxsize)

FFwriter = mpa.FFMpegWriter(fps=30, codec="libx264")     
writergif = PillowWriter(fps=30)
ani.save(os.path.join(dir1,'result.mp4') , writer=FFwriter)


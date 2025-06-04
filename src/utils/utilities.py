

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


from matplotlib.animation import FuncAnimation
import logging
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# Setup GPU for training (use tensorflow v1.9 for CuDNNLSTM)

os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # CPU:-1; GPU0: 1; GPU1: 0;
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
random.seed(1234)
np.random.seed(1234)

###############################
os.environ["KMP_WARNINGS"] = "FALSE" 
import matplotlib.tri as tri
import seaborn as sns
import matplotlib.animation as mpa

################################################################################################
def make_output_dir():

    if not os.path.exists("checkpoints"):
        os.mkdir("checkpoints")
    text = datetime.now().strftime("%b_%d_%Y_%H_%M_%S_%f")
    dirname = os.path.abspath(os.path.join("checkpoints", text))
    os.mkdir(dirname)
    return dirname

################################################################################################
def plot_error_over_time(tstep , N_data , ufw , vfw , pfw , u_predw , v_predw , p_predw ,fileName  , model):
    
    ufw = ufw.reshape(tstep, N_data)
    vfw = vfw.reshape(tstep, N_data)
    pfw = pfw.reshape(tstep, N_data)

    u_predw = u_predw.reshape(tstep, N_data)
    v_predw = v_predw.reshape(tstep, N_data)
    p_predw = p_predw.reshape(tstep, N_data)

    ufwError = []
    vfwError = []
    pfwError = []

    for index in range(tstep):
        ufwError.append(lp_error(u_predw[index,:] , ufw[index,:] ,
                                 ("MSE U at time step:" + str(index)) , model ,2, False))
    for index in range(tstep):
        vfwError.append(lp_error(v_predw[index,:] , vfw[index,:] ,
                                 ("MSE V at time step:" + str(index)) , model,2, False))
    for index in range(tstep):
        pfwError.append(lp_error(p_predw[index,:] , pfw[index,:] ,
                                 ("MSE P at time step:" + str(index)) , model,2, False))

    draw_error(ufwError , vfwError , pfwError , fileName)


## drawing velocity profile
def UVelocity_profile(model , xValues , xf , u_preda):

    U = 0.2; #average velocity [m/s] (inlet velocity) 
    D = 0.015; #diameter [m]

    R = D/2.0; #radius [m]
    drR = R/100;

    n = 101
    timeStep = 0

    colors = ['b' , 'c' , 'm' , 'y' , 'k' , 'w']
    #xValues = [0.2275]
    fig_2 = plt.figure(2)
    ax = fig_2.add_subplot(1, 1, 1)
    rR = np.linspace(0 , R , n)

    uxR = 2*U*(1-rR**2 / R**2); # fully developed laminar vel. profile


    ax.plot(uxR ,-rR,'g-.', label='$\mathcal{u}_{profile}$')
    ax.plot(uxR ,rR ,  'g-.')

    #Drawing 6 predicted velocity profiles
    for index in range(len(xValues)):
        vIdx = np.where(xf[:,] == xValues[index])[0]
        u0p = u_preda[vIdx]
        rR = np.linspace(0 , R , u0p.shape[0])
        ax.plot(u0p ,-rR, colors[index] , label='$\mathcal{{Ux=}}_{{{}}}$'.format(xValues[index]))
        ax.plot(u0p ,rR , colors[index])

    #ax.set_yscale('log')
    ax.set_xlim([uxR.min(), uxR.max()])
    ax.set_ylim([-rR.max(), rR.max()])
    ax.set_xlabel('Ux [m/s]')
    ax.set_ylabel('radius [m]')
    plt.legend()
    plt.tight_layout()
    text = 'vProfile.png' 
    plt.savefig(os.path.join(model.dirname,text))
    plt.close("all")
    
##########################################################
def plot_loss_history2(model):
    ## Loss ##

    fig_2 = plt.figure(2)
    ax = fig_2.add_subplot(1, 1, 1)
    ax.plot(model.loss_res_log, label='$\mathcal{L}_{r}$')
    ax.plot(model.loss_INITIAL_log, label='$\mathcal{L}_{u_{INITIAL}}$')
    ax.plot(model.loss_INLET_log, label='$\mathcal{L}_{u_{INLET}}$')
    ax.plot(model.loss_OUTLET_log, label='$\mathcal{L}_{u_{OUTLET}}$')

    ax.set_yscale('log')
    ax.set_xlabel('iterations')
    ax.set_ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    text = 'logLoss.png' 
    plt.savefig(os.path.join(model.dirname,text))
    plt.close("all")
    #######################
    
def plot_lambda(model):
    ## Adaptive Constant
    adaptive_constant_INITIAL = model.adpative_constant_INITIAL_log
    adaptive_constant_INLET = model.adpative_constant_INLET_log
    adaptive_constant_OUTLET = model.adpative_constant_OUTLET_log

    fig_3 = plt.figure(3)
    ax = fig_3.add_subplot(1, 1, 1)
    ax.plot(adaptive_constant_INITIAL, label='$\lambda_{u_{INITIAL}}$')
    ax.plot(adaptive_constant_INLET, label='$\lambda_{u_{INLET}}$')
    ax.plot(adaptive_constant_OUTLET, label='$\lambda_{u_{OUTLET}}$')

    ax.set_xlabel('iterations')
    plt.legend()
    plt.tight_layout()
    text = 'lambda.png' 
    plt.savefig(os.path.join(model.dirname,text))
    plt.close("all")
    
def plot_layerLoss(model):
    ## Gradients #

    num_hidden_layers = len(model.layers) -1
    cnt = 1
    fig_4 = plt.figure(4, figsize=(13, 6))
    for j in range(num_hidden_layers):
        ax = plt.subplot(1, num_hidden_layers, cnt)
        ax.set_title('Layer {}'.format(j + 1))
        ax.set_yscale('symlog')
        gradients_res = model.dict_gradients_res_layers['layer_' + str(j + 1)][-1]
        gradients_INITIAL = model.dict_gradients_INITIAL_layers['layer_' + str(j + 1)][-1]
        gradients_INLET = model.dict_gradients_INLET_layers['layer_' + str(j + 1)][-1]
        gradients_OUTLET = model.dict_gradients_OUTLET_layers['layer_' + str(j + 1)][-1]

        sns.distplot(gradients_res, hist=False,kde_kws={"shade": False},norm_hist=True, 
                     label=r'$\nabla_\theta \mathcal{L}_r$')
        sns.distplot(gradients_INITIAL, hist=False,kde_kws={"shade": False},norm_hist=True, 
                     label=r'$\nabla_\theta \mathcal{L}_{u_{INITIAL}}$')

        sns.distplot(gradients_INLET, hist=False,kde_kws={"shade": False},norm_hist=True, 
                     label=r'$\nabla_\theta \mathcal{L}_{u_{INLET}}$')
        sns.distplot(gradients_OUTLET, hist=False,kde_kws={"shade": False},norm_hist=True, 
                     label=r'$\nabla_\theta \mathcal{L}_{u_{OUTLET}}$')

        #ax.get_legend().remove()
        ax.set_xlim([-1.0, 1.0])
        #ax.set_ylim([0, 150])
        cnt += 1
    #handles, labels = ax.get_legend_handles_labels()
    plt.legend(loc='best', bbox_to_anchor=(0.01, -0.1),  shadow=False, ncol=4)

    #fig_4.legend(handles, labels, loc="upper right",bbox_to_anchor=(0.35, -0.01),borderaxespad=0, 
    #             bbox_transform=fig_4.transFigure, ncol=2)
    #plt.legend()
    text = 'layerLoss.png' 
    plt.savefig(os.path.join(model.dirname,text) , bbox_inches='tight')
    plt.close("all")
    
###############################################################

def plot_time_profile(model ,N ,  t , x , ufa , u_preda):
    
    idx_t0 = 20
    idx_t1 = 70
    dt = t[idx_t1] - t[idx_t0]

    idx_x = np.random.choice(x.shape[1], N, replace=False) 
    x0 = x[idx_x]
    u0 = ufa[idx_t0:idx_t0+1,idx_x].T

    ####### Row 1: h(t,x) slices ##################    
    gs1 = gridspec.GridSpec(1, 2)
    gs1.update(top=1-1/2-0.05, bottom=0.15, left=0.15, right=0.85, wspace=0.5)

    ax = plt.subplot(gs1[0, 0])
    ax.plot(x,ufa[idx_t0,:], 'b-', linewidth = 2) 

    ax.plot(x0, u0, 'rx', linewidth = 2, label = 'Data')      
    ax.set_xlabel('$x$')
    ax.set_ylabel('$u(t,x)$')    
    ax.set_title('$t = %.2f$' % (t[idx_t0]), fontsize = 10)
    ax.set_xlim([x.min()-0.1, x.max()+0.1])
    ax.legend(loc='upper center', bbox_to_anchor=(0.7, -0.3), ncol=2, frameon=False)


    ax = plt.subplot(gs1[0, 1])
    ax.plot(x,ufa[idx_t1,:], 'b-', linewidth = 2, label = 'Exact') 
    ax.plot(x, u_preda[idx_t1,:], 'r--', linewidth = 2, label = 'Prediction')      
    ax.set_xlabel('$x$')
    ax.set_ylabel('$u(t,x)$')    
    ax.set_title('$t = %.2f$' % (t[idx_t1]), fontsize = 10)    
    ax.set_xlim([x.min()-0.1, x.max()+0.1])
    ax.legend(loc='upper center', bbox_to_anchor=(0.1, -0.3), ncol=2, frameon=False)

    plt.tight_layout()
    plt.savefig(os.path.join(model.dirname,'time_profile.png'), dpi=300 , bbox_inches='tight')
    plt.close("all" , )

# savefig('./figures/AC')  

# CREATE FIGURE AND AXIS
###############################################################

def postProcess2(dirname ,  result, s=2, alpha=0.5, marker='o'):

    [tf , xf , yf , ufa , vfa  , pfa, u_preda , v_preda, p_preda] = result
    
    y = [u_preda, v_preda , p_preda , ufa, vfa , pfa ]
    title = ['$u$ (m/s)Pred', '$v$ (m/s)Pred'  , 'Pressure (Pa)Pred' , 
             '$u$ (m/s)' , '$v$ (m/s)','Pressure (Pa)']
    nrows=2
    ncols=3
    
    fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=(7, 4))
    fig.subplots_adjust(hspace=0.2, wspace=0.2)

    for i in range(nrows):
        for j in range(ncols):
            cf = ax[j, i].scatter(xf, yf, c=y[3*i+j], alpha=alpha-0.1,
                                  edgecolors='none', cmap='rainbow', marker=marker, s=int(s))
            ax[j, i].axis('square')
            for key, spine in ax[0, 0].spines.items():
                if key in ['right','top','left','bottom']:
                    spine.set_visible(False)
            ax[j, i].set_xticks([])
            ax[j, i].set_yticks([])
            ax[j, i].set_xlim([xf.min(), xf.max()])
            ax[j, i].set_ylim([yf.min(), yf.max()])
            # cf.cmap.set_under('whitesmoke')
            # cf.cmap.set_over('black')
            ax[j, i].set_title(r'%s'%(title[3*i+j]))
            fig.colorbar(cf, ax=ax[j, i], fraction=0.046, pad=0.04)
            
    plt.savefig(dirname, dpi=300)
    plt.close('all')
    
##################################################

def scatter_plot(model , x , y , data , titles ,nrows_ncols , timeStep_list ,  fontsize=8, labelsize=8):
    
    for index in timeStep_list: 
        fig = plt.figure()
        grid = ImageGrid(fig, 111, direction="row", nrows_ncols=nrows_ncols,
                         label_mode="1", axes_pad=0.5, share_all=False, cbar_mode="each",
                         cbar_location="right", cbar_size="5%", cbar_pad=0.0)

        # CREATE ARGUMENTS DICT FOR CONTOURPLOTS
        minmax_list = []
        kwargs_list = []
        for d in data:
            minmax_list.append([np.min(d[index,:]), np.max(d[index,:])])
            kwargs_list.append(dict(cmap="coolwarm", vmin=minmax_list[-1][0], vmax=minmax_list[-1][1]))

        # CREATE PLOTS
        for ax, z, kwargs, minmax, title in zip(grid, data, kwargs_list, minmax_list, titles):

            pcf = [ax.scatter(x, y, c=z[index,:], alpha=0.4, edgecolors='none', 
                              marker='o', s=int(2), **kwargs)]
            cb = ax.cax.colorbar(pcf[0],  extend='neither', ticks=np.linspace(np.min(z[index,:]),
                                                                              np.max(z[index,:]),5) , 
                                 spacing='proportional', shrink=0.7, format='%.2e')
            ax.cax.tick_params(labelsize=labelsize)
            ax.set_title(title, fontsize=fontsize, pad=10)
            ax.set_xlim([x.min(), x.max()])
            ax.set_ylim([y.min(), y.max()])
            ax.set_ylabel("y/R", labelpad=15, fontsize=fontsize, rotation="horizontal")
            ax.set_xlabel("x", fontsize=fontsize)
            ax.tick_params(labelsize=fontsize)
            ax.set_aspect("equal")

        fig.set_size_inches(10,10,True)
        fig.subplots_adjust(left=0, bottom=0, right=0.1, top=1, wspace=None, hspace=None)
        plt.tight_layout()
        plt.savefig(os.path.join(model.dirname,'scatter_'+ str(index) + '.png'), dpi=300 , bbox_inches='tight')
        plt.close("all", )


###################################################
def update_contourf(i, xs, ys, minmax , data, axis, pcfsets, kwargs):

    list_of_collections = []
    npts = 1000 #len(xs)
    xi = np.linspace(minmax[0], minmax[1] , npts)
    yi = np.linspace(minmax[2], minmax[3] , npts)
    
    for x, y, z, ax, pcfset, kw in zip(xs, ys, data, axis, pcfsets, kwargs):
        
        #for tp in pcfset[0].collections:
        #    tp.remove()
        #pcfset[0] = ax.tricontourf(x, y, z[i,:], **kw)
        #list_of_collections += pcfset[0].collections
        
        triang = tri.Triangulation(x, y)
        interpolator = tri.LinearTriInterpolator(triang,  z[i,:])
        Xi, Yi = np.meshgrid(xi, yi)
        zi = interpolator(Xi, Yi)

        pcfset[0] = ax.pcolormesh(xi, yi, zi, shading='gouraud' , **kw) # shading='gouraud' ,
        list_of_collections.append(pcfset[0])

    return list_of_collections

def grid_contour_plots(data, nrows_ncols, titles, x, y, timeStp , dirname , fontsize=6.5, labelsize=6.5):
    
    # CREATE FIGURE AND AXIS
    npts = 1000
    fig = plt.figure()
    xi = np.linspace(x.min(),x.max(),npts)
    yi = np.linspace(y.min(),y.max(),npts)
    
    grid = ImageGrid(fig, 111, direction="row", nrows_ncols=nrows_ncols, 
                     label_mode="1", axes_pad=0.66, share_all=False, 
                     cbar_mode="each", cbar_location="right", 
                     cbar_size="5%", cbar_pad=0.0)

    # CREATE ARGUMENTS DICT FOR CONTOURPLOTS
    minmax_list = []
    kwargs_list = []
    for d in data:
        minmax_list.append([np.min(d[timeStp,:]), np.max(d[timeStp,:])])
        kwargs_list.append(dict(cmap="coolwarm", vmin=minmax_list[-1][0], vmax=minmax_list[-1][1]))

    # CREATE PLOTS
    pcfsets = []
    for ax, z, kwargs, minmax, title in zip(grid, data, kwargs_list, minmax_list, titles):

        #pcf = [ax.tricontourf(x, y, z[0,:], **kwargs)]
        #pcfsets.append(pcf)
        
        triang = tri.Triangulation(x, y)
        interpolator = tri.LinearTriInterpolator(triang,  z[timeStp,:])
        Xi, Yi = np.meshgrid(xi, yi)
        zi = interpolator(Xi, Yi)

        pcf = [ax.pcolormesh(xi, yi, zi,  shading='gouraud' , **kwargs)] #shading='gouraud' ,
        pcfsets.append(pcf)
        cb = ax.cax.colorbar(pcf[0], ticks=np.linspace(minmax[0],minmax[1],4),  format='%.1e')
        ax.cax.tick_params(labelsize=labelsize)
        ax.set_title(title, fontsize=fontsize, pad=7)
        ax.set_ylabel("y", labelpad=labelsize, fontsize=fontsize, rotation="horizontal")
        ax.set_xlabel("x", fontsize=fontsize)
        ax.tick_params(labelsize=labelsize)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
        ax.set_aspect("equal")
        
    fig.set_size_inches(20,20,True)
    fig.subplots_adjust(left=0.7, bottom=0, right=2.2, top=1, wspace=None, hspace=None)
    plt.tight_layout()
    plt.savefig(dirname, dpi=300 , bbox_inches='tight')
    plt.close("all" , )
    return fig, grid, pcfsets, kwargs_list

#########################################################
def draw_contourf(t , x , y , data , model):

    y_ref =10.0
    x_ref =1.0
    y = y * y_ref
    x = x * x_ref
    minmax = [x.min() , x.max()  , y.min() , y.max()]
    
    #data = [u_pred, v_pred , p_pred ,u, v , p ,error_u, error_v  , error_p ]
    titles = ["u_pinn", "v_pinn" ,"p_pinn" , "u_cfd", "v_cfd", "p_cfd"  ,"error_u", "error_v" , "error_p"]
    nrows_ncols = (3,3)
    values = [100 , 75 , 50 , 25 , 0]
    for index in values:
        file  = os.path.join(model.dirname,'tricontourf_' +str(index) +'.png')
        fig, grid, pcfsets, kwargs = grid_contour_plots(data, nrows_ncols, titles, x, y ,index ,file)     

    ani = FuncAnimation(fig, update_contourf, frames=len(t), fargs=([x]*np.prod(nrows_ncols), 
                                                                    [y]*np.prod(nrows_ncols), minmax ,
                                                                    data, 
                                                                    [ax for ax in grid], 
                                                                    pcfsets, kwargs), 
                        interval=50, blit=False, repeat=False , save_count=sys.maxsize)

    FFwriter = mpa.FFMpegWriter(fps=30, codec="libx264")     
    writergif = PillowWriter(fps=30)
    ani.save(os.path.join(model.dirname,'result.mp4') , writer=FFwriter)
    
#########################################################################

def get_testing_dataset(path ,  part='noslipwall_02_Z0slice_2D_innerdomain'):
    data =h5py.File( path, 'r')  # load dataset from matlab
    if (part == 'all'):
        WALLall = np.transpose(data['noslipwall_02_Z0slice_2D_wall'],
                               axes=range(len(data['noslipwall_02_Z0slice_2D_wall'].shape) - 1, -1, -1)).astype(np.float32)
        domain = np.transpose(data['noslipwall_02_Z0slice_2D_innerdomain'],
                              axes=range(len(data['noslipwall_02_Z0slice_2D_innerdomain'].shape) - 1, -1, -1)).astype(np.float32)
        
        inlet = np.transpose(data['noslipwall_02_Z0slice_2D_inlet'], 
                             axes=range(len(data['noslipwall_02_Z0slice_2D_inlet'].shape) - 1, -1, -1)).astype(np.float32)
        outlet = np.transpose(data['noslipwall_02_Z0slice_2D_outlet'], 
                              axes=range(len(data['noslipwall_02_Z0slice_2D_outlet'].shape) - 1, -1, -1)).astype(np.float32)
        
        XY_c = np.vstack([domain , WALLall , inlet , outlet])
    else:
        XY_c = np.transpose(data[part], axes=range(len(data[part].shape) - 1, -1, -1)).astype(np.float32)
    
    return XY_c


def relative_error(pred, exact , text , model , printTxt = False):
    num = np.mean((pred - exact)**2)
    denum = np.mean(exact**2) 
    if (denum == 0.0):
        denum = 1.0
    result = (num / denum)
    if(printTxt):
        model.print("%s : %5.3e" %(text , result))
    return result
###################################################

def lp_error(pred, exact , text, model , p , printTxt = False): 
    num = np.linalg.norm((pred - exact) , p)
    denum = np.linalg.norm((exact) , p)
    if (denum == 0.0):
        denum = 1.0
    result =  num / denum
    if(printTxt):
        model.print("%s : %5.3e" %(text , result))
    return result

#############################################
def save_to_matlab(t , x , y , ucfd , vcfd, pcfd , upinn , vpinn , ppin , fileName='result.mat'):
    data_all=np.hstack([t , x , y , ucfd , upinn , vcfd , vpinn , pcfd, ppin])
    data_all = data_all[np.argsort(data_all[:, 0])]
    pdata_all = pd.DataFrame(data = data_all,
                             columns=["t", "x", "y", "ucfd", "upinn" , "vcfd" , "vpinn" , "pcfd" ,"ppin"])
    scipy.io.savemat(fileName , {'struct':pdata_all.to_dict("list")})
    

def save_data_to_matlab(fileName , collm , INLETm , OUTLETm , WALLm ,INITIALm):
    collm = pd.DataFrame(data = collm,columns=["t", "x", "y", "u", "v" , "p"])

    INLETm = pd.DataFrame(data = INLETm,columns=["t", "x", "y", "u", "v" , "p"])

    OUTLETm = pd.DataFrame(data = OUTLETm,columns=["t", "x", "y", "u", "v" , "p"])

    WALLm = pd.DataFrame(data = WALLm, columns=["t", "x", "y", "u", "v" , "p"])

    INITIALm = pd.DataFrame(data = INITIALm, columns=["t", "x", "y", "u", "v" , "p"])

    scipy.io.savemat(fileName , {'struct':[collm.to_dict("list"),INLETm.to_dict("list"),
                                           OUTLETm.to_dict("list"),
                                           WALLm.to_dict("list") ,
                                           INITIALm.to_dict("list")]} )

#############################################################################################

def predict_result(model , XY_c , N_data , tstep  , text = 'all'  , stm = False):
    
    model.print("\nPredicting nn solution")
    #[[tfa , xfa , yfa , ufa , vfa  , pfa] = test_data
    tfa = XY_c[:,0].flatten()[:, None] # test_data[0]
    xfa = XY_c[:,1].flatten()[:, None] #test_data[1]
    yfa = XY_c[:,2].flatten()[:, None] #test_data[2]
    ufa = XY_c[:,3].flatten()[:, None] #test_data[3]
    vfa = XY_c[:,4].flatten()[:, None] #test_data[4]
    pfa = XY_c[:,5].flatten()[:, None] #test_data[5]
    ############################################
    u_preda, v_preda , p_preda = model.predict(tfa , xfa , yfa)
    #########################################
    
    model.print("\n Relative ERROR:")
    relative_error(u_preda , ufa , (text + " U velocity ") , model , True)
    relative_error(v_preda , vfa , (text + " V velocity ") , model , True)
    relative_error(p_preda , pfa , (text + " P Pressure ") , model , True)

    model.print("\n Relative l2 error")

    lp_error(u_preda , ufa, (text + " U velocity ") , model, 2 , True)
    lp_error(v_preda , vfa, (text + " V velocity ") , model, 2 , True)
    lp_error(p_preda , pfa, (text + " P Pressure ") , model, 2 , True)

    model.print("\n Relative l1 error")

    lp_error(u_preda , ufa, (text + " U velocity ") , model, 1, True)
    lp_error(v_preda , vfa, (text + " V velocity ") , model, 1, True)
    lp_error(p_preda , pfa, (text + " P Pressure ") , model, 1, True)
    
    if stm:
        file = text + "_result.mat"
        save_to_matlab(tfa , xfa , yfa , ufa , vfa, pfa , u_preda , v_preda , p_preda ,fileName = os.path.join(model.dirname,file))
    
    file = text + ".png"
    plot_error_over_time(tstep , N_data , ufa , vfa , pfa , u_preda , v_preda  , p_preda ,
                         os.path.join(model.dirname,file) , model)

    #if ( text == 'all'):
    return [tfa , xfa , yfa , ufa , vfa  , pfa, u_preda , v_preda  , p_preda]
    #return
    
#############################################################################################

def get_training_dataset(path , pINLET , pOUTLET , pWALL , pDomain , pInitial):
    
    data =h5py.File(path , 'r')  # load dataset from matlab
    WALL = np.transpose(data['noslipwall_02_Z0slice_2D_wall'],
                        axes=range(len(data['noslipwall_02_Z0slice_2D_wall'].shape) - 1,-1, -1)).astype(np.float32)

    domain = np.transpose(data['noslipwall_02_Z0slice_2D_innerdomain'],
                          axes=range(len(data['noslipwall_02_Z0slice_2D_innerdomain'].shape) - 1,-1, -1)).astype(np.float32)
    
    INLET = np.transpose(data['noslipwall_02_Z0slice_2D_inlet'], 
                         axes=range(len(data['noslipwall_02_Z0slice_2D_inlet'].shape) - 1,-1, -1)).astype(np.float32)
        
    OUTLET = np.transpose(data['noslipwall_02_Z0slice_2D_outlet'], 
                          axes=range(len(data['noslipwall_02_Z0slice_2D_outlet'].shape) - 1,-1, -1)).astype(np.float32)
    
    total = INLET.shape[0] + OUTLET.shape[0] + domain.shape[0] +  WALL.shape[0] 
    
    np.random.seed(1234)

    # initial domain ux is 0.2 and other values are zero. FOr wall, all values are zero
    
    idx_initd = np.where(domain[:,0] == domain[:,0].min())[0]
    INITIALd = domain[idx_initd,:] # initial doamin corressponds to all values where t is zero

    idx_initw = np.where(WALL[:,0] == WALL[:,0].min())[0]
    INITIALw = WALL[idx_initw,:] # initial doamin corressponds to all values where t is zero

    idx_initi = np.where(INLET[:,0] == INLET[:,0].min())[0]
    INITIALi = INLET[idx_initi,:] # initial doamin corressponds to all values where t is zero

    idx_inito = np.where(OUTLET[:,0] == OUTLET[:,0].min())[0]
    INITIALo = OUTLET[idx_inito,:] # initial doamin corressponds to all values where t is zero

    #random selection of training data
    INITIAL = np.concatenate([INITIALd ],0)# , INITIALi , INITIALo , INITIALw],0)
    
    #INLET = np.delete(INLET , idx_initi , 0)  
    #OUTLET = np.delete(OUTLET , idx_inito  , 0)  
    #domain = np.delete(domain , idx_initd , 0)  
    #WALL = np.delete(WALL , idx_initw , 0)  
    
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
    return [domain , INLET , OUTLET, WALL, INITIAL , total]
################################################################

def draw_error(ufwError , vfwError , pfwError , fileName):
    
    fig_2 = plt.figure(2)
    ax = fig_2.add_subplot(1, 1, 1)
    ax.plot(ufwError, label='$\mathcal{u}_{error}$')
    ax.plot(vfwError, label='$\mathcal{v}_{error}$')
    ax.plot(pfwError, label='$\mathcal{p}_{error}$')

    #ax.set_yscale('log')
    ax.set_xlabel('time')
    ax.set_ylabel('$Rel_{L2}$')
    plt.legend()
    #plt.tight_layout()
    plt.savefig(fileName)
    plt.close("all")
    
    
def plot_time_profile(model , x , y , time , u , uPINN):
    #def plot_time_profile(model ,N ,  t , x , ufa , u_preda):
    N = 70
    timeStp = [20 , 50 , 99 ]
    idx_x = np.random.choice(x.shape[0], N, replace=False) 
    x0 = x[idx_x]

    ####### Row 1: h(t,x) slices ##################    
    gs1 = gridspec.GridSpec(1, 3)
    gs1.update(top=0.85, bottom=0.25, left=0.05, right=0.95, wspace=0.75 , hspace=0.5)

    text = ['Data'  , 'Exact' , 'Precition']
    color = ['rx' , 'r--' , 'b-']
    for j in range(len(timeStp)):
        ax = plt.subplot(gs1[0, j])
        ax.plot(x,u[timeStp[j],:], 'g-.', linewidth = 1 ,  label = 'Exact') 
        
        u0 = u[timeStp[j]:timeStp[j] + 1 , idx_x ].T
        ax.plot(x0, u0, 'rx', linewidth = 1, label = 'Data') 
        ax.plot(x, uPINN[timeStp[j],:], 'b.', linewidth = 1 , label = 'Precition') 


        ax.set_ylabel('$u(t,x)$')    
        ax.set_title('$t = %.2f$ ' % (time[timeStp[j]]), fontsize = 10)
        ax.set_xlim([x.min()-0.1, x.max()+0.1])
        ax.set_xlabel('$x$')
        if(j == 1):
            plt.legend(loc='upper center', bbox_to_anchor=(0.3, -0.1), ncol=3, frameon=False)

    plt.tight_layout()
    plt.savefig(os.path.join(model.dirname,'time_profile.png'), dpi=300 , bbox_inches='tight')
    plt.close("all" , )
    




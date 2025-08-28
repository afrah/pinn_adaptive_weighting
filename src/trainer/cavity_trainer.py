import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.cavity_dataset import CavityDatasetFromFile
from src.trainer.base_trainer import PINNSolver
from src.trainer import cavity_train
from src.utils.contour_plot import ContourPlotter
from src.utils.error_metrics import lp_error
from src.utils.logger import Logging
from src.utils.plot_loss import plot_loss_history_dict

output_dim = 3
input_dim = 3
hidden_dim = 50
network = [input_dim, hidden_dim, hidden_dim, hidden_dim, output_dim]

CHECKPOINT_PATH="./checkpoints/cavity"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

log_path = CHECKPOINT_PATH
logger = Logging(log_path)

config = {
    "batch_size": 128,
    "epochs": 60000,
    "lr": 0.0001,
    "seed": 1,
    "print_every": 4000,
    "update_weight_every": 1,
    "log_path": CHECKPOINT_PATH,
    "network": network,
    "activation": "bspline",  # options: tanh , bspline
    "device": DEVICE,
    "loss_list": ["phy", "left", "right", "bottom", "up", "initial", "sensors"],
    "weighting": "ConFIG",  # options: "RBA", "Fixed", "SA", "LRA" , "Grad_norm", "ConFIG", "SOAP"
    # ConFIG-specific parameters
    "beta1": 0.9,
    "beta2": 0.99,
    "eps": 1e-8,
    "momentum_update_freq": 2,
}





data_file = "./datasets/cavity.mat"

obj = CavityDatasetFromFile(data_file, DEVICE)
train_dataloader = obj.__getitem__()


solver = PINNSolver(logger, config, data=train_dataloader).to(DEVICE)


# Update optimizer initialization to handle SOAP
if config["weighting"] == "ConFIG":
    
    """Setup ConFIG optimizer with proper loss functions."""
    from src.optimizers.config import ConFIGOptimizer
    from src.trainer.cavity_train_config import create_loss_functions
    # Create loss functions for ConFIG
    loss_functions = create_loss_functions(solver)
    
    # Initialize ConFIG optimizer
    solver.optimizer = ConFIGOptimizer(
        solver.parameters(),
        loss_functions=loss_functions, 
        lr=config["lr"],
        beta1=config["beta1"],
        beta2=config["beta2"],
        eps=config["eps"],
        config_eps=config.get("config_eps", 1e-8),
        momentum_update_freq=config["momentum_update_freq"]
    )   
    
elif config["weighting"] == "SOAP":
    from src.optimizers.soap import SOAPOptimizer
    solver.optimizer = SOAPOptimizer(
        filter(lambda p: p.requires_grad, solver.parameters()),
        lr=config["lr"],
        beta1=config["beta1"],
        beta2=config["beta2"],
        eps=config["eps"],
        update_freq=config["momentum_update_freq"]
    )
else:
    solver.optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, solver.parameters()),
        lr=solver.config["lr"],
    )

solver.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    solver.optimizer, mode="min", factor=1.0e-6, patience=10000, verbose=True
)


solver.logger.print("The settings used:")
for key, value in config.items():
    solver.logger.print(f"{key} : {value}")

solver.logger.print(f"device: {solver.device}")

total_params = sum(p.numel() for p in solver.parameters())
solver.logger.print(f"Total number of parameters: {total_params}")

if config["weighting"] == "ConFIG":
    from src.trainer import cavity_train_config
    cavity_train_config.train(solver)
else:
    cavity_train.train(solver)

solver.save_state(config["epochs"])


solver.logger.print("Training completed successfuly!")
solver.logger.print("The settings used:")
for key, value in config.items():
    solver.logger.print(f"{key} : {value}")
###

skip = 1
tstep = 101
xstep = 100
ystep = 100

TEST_DATA_PKL = data_file  # Assuming this is the correct path
data = h5py.File(TEST_DATA_PKL, "r")  # load dataset from matlab

domain = pd.DataFrame(data["cavity_internal"]).T.to_numpy()

#  t = tf.reshape(tstep,N_data)[:,0].T
time_ = (
    domain[:, 0:1].reshape(tstep, xstep, ystep)[:, ::skip, ::skip].reshape(-1, 1)
)  # (101, 10, 10)
xfa = domain[:, 1:2].reshape(tstep, xstep, ystep)[:, ::skip, ::skip].reshape(-1, 1)
yfa = domain[:, 2:3].reshape(tstep, xstep, ystep)[:, ::skip, ::skip].reshape(-1, 1)
ufa = domain[:, 3:4].reshape(tstep, xstep, ystep)[:, ::skip, ::skip].reshape(-1, 1)
vfa = domain[:, 4:5].reshape(tstep, xstep, ystep)[:, ::skip, ::skip].reshape(-1, 1)
pfa = domain[:, 5:6].reshape(tstep, xstep, ystep)[:, ::skip, ::skip].reshape(-1, 1)

new_shape = domain[:, 0:1].reshape(tstep, xstep, ystep)[:, ::skip, ::skip].shape


test_torch_data = torch.tensor(
    np.concatenate([time_, xfa, yfa], axis=1), dtype=torch.float32
).to(solver.device)
with torch.no_grad():
    predictions = solver.model.forward(test_torch_data)
if predictions.is_cuda:
    predictions = predictions.cpu()
u_pred = predictions[:, 0:1].numpy()
v_pred = predictions[:, 1:2].numpy()
p_pred = predictions[:, 2:3].numpy()


text = "RelL2_"
u_error2 = lp_error(u_pred, ufa, (text + "U%"), logger, 2)
v_error2 = lp_error(v_pred, vfa, (text + "V%"), logger, 2)
p_error2 = lp_error(p_pred, pfa, (text + "P%"), logger, 2)

training_loss_sum = 0
for keys in solver.loss_history.keys():
    training_loss_sum += solver.loss_history[keys][-1]
    solver.logger.print(f"key: {keys}, Final loss {solver.loss_history[keys][-1]:.2e}")

solver.logger.print("******************************\n")
solver.logger.print(f"training loss sum: {training_loss_sum:.2e}")
solver.logger.print(f"file directory: {solver.logger.get_output_dir()}")

tstep = new_shape[0]
xstep = new_shape[1]
ystep = new_shape[2]

txy = [xfa, yfa, time_]
steps = [tstep, xstep, ystep]

#  t = tf.reshape(tstep,N_data)[:,0].T
tf = time_.reshape(tstep, xstep, ystep)
xf = xfa.reshape(tstep, xstep, ystep)
yf = yfa.reshape(tstep, xstep, ystep)


exact_u = ufa.reshape(tstep, xstep, ystep)  # .reshape(100,100)[0,:]
exact_v = vfa.reshape(tstep, xstep, ystep)  # .reshape(100,100)[0,:]
exact_p = pfa.reshape(tstep, xstep, ystep)  # [1,:].reshape(100,100)[0,:]

u_pred_tanh = u_pred.reshape(tstep, xstep, ystep)  # .reshape(100,100)[0,:]
v_pred_tanh = v_pred.reshape(tstep, xstep, ystep)  # .reshape(100,100)[0,:]
p_pred_tanh = p_pred.reshape(tstep, xstep, ystep)  # [1,:].reshape(100,100)[0,:]


tanh_error_u = np.abs(u_pred_tanh - exact_u)
tanh_error_v = np.abs(v_pred_tanh - exact_v)
tanh_error_p = np.abs(p_pred_tanh - exact_p)


plot_xy = False

time_steps = [99]
xy_labels = [r"$x→$", r"$y→$"]

x = xf[0, :, :][..., None]
y = yf[0, :, :][..., None]
nrows_ncols = (3, 3)
values = [99]
xref = 1
yref = 1
model_dirname = solver.log_path
img_width = 20
img_height = 4
ticks = 3
X = np.concatenate([x, y], axis=-1)


plotter = ContourPlotter(fontsize=8, labelsize=7, axes_pad=0.65)


visualization_data = [
    exact_u,  # exact_u
    u_pred_tanh,  # error_v_classic
    tanh_error_u,  # exact_p
    exact_v,  # exact_v
    v_pred_tanh,  # v_pred_angle_cascade
    tanh_error_v,  # p_pred_classic
    exact_p,  # v_pred_classic
    p_pred_tanh,  # error_v_angle_cascade
    tanh_error_p,  # error_p_classic
]
titles = [
    f"Exact\n{'$u(x)$'}",
    f"PINN\n{'$u(x)$'}",
    "PINN\nAbsolute Error",
    f"Exact\n{'$v(x)$'}",
    f"PINN\n{'$v(x)$'}",
    "PINN\nAbsolute Error",
    f"Exact\n{'$p(x)$'}",
    f"PINN\n{'$p(x)$'}",
    "PINN\nAbsolute Error",
]


plotter.draw_contourf_regular_2D(
    tf[:, 0, 0],
    xf[0, 0, :],
    yf[0, :, 0],
    visualization_data,
    titles=titles,
    nrows_ncols=nrows_ncols,
    time_steps=values,
    xref=xref,
    yref=yref,
    filename=model_dirname,
    img_width=img_width,
    img_height=img_height,
    ticks=ticks,
)

print(solver.loss_history.keys())
plot_loss_history_dict(
    solver.loss_history,
    os.path.join(logger.get_output_dir(), "loss_history_cavity.png"),
    y_max=20,
    legend=True,
)

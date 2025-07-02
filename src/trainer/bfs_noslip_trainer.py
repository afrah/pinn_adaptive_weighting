import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.bfs_noslip import BFSSlipDatasetFromFile
from src.trainer.base_trainer import PINNSolver
from src.trainer import bfs_noslip_train
from src.utils.plotting_irregular_2D import IrregularContourPlotter
from src.utils.error_metrics import lp_error
from src.utils.logger import Logging
from src.utils.plot_loss import plot_loss_history_dict

# Network architecture
output_dim = 3  # u, v, p
input_dim = 3  # t, x, y
hidden_dim = 50
network = [input_dim, hidden_dim, hidden_dim, hidden_dim, output_dim]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


config = {
    "batch_size": 128,
    "epochs": 60000,
    "lr": 0.001,
    "seed": 1,
    "print_every": 4000,
    "update_weight_every": 1,
    "log_path": "./checkpoints/noslip",
    "network": network,
    "activation": "bspline",  # options: tanh , bspline
    "device": DEVICE,
    "loss_list": [
        "phy",
        "inlet",
        # "outlet",
        # "wall",
        "initial",
        "sensors",
    ],
    "weighting": "Grad_norm",  # options: "RBA", "Fixed", "SA", "LRA" , "Grad_norm", "SAGrad_norm"
}

log_path = config["log_path"]
logger = Logging(log_path)

data_file = "./datasets/noslipwall_02_Z0slice_2D.mat"

obj = BFSSlipDatasetFromFile(data_file, DEVICE)
train_dataloader = obj.__getitem__()

# Initialize model
solver = PINNSolver(logger, config, data=train_dataloader).to(DEVICE)


solver.optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, solver.parameters()),
    lr=solver.config["lr"],
)
# if model.config.get("weighting") in [
#     "Grad_norm",
#     "SAGrad_norm",
# ]:
#     model.scheduler = torch.optim.lr_scheduler.StepLR(
#         model.optimizer, step_size=10000, gamma=0.9
#     )
# else:
solver.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    solver.optimizer, mode="min", factor=1.0e-6, patience=10000, verbose=True
)


solver.logger.print("The settings used:")
for key, value in config.items():
    solver.logger.print(f"{key} : {value}")

solver.logger.print(f"device: {solver.device}")

total_params = sum(p.numel() for p in solver.parameters())
solver.logger.print(f"Total number of parameters: {total_params}")

# Train the model
bfs_noslip_train.train(solver)

solver.save_state(config["epochs"])

solver.logger.print("Training completed successfully!")
solver.logger.print("The settings used:")
for key, value in config.items():
    solver.logger.print(f"{key} : {value}")

skip = 10
tstep = 101
xstep = 26006

TEST_DATA_PKL = data_file
data = h5py.File(TEST_DATA_PKL, "r")  # load dataset from matlab

domain = pd.DataFrame(data["noslipwall_02_Z0slice_2D_innerdomain"]).T.to_numpy()

#  t = tf.reshape(tstep,N_data)[:,0].T
time_ = domain[:, 0:1].reshape(tstep, xstep)[:, ::skip].reshape(-1, 1)  # (101, 10, 10)
xfa = domain[:, 1:2].reshape(tstep, xstep)[:, ::skip].reshape(-1, 1)
yfa = domain[:, 2:3].reshape(tstep, xstep)[:, ::skip].reshape(-1, 1)
ufa = domain[:, 3:4].reshape(tstep, xstep)[:, ::skip].reshape(-1, 1)
vfa = domain[:, 4:5].reshape(tstep, xstep)[:, ::skip].reshape(-1, 1)
pfa = domain[:, 5:6].reshape(tstep, xstep)[:, ::skip].reshape(-1, 1)

new_shape = domain[:, 0:1].reshape(tstep, xstep)[:, ::skip].shape

exact_u = ufa  # .reshape(100,100)[0,:]
exact_v = vfa  # .reshape(100,100)[0,:]
exact_p = pfa  # [1,:].reshape(100,100)[0,:]


test_torch_data = torch.tensor(
    np.concatenate([time_, xfa, yfa], axis=1),
    dtype=torch.float32,
).to(solver.device)
with torch.no_grad():
    predictions = solver.model.forward(test_torch_data)
if predictions.is_cuda:
    predictions = predictions.cpu()
u_pred = predictions[:, 0:1].numpy().astype(np.float32)
v_pred = predictions[:, 1:2].numpy().astype(np.float32)
p_pred = predictions[:, 2:3].numpy().astype(np.float32)

text = "RelL2_"
u_error2 = lp_error(u_pred, ufa, (text + "U%"), logger, 2)
v_error2 = lp_error(v_pred, vfa, (text + "V%"), logger, 2)
p_error2 = lp_error(p_pred, pfa, (text + "P%"), logger, 2)

logger.print("******************************\n")

logger.print("file directory:", logger.get_output_dir())


u_pred_error = np.abs(u_pred - exact_u)
v_pred_error = np.abs(v_pred - exact_v)
p_pred_error = np.abs(p_pred - exact_p)


plot_xy = False

time_steps = [99]
xy_labels = [r"$x→$", r"$y→$"]

x = xfa
y = yfa
nrows_ncols = (3, 3)
values = [99]
xref = 1
yref = 1
model_dirname = logger.get_output_dir()
img_width = 10
img_height = 7
ticks = 3
X = np.concatenate([x, y], axis=-1)

plotter = IrregularContourPlotter()


visualization_data = [
    exact_u.reshape(new_shape[0], new_shape[1]),  # (101, 2601)
    u_pred.reshape(new_shape[0], new_shape[1]),
    u_pred_error.reshape(new_shape[0], new_shape[1]),
    exact_v.reshape(new_shape[0], new_shape[1]),
    v_pred.reshape(new_shape[0], new_shape[1]),
    v_pred_error.reshape(new_shape[0], new_shape[1]),
    exact_p.reshape(new_shape[0], new_shape[1]),
    p_pred.reshape(new_shape[0], new_shape[1]),
    p_pred_error.reshape(new_shape[0], new_shape[1]),
]

titles = [
    f"Exact\n{'$u(x)$'}",
    f"PINN\n{'$u(x)$'}",
    "PINN \nAbsolute Error",
    f"Exact\n{'$v(x)$'}",
    f"PINN\n{'$v(x)$'}",
    "PINN \nAbsolute Error",
    f"Exact\n{'$p(x)$'}",
    f"PINN\n{'$p(x)$'}",
    "PINN \nAbsolute Error",
]

time_array = time_.reshape(new_shape[0], new_shape[1])[:, 0]  # (101,)

x_points = xfa.reshape(new_shape[0], new_shape[1])[0, :].flatten()
y_points = yfa.reshape(new_shape[0], new_shape[1])[0, :].flatten()

time_steps_to_plot = [100]

plotter.draw_contourf_irregular_2D(
    tf=time_array,
    xf=x_points,
    yf=y_points * 15,
    data=visualization_data,
    titles=titles,
    nrows_ncols=nrows_ncols,
    time_steps=time_steps,
    model_dirname=model_dirname,
)


print(solver.loss_history.keys())
plot_loss_history_dict(
    solver.loss_history,
    os.path.join(logger.get_output_dir(), "loss_history_noslip.png"),
    y_max=20,
    legend=True,
)

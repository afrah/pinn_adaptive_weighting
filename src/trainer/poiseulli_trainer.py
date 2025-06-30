import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.poiseuille_dataset import PoiseuilleDatasetFromFile
from src.trainer.base_trainer import ClassicalSolver
from src.trainer import poiseulli_train
from src.utils.contour_plot import ContourPlotter
from src.utils.error_metrics import lp_error
from src.utils.logger import Logging
from src.utils.plot_loss import plot_loss_history_dict

# Network architecture
output_dim = 3  # u, v, p
input_dim = 3  # t, x, y
hidden_dim = 50
network = [input_dim, hidden_dim, hidden_dim, hidden_dim, output_dim]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Configuration for Poiseuille flow
config = {
    "batch_size": 128,
    "epochs": 60000,
    "lr": 0.001,
    "seed": 1,
    "print_every": 4000,
    "update_weight_every": 1,
    "log_path": "./checkpoints/poiseuille",
    "network": network,
    "activation": "tanh",  # options: tanh , bspline
    "device": DEVICE,
    "loss_list": [
        # "phy",
        "inlet",
        # "outlet",
        # "wall",
        "initial",
        "sensors",
    ],
    "weighting": "SA",  # options: "RBA", "Fixed", "SA", "LRA" , "Grad_norm", "SAGrad_norm"
}

log_path = config["log_path"]
logger = Logging(log_path)

# Load Poiseuille flow dataset
data_file = "./datasets/PP17082023_v2.mat"

obj = PoiseuilleDatasetFromFile(data_file, DEVICE)
train_dataloader = obj.__getitem__()

# Initialize model
solver = ClassicalSolver(
    logger, config, data=train_dataloader, activation=config["activation"]
).to(DEVICE)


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
poiseulli_train.train(solver)

solver.save_state(config["epochs"])

solver.logger.print("Training completed successfully!")
solver.logger.print("The settings used:")
for key, value in config.items():
    solver.logger.print(f"{key} : {value}")

####### Prediction

skip = 10
tstep = 101
xstep = 58
ystep = 1999

TEST_DATA_PKL = data_file  # Assuming this is the correct path
data = h5py.File(TEST_DATA_PKL, "r")  # load dataset from matlab

domain = pd.DataFrame(data["domain"]).T.to_numpy()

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

plotter = ContourPlotter(fontsize=8, labelsize=7, axes_pad=0.65)

visualization_data = [
    exact_u.reshape(new_shape[0], new_shape[1], new_shape[2]),  # exact_u
    u_pred.reshape(new_shape[0], new_shape[1], new_shape[2]),  # error_v_classic
    u_pred_error.reshape(new_shape[0], new_shape[1], new_shape[2]),  # exact_p
    exact_v.reshape(new_shape[0], new_shape[1], new_shape[2]),  # exact_v
    v_pred.reshape(new_shape[0], new_shape[1], new_shape[2]),  # v_pred_angle_cascade
    v_pred_error.reshape(new_shape[0], new_shape[1], new_shape[2]),  # p_pred_classic
    exact_p.reshape(new_shape[0], new_shape[1], new_shape[2]),  # v_pred_classic
    p_pred.reshape(new_shape[0], new_shape[1], new_shape[2]),  # error_v_angle_cascade
    p_pred_error.reshape(new_shape[0], new_shape[1], new_shape[2]),  # error_p_classic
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

time_to_draw = time_.reshape(new_shape[0], new_shape[1], new_shape[2])[:, 0, 0]
x_to_draw = xfa.reshape(new_shape[0], new_shape[1], new_shape[2])[0, 0, :]
y_to_draw = yfa.reshape(new_shape[0], new_shape[1], new_shape[2])[0, :, 0]
plotter.draw_contourf_regular_2D(
    time_to_draw,
    x_to_draw,
    y_to_draw * 15,
    visualization_data,
    titles=titles,
    nrows_ncols=nrows_ncols,
    time_steps=values,
    xref=xref,
    yref=yref,
    model_dirname=model_dirname,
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

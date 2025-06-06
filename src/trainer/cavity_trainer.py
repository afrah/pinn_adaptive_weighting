import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.cavity_dataset import CavityDatasetFromFile
from src.trainer.base_trainer import ClassicalSolver
from src.trainer import cavity_train
from src.utils.contour_plot import ContourPlotter
from src.utils.error_metrics import lp_error
from src.utils.logger import Logging

mode = "hybrid"
num_qubits = 2
output_dim = 3
input_dim = 3
hidden_dim = 300
num_quantum_layers = 1
cutoff_dim = 20
network = [input_dim, hidden_dim, hidden_dim, hidden_dim, output_dim]


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = {
    "batch_size": 128,
    "epochs": 40000,
    "lr": 0.0001,
    "seed": 1,
    "print_every": 1000,
    "log_path": "./checkpoints/cavity",
    "network": network,
    "activation": "tanh",
    "device": DEVICE,
    "loss_list": ["phy", "left", "right", "bottom", "up", "initial"],
}


log_path = config["log_path"]
logger = Logging(log_path)


data_file = "./datasets/cavity.mat"

obj = CavityDatasetFromFile(data_file, DEVICE)
train_dataloader = obj.__getitem__()


# model = CavityHybridPINN(args , logger ,
#                      data=train_dataloader )

model = ClassicalSolver(logger, config, data=train_dataloader).to(DEVICE)
# Training loop
logger.print(f"The settings used: {config}")
for key, value in config.items():
    logger.print(f"{key} : {value}")

model.logger.print(f"device: {model.device}")

total_params = sum(p.numel() for p in model.parameters())
model.logger.print(f"Total number of parameters: {total_params}")

cavity_train.train(model)

model.save_state(config["epochs"])


model.logger.print("Training completed successfuly!")


### Prediction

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
).to(model.device)
with torch.no_grad():
    predictions = model.forward(test_torch_data)
if predictions.is_cuda:
    predictions = predictions.cpu()
u_pred = predictions[:, 0:1].numpy()
v_pred = predictions[:, 1:2].numpy()
p_pred = predictions[:, 2:3].numpy()


text = "RelL2_"
# logger.print("\n Relative L2 ERROR:")
u_error2 = lp_error(u_pred, ufa, (text + "U%"), logger, 2)
v_error2 = lp_error(v_pred, vfa, (text + "V%"), logger, 2)
p_error2 = lp_error(p_pred, pfa, (text + "P%"), logger, 2)

for keys in model.loss_history.keys():
    logger.print(f"key: {keys}, Final loss {model.loss_history[keys][-1]:.2e}")

logger.print("******************************\n")

logger.print("file directory:", logger.get_output_dir())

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
model_dirname = model.log_path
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
    f"Classical PINN Prediction\n{'$u(x)$'}",
    "Absolute Error\nCLassic PINN",
    f"Exact\n{'$v(x)$'}",
    f"Classical PINN Prediction\n{'$v(x)$'}",
    "Absolute Error\nCLassic PINN",
    f"Exact\n{'$p(x)$'}",
    f"Classical PINN Prediction\n{'$p(x)$'}",
    "Absolute Error\nCLassic PINN",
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
    model_dirname=model_dirname,
    img_width=img_width,
    img_height=img_height,
    ticks=ticks,
)

plt.plot(range(len(model.loss_history["lphy"])), model.loss_history["lphy"])
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss Over Epochs")
plt.grid()

file_path = os.path.join(model.log_path, "loss_history.pdf")
plt.savefig(file_path, bbox_inches="tight")
plt.show()
plt.close(
    "all",
)

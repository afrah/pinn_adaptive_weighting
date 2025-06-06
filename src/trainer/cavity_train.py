import random
import time

import torch

from src.nn.pde import navier_stokes_2D_operator
from src.utils.printing import print_losses
from src.utils.max_eigenvlaue_of_hessian import power_iteration


def get_random_minibatch(dataset_length, batch_size):
    batch_indices = random.sample(range(dataset_length), batch_size)
    return batch_indices


def compute_losses(model):
    # print("model data" , model)
    # Access the randomly selected minibatch for each tensor
    batch_indices = get_random_minibatch(
        model.data[0]["txy_domain"].shape[0], model.batch_size
    )
    txy_domain = model.data[0]["txy_domain"][batch_indices, :]

    batch_indices = get_random_minibatch(
        model.data[0]["txy_sensors"].shape[0], model.batch_size
    )
    txy_sensors = model.data[0]["txy_sensors"][batch_indices, :]
    uvp_sensors = model.data[1]["uvp_sensors"][batch_indices, :]

    batch_indices = get_random_minibatch(
        model.data[0]["txy_left"].shape[0], model.batch_size
    )
    txy_left = model.data[0]["txy_left"][batch_indices, :]
    uvp_left = model.data[1]["uvp_left"][batch_indices, :]

    batch_indices = get_random_minibatch(
        model.data[0]["txy_right"].shape[0], model.batch_size
    )
    txy_right = model.data[0]["txy_right"][batch_indices, :]
    uvp_right = model.data[1]["uvp_right"][batch_indices, :]

    batch_indices = get_random_minibatch(
        model.data[0]["txy_bottom"].shape[0], model.batch_size
    )
    txy_bottom = model.data[0]["txy_bottom"][batch_indices, :]
    uvp_bottom = model.data[1]["uvp_bottom"][batch_indices, :]

    batch_indices = get_random_minibatch(
        model.data[0]["txy_up"].shape[0], model.batch_size
    )
    txy_up = model.data[0]["txy_up"][batch_indices, :]
    uvp_up = model.data[1]["uvp_up"][batch_indices, :]

    batch_indices = get_random_minibatch(
        model.data[0]["txy_initial"].shape[0], model.batch_size
    )
    txy_initial = model.data[0]["txy_initial"][batch_indices, :]
    uvp_initial = model.data[1]["uvp_initial"][batch_indices, :]

    t_r, x_r, y_r = txy_domain[:, 0:1], txy_domain[:, 1:2], txy_domain[:, 2:3]

    [continuity, f_u, f_v] = navier_stokes_2D_operator(model, t_r, x_r, y_r)

    lphy = torch.mean(continuity**2 + f_u**2 + f_v**2)

    pred_left = model.forward(
        txy_left,
    )
    lleft = model.loss_fn(pred_left[:, 0], uvp_left[:, 0]) + model.loss_fn(
        pred_left[:, 1], uvp_left[:, 1]
    )

    pred_right = model.forward(
        txy_right,
    )
    lright = model.loss_fn(pred_right[:, 0], uvp_right[:, 0]) + model.loss_fn(
        pred_right[:, 1], uvp_right[:, 1]
    )

    pred_bottom = model.forward(
        txy_bottom,
    )
    lbottom = (model.loss_fn(pred_bottom[:, 0], uvp_bottom[:, 0])) + (
        model.loss_fn(pred_bottom[:, 1], uvp_bottom[:, 1])
    )

    pred_sensors = model.forward(
        txy_sensors,
    )
    lsensors = (
        model.loss_fn(pred_sensors[:, 0], uvp_sensors[:, 0])
        + model.loss_fn(pred_sensors[:, 1], uvp_sensors[:, 1])
        + model.loss_fn(
            pred_sensors[:, 2], uvp_sensors[:, 2]
        )  # adding presssure is essential
    )
    pred_up = model.forward(
        txy_up,
    )
    lup = (model.loss_fn(pred_up[:, 0], uvp_up[:, 0])) + (
        model.loss_fn(pred_up[:, 1], uvp_up[:, 1])
    )

    pred_initial = model.forward(
        txy_initial,
    )
    linitial = (
        model.loss_fn(pred_initial[:, 0], uvp_initial[:, 0])
        + model.loss_fn(pred_initial[:, 1], uvp_initial[:, 1])
        + model.loss_fn(
            pred_initial[:, 2], uvp_initial[:, 2]
        )  # adding presssure is essential
    )

    pred_sensors = model.forward(
        txy_sensors,
    )
    lsensors = (
        model.loss_fn(pred_sensors[:, 0], uvp_sensors[:, 0])
        + model.loss_fn(pred_sensors[:, 1], uvp_sensors[:, 1])
        + model.loss_fn(
            pred_sensors[:, 2], uvp_sensors[:, 2]
        )  # adding presssure is essential
    )
    return {
        "left": lleft,
        "right": lright,
        "bottom": lbottom,
        "up": lup,
        "initial": linitial + lsensors,
        "phy": lphy,
    }


def train(model):
    for epoch in range(model.epochs + 1):
        time_start = time.time()
        model.optimizer.zero_grad()
        bclosses = compute_losses(model)
        model.update_epoch_loss(bclosses)

        loss_bc = (
            bclosses["left"] + bclosses["right"] + bclosses["bottom"] + bclosses["up"]
        )
        loss_res = bclosses["phy"]
        loss_ic = bclosses["initial"]

        loss_factors = {
            "left": 2.0,
            "right": 2.0,
            "bottom": 2.0,
            "up": 2.0,
            "initial": 2.0,
            "phy": 0.1,
        }

        loss = sum(factor * bclosses[key] for key, factor in loss_factors.items())
        time_end = time.time()
        time_taken = time_end - time_start

        if epoch % model.config.get("print_every") == 0:
            model.max_eig_hessian_bc_log.append(power_iteration(model, loss_bc))
            model.max_eig_hessian_res_log.append(power_iteration(model, loss_res))
            model.max_eig_hessian_ic_log.append(power_iteration(model, loss_ic))

            model.track_training(
                int(epoch / model.config.get("print_every")),
                time_taken,
            )
            print_losses(model, epoch, time_taken)
            model.save_state(epoch)

        loss.backward()
        model.optimizer.step()
        model.scheduler.step(loss)  # Step the learning rate scheduler

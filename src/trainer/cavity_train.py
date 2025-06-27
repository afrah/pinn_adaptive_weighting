import torch
import random
import time
import sys
from src.nn.pde import navier_stokes_2D_operator
from src.utils.printing import print_losses
from src.utils.max_eigenvlaue_of_hessian import power_iteration

from src.utils.adaptive_weighting import update_weight_RBA
from src.utils.adaptive_weighting import mask_function
from src.utils.adaptive_weighting import update_sa_weights
from src.utils.adaptive_weighting import update_weights_LRA
from src.utils.adaptive_weighting import update_weights_grad_norm
from src.utils.adaptive_weighting import update_weights_unified_sa_gradnorm


def get_random_minibatch(dataset_length, batch_size):
    batch_indices = random.sample(range(dataset_length), batch_size)
    return batch_indices


def compute_losses(model):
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
    pred_left = model.forward(txy_left)
    pred_right = model.forward(txy_right)
    pred_bottom = model.forward(txy_bottom)
    pred_up = model.forward(txy_up)
    pred_initial = model.forward(txy_initial)
    pred_sensors = model.forward(txy_sensors)

    if model.config["weighting"] in [
        "RBA",
        "SA",
        "SAGrad_norm",
    ]:  # point-wise summation
        lphy = continuity**2 + f_u**2 + f_v**2
        lleft = (pred_left[:, 0] - uvp_left[:, 0]) ** 2 + (
            pred_left[:, 1] - uvp_left[:, 1]
        ) ** 2
        lright = (pred_right[:, 0] - uvp_right[:, 0]) ** 2 + (
            pred_right[:, 1] - uvp_right[:, 1]
        ) ** 2
        lbottom = (pred_bottom[:, 0] - uvp_bottom[:, 0]) ** 2 + (
            pred_bottom[:, 1] - uvp_bottom[:, 1]
        ) ** 2
        lup = (pred_up[:, 0] - uvp_up[:, 0]) ** 2 + (pred_up[:, 1] - uvp_up[:, 1]) ** 2
        linitial = (
            (pred_initial[:, 0] - uvp_initial[:, 0]) ** 2
            + (pred_initial[:, 1] - uvp_initial[:, 1]) ** 2
            + (pred_initial[:, 2] - uvp_initial[:, 2]) ** 2
        )
        lsensors = (
            (pred_sensors[:, 0] - uvp_sensors[:, 0]) ** 2
            + (pred_sensors[:, 1] - uvp_sensors[:, 1]) ** 2
            + (pred_sensors[:, 2] - uvp_sensors[:, 2]) ** 2
        )
    else:  ## mean summation
        lphy = torch.mean(continuity**2 + f_u**2 + f_v**2)
        lleft = model.loss_fn(pred_left[:, 0], uvp_left[:, 0]) + model.loss_fn(
            pred_left[:, 1], uvp_left[:, 1]
        )
        lright = model.loss_fn(pred_right[:, 0], uvp_right[:, 0]) + model.loss_fn(
            pred_right[:, 1], uvp_right[:, 1]
        )
        lbottom = (model.loss_fn(pred_bottom[:, 0], uvp_bottom[:, 0])) + (
            model.loss_fn(pred_bottom[:, 1], uvp_bottom[:, 1])
        )
        lup = (model.loss_fn(pred_up[:, 0], uvp_up[:, 0])) + (
            model.loss_fn(pred_up[:, 1], uvp_up[:, 1])
        )
        linitial = model.loss_fn(pred_initial[:, 0], uvp_initial[:, 0]) + model.loss_fn(
            pred_initial[:, 1], uvp_initial[:, 1]
        )

        lsensors = (
            model.loss_fn(pred_sensors[:, 0], uvp_sensors[:, 0])
            + model.loss_fn(pred_sensors[:, 1], uvp_sensors[:, 1])
            + model.loss_fn(pred_sensors[:, 2], uvp_sensors[:, 2])
        )

    return {
        "phy": lphy,
        "left": lleft,
        "right": lright,
        "bottom": lbottom,
        "up": lup,
        "initial": linitial,
        "sensors": lsensors,
    }


def train(model):
    for epoch in range(model.epochs + 1):
        time_start = time.time()
        model.optimizer.zero_grad()

        bclosses = compute_losses(model)
        bclosses_print = {
            key: value.detach().clone() for key, value in bclosses.items()
        }
        if model.config.get("weighting") == "RBA":
            model.weights = update_weight_RBA(
                bclosses, model.weights, model.ETA, model.GAMMA
            )
            for key in model.weights.keys():
                if model.weights[key].min() < 0:
                    print(
                        f"negative value detetected.\nResiduals for {key}: min={model.weights[key].min()}, max={model.weights[key].max()}"
                    )
                    sys.exit(1)

            weighted_losses = []
            for key, residuals in bclosses.items():
                weighted_loss = torch.mean(
                    (model.weights[key] * torch.sqrt(residuals)) ** 2
                )
                weighted_losses.append(weighted_loss)

            loss = sum(weighted_losses)

        elif model.config.get("weighting") == "SA":
            component_losses = []
            for key, residuals in bclosses.items():
                if key in model.weights:
                    weights = model.weights[key]
                    mask_values = mask_function(
                        weights, model.mask_type, model.mask_power
                    )
                    if mask_values.min() < 0:
                        print(
                            f"negative value detetected.\nResiduals for {key}: min={mask_values.min()}, max={mask_values.max()}"
                        )
                        sys.exit(1)
                    # Compute weighted loss: (1/2) * Σ m(λ_i) * |residual_i|²
                    masked_residuals = mask_values * residuals
                    component_losses.append(0.5 * torch.mean(masked_residuals))

            loss = sum(component_losses)

        elif model.config.get("weighting") == "LRA":
            if epoch % model.config.get("update_weight_every") == 0:
                model.weights = update_weights_LRA(
                    model, bclosses, model.alpha, model.weights
                )

            loss = sum(
                model.weights[key] * bclosses[key] for key in model.weights.keys()
            )

        elif model.config.get("weighting") == "Grad_norm":
            if epoch == 0:
                model.initial_losses = {
                    k: v.detach().clone() for k, v in bclosses.items()
                }

            if epoch % model.config.get("update_weight_every") == 0:
                update_weights_grad_norm(
                    model,
                    bclosses,
                    model.gradnorm_alpha,
                    model.weights,
                    model.initial_losses,
                )

            # Compute weighted loss
            loss = sum(
                model.weights[key] * bclosses[key] for key in model.weights.keys()
            )
        elif model.config.get("weighting") == "SAGrad_norm":
            if epoch == 0:
                model.initial_losses = {
                    k: v.detach().clone() for k, v in bclosses.items()
                }

            if epoch % model.config.get("update_weight_every") == 0:
                model.weights = update_weights_unified_sa_gradnorm(
                    model,
                    bclosses,
                    model.gradnorm_alpha,
                    model.weights,
                    model.initial_losses,
                )
            component_losses = []
            for key, residuals in bclosses.items():
                if key in model.weights:
                    weights = model.weights[key]
                    mask_values = mask_function(
                        weights, model.mask_type, model.mask_power
                    )
                    if mask_values.min() < 0:
                        print(
                            f"negative value detetected.\nResiduals for {key}: min={mask_values.min()}, max={mask_values.max()}"
                        )
                        sys.exit(1)
                    # Compute weighted loss: (1/2) * Σ m(λ_i) * |residual_i|²
                    masked_residuals = mask_values * residuals
                    component_losses.append(0.5 * torch.mean(masked_residuals))

            loss = sum(component_losses)

        else:
            loss_factors = {
                "phy": 0.15,
                "left": 2.0,
                "right": 2.0,
                "bottom": 2.0,
                "up": 2.0,
                "initial": 2.0,
                "sensors": 2.0,
            }

            loss = sum(factor * bclosses[key] for key, factor in loss_factors.items())

        if model.config.get("weighting") in ["RBA", "SA", "SAGrad_norm"]:
            mean_loss = {
                key: torch.mean(residuals) for key, residuals in bclosses_print.items()
            }
            model.update_epoch_loss(mean_loss)
        else:
            model.update_epoch_loss(bclosses_print)

        loss.backward()
        model.optimizer.step()
        if model.config.get("weighting") in ["SA", "Grad_norm", "SAGrad_norm"]:
            model.scheduler.step(loss)
        else:
            model.scheduler.step()

        if model.config.get("weighting") == "SA":
            with torch.no_grad():
                model.weights = update_sa_weights(
                    bclosses,
                    model.weights,
                    model.mask_type,
                    model.mask_power,
                    model.sa_lr,
                )

        time_end = time.time()
        time_taken = time_end - time_start

        if epoch % model.config.get("print_every") == 0:
            if model.config.get("weighting") in ["RBA", "SA", "SAGrad_norm"]:
                for key in model.weights.keys():
                    avg_weight = torch.mean(model.weights[key]).item()
                    print(
                        f"average {model.config.get('weighting')} weight {key}: {avg_weight:.2e}"
                    )

            elif model.config.get("weighting") in ["LRA", "Grad_norm"]:
                for key, value in model.weights.items():
                    weight_val = value.item()
                    print(
                        f"{model.config.get('weighting')} weight {key}: {weight_val:.2e}"
                    )

            print_losses(model, epoch, time_taken)
            model.save_state(epoch)

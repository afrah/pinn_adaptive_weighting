import torch
import random
import time

from src.nn.pde import navier_stokes_2D_operator
from src.utils.printing import print_losses
from src.utils.max_eigenvlaue_of_hessian import power_iteration
from src.utils.adaptive_weighting import adapt_weight_RBA
from src.utils.adaptive_weighting import mask_function
from src.utils.adaptive_weighting import update_sa_weights
from src.utils.adaptive_weighting import update_weights_grad_stat
from src.utils.adaptive_weighting import update_weights_grad_norm


def get_random_minibatch(dataset_length, batch_size):
    batch_indices = random.sample(range(dataset_length), batch_size)
    return batch_indices


def compute_losses_pointwise(model):
    """
    Modified compute_losses that returns point-wise residuals for better RBA.
    This version computes residuals for individual points rather than aggregating.
    """
    # Get minibatches (same as before)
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

    # Physics loss (point-wise)
    t_r, x_r, y_r = txy_domain[:, 0:1], txy_domain[:, 1:2], txy_domain[:, 2:3]
    [continuity, f_u, f_v] = navier_stokes_2D_operator(model, t_r, x_r, y_r)

    # Point-wise physics residuals
    physics_residuals = continuity**2 + f_u**2 + f_v**2  # [batch_size]

    # Boundary losses (point-wise)
    pred_left = model.forward(txy_left)
    left_residuals = (pred_left[:, 0] - uvp_left[:, 0]) ** 2 + (
        pred_left[:, 1] - uvp_left[:, 1]
    ) ** 2

    pred_right = model.forward(txy_right)
    right_residuals = (pred_right[:, 0] - uvp_right[:, 0]) ** 2 + (
        pred_right[:, 1] - uvp_right[:, 1]
    ) ** 2

    pred_bottom = model.forward(txy_bottom)
    bottom_residuals = (pred_bottom[:, 0] - uvp_bottom[:, 0]) ** 2 + (
        pred_bottom[:, 1] - uvp_bottom[:, 1]
    ) ** 2

    pred_up = model.forward(txy_up)
    up_residuals = (pred_up[:, 0] - uvp_up[:, 0]) ** 2 + (
        pred_up[:, 1] - uvp_up[:, 1]
    ) ** 2

    # Initial condition loss (point-wise)
    pred_initial = model.forward(txy_initial)
    initial_residuals = (
        (pred_initial[:, 0] - uvp_initial[:, 0]) ** 2
        + (pred_initial[:, 1] - uvp_initial[:, 1]) ** 2
        + (pred_initial[:, 2] - uvp_initial[:, 2]) ** 2
    )

    pred_sensors = model.forward(txy_sensors)
    lsensors = (
        (pred_sensors[:, 0] - uvp_sensors[:, 0]) ** 2
        + (pred_sensors[:, 1] - uvp_sensors[:, 1]) ** 2
        + (pred_sensors[:, 2] - uvp_sensors[:, 2]) ** 2
    )

    return {
        "left": left_residuals,  # [batch_size]
        "right": right_residuals,  # [batch_size]
        "bottom": bottom_residuals,  # [batch_size]
        "up": up_residuals,  # [batch_size]
        "initial": initial_residuals + lsensors,  # [batch_size]
        "phy": physics_residuals.flatten(),  # [batch_size]
    }


def compute_losses(model):
    """Original compute_losses function (kept for compatibility)"""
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

    pred_left = model.forward(txy_left)
    lleft = model.loss_fn(pred_left[:, 0], uvp_left[:, 0]) + model.loss_fn(
        pred_left[:, 1], uvp_left[:, 1]
    )

    pred_right = model.forward(txy_right)
    lright = model.loss_fn(pred_right[:, 0], uvp_right[:, 0]) + model.loss_fn(
        pred_right[:, 1], uvp_right[:, 1]
    )

    pred_bottom = model.forward(txy_bottom)
    lbottom = (model.loss_fn(pred_bottom[:, 0], uvp_bottom[:, 0])) + (
        model.loss_fn(pred_bottom[:, 1], uvp_bottom[:, 1])
    )

    pred_sensors = model.forward(txy_sensors)
    lsensors = (
        model.loss_fn(pred_sensors[:, 0], uvp_sensors[:, 0])
        + model.loss_fn(pred_sensors[:, 1], uvp_sensors[:, 1])
        + model.loss_fn(pred_sensors[:, 2], uvp_sensors[:, 2])
    )

    pred_up = model.forward(txy_up)
    lup = (model.loss_fn(pred_up[:, 0], uvp_up[:, 0])) + (
        model.loss_fn(pred_up[:, 1], uvp_up[:, 1])
    )

    pred_initial = model.forward(txy_initial)
    linitial = (
        model.loss_fn(pred_initial[:, 0], uvp_initial[:, 0])
        + model.loss_fn(pred_initial[:, 1], uvp_initial[:, 1])
        + model.loss_fn(pred_initial[:, 2], uvp_initial[:, 2])
    )

    return {
        "left": lleft,
        "right": lright,
        "bottom": lbottom,
        "up": lup,
        "initial": linitial + lsensors,  # Combined as in original
        "phy": lphy,
    }


def train(model):
    """
    Fixed training loop with proper RBA implementation
    """
    for epoch in range(model.epochs + 1):
        time_start = time.time()
        model.optimizer.zero_grad()

        if model.config.get("weighting") == "RBA":
            # Use point-wise residuals for better RBA
            residuals_dict = compute_losses_pointwise(model)

            # Update RBA weights using point-wise residuals
            model.weights = adapt_weight_RBA(
                residuals_dict, model.weights, model.ETA, model.GAMMA
            )

            # Compute weighted loss using RBA weights
            total_loss = torch.tensor(
                0.0, device=model.device, dtype=torch.float32, requires_grad=True
            )

            for key, residuals in residuals_dict.items():
                if residuals.shape[0] != model.weights[key].shape[0]:
                    model.weights[key] = model.weights[key].expand_as(residuals)

                # Weighted mean squared error (as per paper)
                weighted_loss = torch.mean(
                    (model.weights[key] * torch.sqrt(residuals)) ** 2
                )
                total_loss += weighted_loss

            loss = total_loss

            # Compute scalar losses for logging
            bclosses = {
                key: torch.mean(residuals) for key, residuals in residuals_dict.items()
            }

        elif model.config.get("weighting") == "SA":
            residuals_dict = compute_losses_pointwise(model)
            loss = torch.tensor(0.0, device=model.device, requires_grad=True)

            for key, residuals in residuals_dict.items():
                if key in model.weights:
                    weights = model.weights[key]

                    if weights.shape[0] != residuals.shape[0]:
                        weights = weights[: residuals.shape[0]]

                    mask_values = mask_function(
                        weights, model.mask_type, model.mask_power
                    )

                    # Compute weighted loss: (1/2) * Σ m(λ_i) * |residual_i|²
                    masked_residuals = mask_values * residuals
                    component_loss = 0.5 * torch.mean(masked_residuals)

                    loss = loss + component_loss

            bclosses = {
                key: torch.mean(residuals) for key, residuals in residuals_dict.items()
            }

        elif model.config.get("weighting") == "LRA":
            bclosses = compute_losses(model)
            if epoch % 1000 == 0:
                model.weights = update_weights_grad_stat(
                    model, bclosses, model.alpha, model.weights
                )
            loss = sum(
                model.weights[key] * bclosses[key] for key in model.weights.keys()
            )

        elif model.config.get("weighting") == "Grad_norm":
            bclosses = compute_losses(model)
            if epoch == 0:
                model.initial_losses = bclosses
            model.weights = update_weights_grad_norm(
                model,
                bclosses,
                alpha=model.config.get("gradnorm_alpha", 1.5),
                weights=model.weights,
                initial_losses=model.initial_losses,
            )
            loss = sum(
                model.weights[key] * bclosses[key] for key in model.weights.keys()
            )
        else:
            # Standard training without Fixed weights
            bclosses = compute_losses(model)

            loss_factors = {
                "left": 2.0,
                "right": 2.0,
                "bottom": 2.0,
                "up": 2.0,
                "initial": 2.0,
                "phy": 0.1,
            }

            loss = sum(factor * bclosses[key] for key, factor in loss_factors.items())

        # Update epoch loss for logging
        model.update_epoch_loss(bclosses)

        time_end = time.time()
        time_taken = time_end - time_start

        if epoch % model.config.get("print_every") == 0:
            # Print RBA weights if using RBA
            if model.config.get("weighting") in ["RBA", "SA"]:
                for key in model.weights.keys():
                    avg_weight = torch.mean(model.weights[key]).item()
                    model.logger.print(
                        f"{model.config.get('weighting')} weight {key}: {avg_weight:.2e}"
                    )

            elif model.config.get("weighting") == "LRA":
                for key, value in model.weights.items():
                    model.logger.print(
                        f"{model.config.get('weighting')} weight {key}: {value.item():.2e}"
                    )

            # Compute losses for Hessian analysis
            loss_bc = (
                bclosses["left"]
                + bclosses["right"]
                + bclosses["bottom"]
                + bclosses["up"]
            )

            loss_res = bclosses["phy"]
            loss_ic = bclosses["initial"]

            model.max_eig_hessian_bc_log.append(power_iteration(model, loss_bc))
            model.max_eig_hessian_res_log.append(power_iteration(model, loss_res))
            model.max_eig_hessian_ic_log.append(power_iteration(model, loss_ic))

            print_losses(model, epoch, time_taken)
            model.save_state(epoch)

        loss.backward()
        model.optimizer.step()
        model.scheduler.step(loss)

        if model.config.get("weighting") == "SA":
            update_sa_weights(
                residuals_dict,
                model.weights,
                model.mask_type,
                model.mask_power,
                model.sa_lr,
            )

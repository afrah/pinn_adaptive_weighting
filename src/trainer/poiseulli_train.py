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
    """
    Compute losses for Poiseuille flow with inlet, outlet, wall boundaries
    """
    # Domain physics points
    batch_indices = get_random_minibatch(
        model.data[0]["txy_domain"].shape[0], model.batch_size
    )
    txy_domain = model.data[0]["txy_domain"][batch_indices, :]

    # Sensor measurement points
    batch_indices = get_random_minibatch(
        model.data[0]["txy_sensors"].shape[0], model.batch_size
    )
    txy_sensors = model.data[0]["txy_sensors"][batch_indices, :]
    uvp_sensors = model.data[1]["uvp_sensors"][batch_indices, :]

    # Inlet boundary conditions (flow entrance)
    batch_indices = get_random_minibatch(
        model.data[0]["txy_inlet"].shape[0], model.batch_size
    )
    txy_inlet = model.data[0]["txy_inlet"][batch_indices, :]
    uvp_inlet = model.data[1]["uvp_inlet"][batch_indices, :]

    # Outlet boundary conditions (flow exit)
    batch_indices = get_random_minibatch(
        model.data[0]["txy_outlet"].shape[0], model.batch_size
    )
    txy_outlet = model.data[0]["txy_outlet"][batch_indices, :]
    uvp_outlet = model.data[1]["uvp_outlet"][batch_indices, :]

    # Wall boundary conditions (channel walls)
    batch_indices = get_random_minibatch(
        model.data[0]["txy_wall"].shape[0], model.batch_size
    )
    txy_wall = model.data[0]["txy_wall"][batch_indices, :]
    uvp_wall = model.data[1]["uvp_wall"][batch_indices, :]

    # Initial conditions
    batch_indices = get_random_minibatch(
        model.data[0]["txy_initial"].shape[0], model.batch_size
    )
    txy_initial = model.data[0]["txy_initial"][batch_indices, :]
    uvp_initial = model.data[1]["uvp_initial"][batch_indices, :]

    # Extract coordinates for PDE operator
    t_r, x_r, y_r = txy_domain[:, 0:1], txy_domain[:, 1:2], txy_domain[:, 2:3]

    # Compute PDE residuals and boundary predictions
    [continuity, f_u, f_v] = navier_stokes_2D_operator(model, t_r, x_r, y_r)
    pred_inlet = model.forward(txy_inlet)
    pred_outlet = model.forward(txy_outlet)
    pred_wall = model.forward(txy_wall)
    pred_initial = model.forward(txy_initial)
    pred_sensors = model.forward(txy_sensors)

    if model.config["weighting"] in [
        "RBA",
        "SA",
        "SAGrad_norm",
    ]:  # point-wise summation
        # Physics loss (PDE residuals)
        lphy = continuity**2 + f_u**2 + f_v**2

        # Inlet boundary loss (u, v components)
        linlet = (pred_inlet[:, 0] - uvp_inlet[:, 0]) ** 2 + (
            pred_inlet[:, 1] - uvp_inlet[:, 1]
        ) ** 2

        # Outlet boundary loss (u, v components)
        loutlet = (pred_outlet[:, 0] - uvp_outlet[:, 0]) ** 2 + (
            pred_outlet[:, 1] - uvp_outlet[:, 1]
        ) ** 2

        # Wall boundary loss (u, v components - typically no-slip: u=v=0)
        lwall = (pred_wall[:, 0] - uvp_wall[:, 0]) ** 2 + (
            pred_wall[:, 1] - uvp_wall[:, 1]
        ) ** 2

        # Initial condition loss (u, v, p components)
        linitial = (
            (pred_initial[:, 0] - uvp_initial[:, 0]) ** 2
            + (pred_initial[:, 1] - uvp_initial[:, 1]) ** 2
            + (pred_initial[:, 2] - uvp_initial[:, 2]) ** 2
        )

        # Sensor measurement loss (u, v, p components)
        lsensors = (
            (pred_sensors[:, 0] - uvp_sensors[:, 0]) ** 2
            + (pred_sensors[:, 1] - uvp_sensors[:, 1]) ** 2
            + (pred_sensors[:, 2] - uvp_sensors[:, 2]) ** 2
        )

    else:  # mean summation
        # Physics loss (PDE residuals)
        lphy = torch.mean(continuity**2 + f_u**2 + f_v**2)

        # Inlet boundary loss
        linlet = model.loss_fn(pred_inlet[:, 0], uvp_inlet[:, 0]) + model.loss_fn(
            pred_inlet[:, 1], uvp_inlet[:, 1]
        )

        # Outlet boundary loss
        loutlet = model.loss_fn(pred_outlet[:, 0], uvp_outlet[:, 0]) + model.loss_fn(
            pred_outlet[:, 1], uvp_outlet[:, 1]
        )

        # Wall boundary loss
        lwall = (model.loss_fn(pred_wall[:, 0], uvp_wall[:, 0])) + (
            model.loss_fn(pred_wall[:, 1], uvp_wall[:, 1])
        )

        # Initial condition loss
        linitial = (
            model.loss_fn(pred_initial[:, 0], uvp_initial[:, 0])
            + model.loss_fn(pred_initial[:, 1], uvp_initial[:, 1])
            + model.loss_fn(pred_initial[:, 2], uvp_initial[:, 2])
        )

        # Sensor measurement loss
        lsensors = (
            model.loss_fn(pred_sensors[:, 0], uvp_sensors[:, 0])
            + model.loss_fn(pred_sensors[:, 1], uvp_sensors[:, 1])
            + model.loss_fn(pred_sensors[:, 2], uvp_sensors[:, 2])
        )

    return {
        "phy": lphy,
        "inlet": linlet,
        "outlet": loutlet,
        "wall": lwall,
        "initial": linitial,
        "sensors": lsensors,
    }


def train(model):
    """
    Training loop for Poiseuille flow PINN with various weighting schemes
    """
    for epoch in range(model.epochs + 1):
        time_start = time.time()
        model.optimizer.zero_grad()

        # Compute losses for all boundary conditions and physics
        bclosses = compute_losses(model)

        # Create detached copy for printing (preserves computation graph)
        bclosses_print = {
            key: value.detach().clone() for key, value in bclosses.items()
        }

        # Apply different weighting schemes
        if model.config.get("weighting") == "RBA":
            model.weights = update_weight_RBA(
                bclosses, model.weights, model.ETA, model.GAMMA
            )

            # Check for negative weights (should not happen in RBA)
            for key in model.weights.keys():
                if model.weights[key].min() < 0:
                    print(
                        f"negative value detected.\nWeights for {key}: min={model.weights[key].min()}, max={model.weights[key].max()}"
                    )
                    sys.exit(1)

            # Compute RBA weighted loss
            weighted_losses = []
            for key, residuals in bclosses.items():
                weighted_loss = torch.mean(
                    (model.weights[key] * torch.sqrt(residuals)) ** 2
                )
                weighted_losses.append(weighted_loss)

            loss = sum(weighted_losses)

        elif model.config.get("weighting") == "SA":
            # Self-Adaptive weighting
            component_losses = []
            for key, residuals in bclosses.items():
                if key in model.weights:
                    weights = model.weights[key]
                    mask_values = mask_function(
                        weights, model.mask_type, model.mask_power
                    )

                    # Check mask values are valid
                    if mask_values.min() < 0:
                        print(
                            f"negative mask value detected.\nMask for {key}: min={mask_values.min()}, max={mask_values.max()}"
                        )
                        sys.exit(1)

                    # Compute weighted loss: (1/2) * Σ m(λ_i) * |residual_i|²
                    masked_residuals = mask_values * residuals
                    component_losses.append(0.5 * torch.mean(masked_residuals))

            loss = sum(component_losses)

        elif model.config.get("weighting") == "LRA":
            # Learning Rate Annealing
            if epoch % model.config.get("update_weight_every") == 0:
                model.weights = update_weights_LRA(
                    model, bclosses, model.alpha, model.weights
                )

            loss = sum(
                model.weights[key] * bclosses[key] for key in model.weights.keys()
            )

        elif model.config.get("weighting") == "Grad_norm":
            # Gradient Normalization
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
            # Self-Adaptive + Gradient Normalization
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
                            f"negative mask value detected.\nMask for {key}: min={mask_values.min()}, max={mask_values.max()}"
                        )
                        sys.exit(1)

                    # Compute weighted loss: (1/2) * Σ m(λ_i) * |residual_i|²
                    masked_residuals = mask_values * residuals
                    component_losses.append(0.5 * torch.mean(masked_residuals))

            loss = sum(component_losses)

        else:
            # Fixed weighting scheme for Poiseuille flow
            loss_factors = {
                "phy": 0.15,  # Physics loss weight
                "inlet": 2.0,  # Inlet boundary weight
                "outlet": 2.0,  # Outlet boundary weight
                "wall": 2.0,  # Wall boundary weight
                "initial": 2.0,  # Initial condition weight
                "sensors": 2.0,  # Sensor measurement weight
            }

            loss = sum(factor * bclosses[key] for key, factor in loss_factors.items())

        # Update epoch losses for tracking
        if model.config.get("weighting") in ["RBA", "SA", "SAGrad_norm"]:
            mean_loss = {
                key: torch.mean(residuals) for key, residuals in bclosses_print.items()
            }
            model.update_epoch_loss(mean_loss)
        else:
            model.update_epoch_loss(bclosses_print)

        # Backpropagation and optimization step
        loss.backward()
        model.optimizer.step()

        # Update learning rate scheduler
        if model.config.get("weighting") in ["SA", "Grad_norm"]:
            model.scheduler.step(loss)
        else:
            model.scheduler.step()

        # Update SA weights after gradient step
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

        # Logging and printing
        if epoch % model.config.get("print_every") == 0:
            # Print weights for adaptive methods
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

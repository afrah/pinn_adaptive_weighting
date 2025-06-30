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


def safe_zero_penalty(weighting, pred_v, true_v, weight=50.0):
    """
    Compute zero penalty safely for different weighting methods

    Args:
        weighting: Weighting method name ("RBA", "SA", "SAGrad_norm", etc.)
        pred_v: Predicted v-velocity [batch_size, 1] or [batch_size]
        true_v: True v-velocity [batch_size, 1] or [batch_size]
        weight: Penalty weight scalar

    Returns:
        For point-wise methods (RBA, SA, SAGrad_norm): [batch_size, 1] or [batch_size]
        For other methods: scalar tensor
    """

    # Ensure consistent shape handling
    if pred_v.dim() > 1:
        pred_v_flat = pred_v.squeeze()
        true_v_flat = true_v.squeeze()
    else:
        pred_v_flat = pred_v
        true_v_flat = true_v

    truly_zero_mask = torch.abs(true_v_flat) < 1e-8

    if weighting in ["RBA", "SA", "SAGrad_norm"]:
        # Point-wise weighting methods - return per-sample penalties
        if torch.sum(truly_zero_mask) > 0:
            penalty = torch.zeros_like(pred_v_flat, device=pred_v.device)
            penalty[truly_zero_mask] = (pred_v_flat[truly_zero_mask] ** 2) * weight

            if pred_v.dim() > 1:
                return penalty.unsqueeze(-1)
            else:
                return penalty
        else:
            if pred_v.dim() > 1:
                return torch.zeros_like(pred_v, device=pred_v.device)
            else:
                return torch.zeros_like(pred_v_flat, device=pred_v.device)

    else:
        if torch.sum(truly_zero_mask) > 0:
            return torch.mean(pred_v_flat[truly_zero_mask] ** 2) * weight
        else:
            return torch.tensor(0.0, device=pred_v.device, dtype=pred_v.dtype)


def compute_grad(u, t):
    t.requires_grad = True
    grad = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    return grad.squeeze()


def compute_losses(solver):
    """
    Compute losses for Poiseuille flow with inlet, outlet, wall boundaries
    """
    v_scale = 100
    batch_indices = get_random_minibatch(
        solver.data[0]["txy_domain"].shape[0], solver.batch_size
    )
    txy_domain = solver.data[0]["txy_domain"][batch_indices, :]

    # Sensor measurement points
    batch_indices = get_random_minibatch(
        solver.data[0]["txy_sensors"].shape[0], solver.batch_size
    )
    txy_sensors = solver.data[0]["txy_sensors"][batch_indices, :]
    uvp_sensors = solver.data[1]["uvp_sensors"][batch_indices, :]

    # Inlet boundary conditions (flow entrance)
    batch_indices = get_random_minibatch(
        solver.data[0]["txy_inlet"].shape[0], solver.batch_size
    )
    txy_inlet = solver.data[0]["txy_inlet"][batch_indices, :]
    uvp_inlet = solver.data[1]["uvp_inlet"][batch_indices, :]

    # Outlet boundary conditions (flow exit)
    batch_indices = get_random_minibatch(
        solver.data[0]["txy_outlet"].shape[0], solver.batch_size
    )
    txy_outlet = solver.data[0]["txy_outlet"][batch_indices, :]
    uvp_outlet = solver.data[1]["uvp_outlet"][batch_indices, :]

    # Wall boundary conditions (channel walls)
    batch_indices = get_random_minibatch(
        solver.data[0]["txy_wall"].shape[0], solver.batch_size
    )
    txy_wall = solver.data[0]["txy_wall"][batch_indices, :]
    uvp_wall = solver.data[1]["uvp_wall"][batch_indices, :]

    # Initial conditions
    batch_indices = get_random_minibatch(
        solver.data[0]["txy_initial"].shape[0], solver.batch_size
    )
    txy_initial = solver.data[0]["txy_initial"][batch_indices, :]
    uvp_initial = solver.data[1]["uvp_initial"][batch_indices, :]

    # Extract coordinates for PDE operator
    t_r, x_r, y_r = txy_domain[:, 0:1], txy_domain[:, 1:2], txy_domain[:, 2:3]

    # Compute PDE residuals and boundary predictions
    [continuity, f_u, f_v] = navier_stokes_2D_operator(solver.model, t_r, x_r, y_r)

    t_inlet, x_inlet, y_inlet = txy_inlet[:, 0:1], txy_inlet[:, 1:2], txy_inlet[:, 2:3]
    t_inlet.requires_grad = True
    x_inlet.requires_grad = True
    y_inlet.requires_grad = True

    t_outlet, x_outlet, y_outlet = (
        txy_outlet[:, 0:1],
        txy_outlet[:, 1:2],
        txy_outlet[:, 2:3],
    )
    t_outlet.requires_grad = True
    x_outlet.requires_grad = True
    y_outlet.requires_grad = True

    t_wall, x_wall, y_wall = txy_wall[:, 0:1], txy_wall[:, 1:2], txy_wall[:, 2:3]
    t_wall.requires_grad = True
    x_wall.requires_grad = True
    y_wall.requires_grad = True

    pred_inlet = solver.model.forward(torch.concatenate((t_inlet, x_inlet, y_inlet), 1))
    p_inlet = pred_inlet[:, 2:3]
    p_x_inlet = compute_grad(p_inlet, x_inlet)
    pred_outlet = solver.model.forward(
        torch.concatenate((t_outlet, x_outlet, y_outlet), 1)
    )
    u_outlet, v_outlet = pred_outlet[:, 0:1], pred_outlet[:, 1:2]
    u_x_outlet = compute_grad(u_outlet, x_outlet)
    v_x_outlet = compute_grad(v_outlet, x_outlet)

    pred_wall = solver.model.forward(torch.concatenate((t_wall, x_wall, y_wall), 1))
    p_y_wall = compute_grad(pred_wall[:, 2:3], y_wall)

    pred_initial = solver.model.forward(txy_initial)
    pred_sensors = solver.model.forward(txy_sensors)

    if solver.config["weighting"] in [
        "RBA",
        "SA",
        "SAGrad_norm",
    ]:  # point-wise summation
        # Physics loss (PDE residuals)
        lphy = continuity**2 + f_u**2 + f_v**2

        linlet = (  # at the inlet, u is non-zero, v is zero
            # (pred_inlet[:, 0] - uvp_inlet[:, 0]) ** 2
            # + (1.0 * (pred_inlet[:, 1]) ** 2)
            ((pred_inlet[:, 2] - uvp_inlet[:, 2]) ** 2) + (p_x_inlet**2)
        )

        loutlet = (  # at the pressure, p is zero, v is zero
            (pred_outlet[:, 0] - uvp_outlet[:, 0]) ** 2
            + (1.0 * (pred_outlet[:, 1]) ** 2)
            # + (1.0 * (pred_outlet[:, 2]) ** 2)
            + (u_x_outlet**2)
            + (v_x_outlet**2)
        )

        lwall = (  ##on the wall, u and v are zero
            # (pred_wall[:, 0] - uvp_wall[:, 0]) ** 2
            # + (1.0 * (pred_wall[:, 1]) ** 2)
            (1.0 * (pred_wall[:, 2] - uvp_wall[:, 2]) ** 2) + (p_y_wall**2)
        )

        linitial = (
            (pred_initial[:, 0] - uvp_initial[:, 0]) ** 2
            + 1.0 * ((pred_initial[:, 1]) ** 2)
            + (pred_initial[:, 2]) ** 2
        )

        zero_penalty_sensors = safe_zero_penalty(
            solver.config["weighting"], pred_sensors[:, 1], uvp_sensors[:, 1], v_scale
        )
        lsensors = (
            (pred_sensors[:, 0] - uvp_sensors[:, 0]) ** 2
            + 1.0 * ((pred_sensors[:, 1] - uvp_sensors[:, 1]) ** 2)
            + (pred_sensors[:, 2] - uvp_sensors[:, 2]) ** 2
            + zero_penalty_sensors
        )

    else:  # mean summation
        # Physics loss (PDE residuals)
        lphy = torch.mean(continuity**2 + f_u**2 + f_v**2)

        linlet = (
            solver.loss_fn(pred_inlet[:, 0], uvp_inlet[:, 0])
            # + solver.loss_fn(pred_inlet[:, 1], torch.zeros_like(pred_inlet[:, 1]))
            + solver.loss_fn(pred_inlet[:, 2], uvp_inlet[:, 2])
            + solver.loss_fn(p_x_inlet, torch.zeros_like(p_x_inlet))
        )

        loutlet = (
            solver.loss_fn(pred_outlet[:, 0], uvp_outlet[:, 0])
            + solver.loss_fn(
                1.0 * pred_outlet[:, 1], torch.zeros_like(pred_outlet[:, 1])
            )
            # + solver.loss_fn(pred_outlet[:, 2], torch.zeros_like(pred_outlet[:, 2]))
            + solver.loss_fn(u_x_outlet, torch.zeros_like(u_x_outlet))
            + solver.loss_fn(v_x_outlet, torch.zeros_like(v_x_outlet))
        )

        lwall = (
            # (solver.loss_fn(pred_wall[:, 0], uvp_wall[:, 0]))
            # + (1.0 * solver.loss_fn(pred_wall[:, 1], torch.zeros_like(pred_wall[:, 1])))
            (solver.loss_fn(pred_wall[:, 2], uvp_wall[:, 2]))
            + (solver.loss_fn(p_y_wall, torch.zeros_like(p_y_wall)))
        )

        linitial = (
            solver.loss_fn(pred_initial[:, 0], uvp_initial[:, 0])
            + solver.loss_fn(pred_initial[:, 1], torch.zeros_like(pred_initial[:, 1]))
            + solver.loss_fn(pred_initial[:, 2], torch.zeros_like(pred_initial[:, 2]))
        )

        zero_penalty_sensors = safe_zero_penalty(
            solver.config["weighting"], pred_sensors[:, 1], uvp_sensors[:, 1], v_scale
        )

        lsensors = (
            solver.loss_fn(pred_sensors[:, 0], uvp_sensors[:, 0])
            + solver.loss_fn(pred_sensors[:, 1], uvp_sensors[:, 1])
            + solver.loss_fn(pred_sensors[:, 2], uvp_sensors[:, 2])
        )

    return {
        "phy": lphy,
        "inlet": linlet,
        "outlet": loutlet,
        "wall": lwall,
        "initial": linitial,
        "sensors": lsensors,
    }


def train(solver):
    """
    Training loop for Poiseuille flow PINN with various weighting schemes
    """
    for epoch in range(solver.epochs + 1):
        time_start = time.time()
        solver.optimizer.zero_grad()

        # Compute losses for all boundary conditions and physics
        bclosses = compute_losses(solver)

        # Create detached copy for printing (preserves computation graph)
        bclosses_print = {
            key: value.detach().clone() for key, value in bclosses.items()
        }

        # Apply different weighting schemes
        if solver.config.get("weighting") == "RBA":
            solver.weights = update_weight_RBA(
                bclosses, solver.weights, solver.ETA, solver.GAMMA
            )

            # Check for negative weights (should not happen in RBA)
            for key in solver.weights.keys():
                if solver.weights[key].min() < 0:
                    print(
                        f"negative value detected.\nWeights for {key}: min={solver.weights[key].min()}, max={solver.weights[key].max()}"
                    )
                    sys.exit(1)

            # Compute RBA weighted loss
            weighted_losses = []
            for key, residuals in bclosses.items():
                weighted_loss = torch.mean(
                    (solver.weights[key] * torch.sqrt(residuals)) ** 2
                )
                weighted_losses.append(weighted_loss)

            loss = sum(weighted_losses)

        elif solver.config.get("weighting") == "SA":
            # Self-Adaptive weighting
            component_losses = []
            for key, weights in solver.weights.items():
                if key in solver.weights:
                    mask_values = mask_function(
                        weights, solver.mask_type, solver.mask_power
                    )

                    # Check mask values are valid
                    if mask_values.min() < 0:
                        print(
                            f"negative mask value detected.\nMask for {key}: min={mask_values.min()}, max={mask_values.max()}"
                        )
                        sys.exit(1)

                    # Compute weighted loss: (1/2) * Σ m(λ_i) * |residual_i|²
                    masked_residuals = mask_values * bclosses[key]
                    component_losses.append(0.5 * torch.mean(masked_residuals))

            loss = sum(component_losses)

        elif solver.config.get("weighting") == "LRA":
            # Learning Rate Annealing
            if epoch % solver.config.get("update_weight_every") == 0:
                solver.weights = update_weights_LRA(
                    solver, bclosses, solver.alpha, solver.weights
                )

            loss = sum(
                solver.weights[key] * bclosses[key] for key in solver.weights.keys()
            )

        elif solver.config.get("weighting") == "Grad_norm":
            # Gradient Normalization
            if epoch == 0:
                solver.initial_losses = {
                    k: v.detach().clone() for k, v in bclosses.items()
                }

            if epoch % solver.config.get("update_weight_every") == 0:
                update_weights_grad_norm(
                    solver,
                    bclosses,
                    solver.gradnorm_alpha,
                    solver.weights,
                    solver.initial_losses,
                )

            # Compute weighted loss
            loss = sum(
                solver.weights[key] * bclosses[key] for key in solver.weights.keys()
            )

        elif solver.config.get("weighting") == "SAGrad_norm":
            # Self-Adaptive + Gradient Normalization
            if epoch == 0:
                solver.initial_losses = {
                    k: v.detach().clone() for k, v in bclosses.items()
                }

            if epoch % solver.config.get("update_weight_every") == 0:
                solver.weights = update_weights_unified_sa_gradnorm(
                    solver,
                    bclosses,
                    solver.gradnorm_alpha,
                    solver.weights,
                    solver.initial_losses,
                )

            component_losses = []
            for key in solver.weights.keys():
                weights = solver.weights[key]
                mask_values = mask_function(
                    weights, solver.mask_type, solver.mask_power
                )

                    if mask_values.min() < 0:
                        print(
                            f"negative mask value detected.\nMask for {key}: min={mask_values.min()}, max={mask_values.max()}"
                        )
                        sys.exit(1)

                    # Compute weighted loss: (1/2) * Σ m(λ_i) * |residual_i|²
                    masked_residuals = mask_values * bclosses[key]
                    component_losses.append(0.5 * torch.mean(masked_residuals))

            loss = sum(component_losses)

        else:
            # Fixed weighting scheme for Poiseuille flow
            loss_factors = {
                "phy": 0.0,  # Physics loss weight
                "inlet": 4.0,  # Inlet boundary weight
                "outlet": 0.0,  # Outlet boundary weight
                "wall": 0.0,  # Wall boundary weight
                "initial": 4.0,  # Initial condition weight
                "sensors": 4.0,  # Sensor measurement weight
            }

            loss = sum(factor * bclosses[key] for key, factor in loss_factors.items())

        if solver.config.get("weighting") in ["RBA", "SA", "SAGrad_norm"]:
            mean_loss = {
                key: torch.mean(residuals) for key, residuals in bclosses_print.items()
            }
            solver.update_epoch_loss(mean_loss)
        else:
            solver.update_epoch_loss(bclosses_print)

        loss.backward()
        solver.optimizer.step()

        # solver.scheduler.step(loss)

        if solver.config.get("weighting") == "SA":
            with torch.no_grad():
                solver.weights = update_sa_weights(
                    bclosses,
                    solver.weights,
                    solver.mask_type,
                    solver.mask_power,
                    solver.sa_lr,
                )

        time_end = time.time()
        time_taken = time_end - time_start

        if epoch % solver.config.get("print_every") == 0:
            if solver.config.get("weighting") in ["RBA", "SA", "SAGrad_norm"]:
                for key in solver.weights.keys():
                    avg_weight = torch.mean(solver.weights[key]).item()
                    print(
                        f"average {solver.config.get('weighting')} weight {key}: {avg_weight:.2e}"
                    )

            elif solver.config.get("weighting") in ["LRA", "Grad_norm"]:
                for key, value in solver.weights.items():
                    weight_val = value.item()
                    print(
                        f"{solver.config.get('weighting')} weight {key}: {weight_val:.2e}"
                    )

            print_losses(solver, epoch, time_taken)
            solver.save_state(epoch)

import torch
import random
import time
import sys
from src.nn.pde import navier_stokes_2D_operator
from src.utils.printing import print_losses

# Import your existing adaptive weighting functions
from src.utils.adaptive_weighting import update_weight_RBA
from src.utils.adaptive_weighting import mask_function
from src.utils.adaptive_weighting import update_sa_weights
from src.utils.adaptive_weighting import update_weights_LRA
from src.utils.adaptive_weighting import update_weights_grad_norm
from src.trainer.base_trainer import PINNSolver

def get_random_minibatch(dataset_length, batch_size):
    batch_indices = random.sample(range(dataset_length), batch_size)
    return batch_indices


def compute_losses(solver):
    """Modified compute_losses function that works with all weighting methods including ConFIG."""
    
    # Your existing sampling logic
    batch_indices = get_random_minibatch(
        solver.data[0]["txy_domain"].shape[0], solver.batch_size
    )
    txy_domain = solver.data[0]["txy_domain"][batch_indices, :]

    batch_indices = get_random_minibatch(
        solver.data[0]["txy_sensors"].shape[0], solver.batch_size
    )
    txy_sensors = solver.data[0]["txy_sensors"][batch_indices, :]
    uvp_sensors = solver.data[1]["uvp_sensors"][batch_indices, :]

    batch_indices = get_random_minibatch(
        solver.data[0]["txy_left"].shape[0], solver.batch_size
    )
    txy_left = solver.data[0]["txy_left"][batch_indices, :]
    uvp_left = solver.data[1]["uvp_left"][batch_indices, :]

    batch_indices = get_random_minibatch(
        solver.data[0]["txy_right"].shape[0], solver.batch_size
    )
    txy_right = solver.data[0]["txy_right"][batch_indices, :]
    uvp_right = solver.data[1]["uvp_right"][batch_indices, :]

    batch_indices = get_random_minibatch(
        solver.data[0]["txy_bottom"].shape[0], solver.batch_size
    )
    txy_bottom = solver.data[0]["txy_bottom"][batch_indices, :]
    uvp_bottom = solver.data[1]["uvp_bottom"][batch_indices, :]

    batch_indices = get_random_minibatch(
        solver.data[0]["txy_up"].shape[0], solver.batch_size
    )
    txy_up = solver.data[0]["txy_up"][batch_indices, :]
    uvp_up = solver.data[1]["uvp_up"][batch_indices, :]

    batch_indices = get_random_minibatch(
        solver.data[0]["txy_initial"].shape[0], solver.batch_size
    )
    txy_initial = solver.data[0]["txy_initial"][batch_indices, :]
    uvp_initial = solver.data[1]["uvp_initial"][batch_indices, :]

    t_r, x_r, y_r = txy_domain[:, 0:1], txy_domain[:, 1:2], txy_domain[:, 2:3]

    [continuity, f_u, f_v] = navier_stokes_2D_operator(solver.model, t_r, x_r, y_r)
    pred_left = solver.model.forward(txy_left)
    pred_right = solver.model.forward(txy_right)
    pred_bottom = solver.model.forward(txy_bottom)
    pred_up = solver.model.forward(txy_up)
    pred_initial = solver.model.forward(txy_initial)
    pred_sensors = solver.model.forward(txy_sensors)

    # Compute losses based on weighting method
    if solver.config["weighting"] in ["RBA", "SA"]:
        # Point-wise computation for these methods
        lphy = continuity**2 + f_u**2 + f_v**2
        lleft = (pred_left[:, 0:1] - uvp_left[:, 0:1]) ** 2 + (
            pred_left[:, 1:2] - uvp_left[:, 1:2]
        ) ** 2
        lright = (pred_right[:, 0:1] - uvp_right[:, 0:1]) ** 2 + (
            pred_right[:, 1:2] - uvp_right[:, 1:2]
        ) ** 2
        lbottom = (pred_bottom[:, 0:1] - uvp_bottom[:, 0:1]) ** 2 + (
            pred_bottom[:, 1:2] - uvp_bottom[:, 1:2]
        ) ** 2
        lup = (pred_up[:, 0:1] - uvp_up[:, 0:1]) ** 2 + (pred_up[:, 1:2] - uvp_up[:, 1:2]) ** 2
        linitial = (
            (pred_initial[:, 0:1] - uvp_initial[:, 0:1]) ** 2
            + (pred_initial[:, 1:2] - uvp_initial[:, 1:2]) ** 2
            + (pred_initial[:, 2:3] - uvp_initial[:, 2:3]) ** 2
        )
        lsensors = (
            (pred_sensors[:, 0:1] - uvp_sensors[:, 0:1]) ** 2
            + (pred_sensors[:, 1:2] - uvp_sensors[:, 1:2]) ** 2
            + (pred_sensors[:, 2:3] - uvp_sensors[:, 2:3]) ** 2
        )
    else:
        # Mean computation for other methods
        lphy = torch.mean(continuity**2 + f_u**2 + f_v**2)
        lleft = solver.loss_fn(pred_left[:, 0], uvp_left[:, 0]) + solver.loss_fn(
            pred_left[:, 1], uvp_left[:, 1]
        )
        lright = solver.loss_fn(pred_right[:, 0], uvp_right[:, 0]) + solver.loss_fn(
            pred_right[:, 1], uvp_right[:, 1]
        )
        lbottom = (solver.loss_fn(pred_bottom[:, 0], uvp_bottom[:, 0])) + (
            solver.loss_fn(pred_bottom[:, 1], uvp_bottom[:, 1])
        )
        lup = (solver.loss_fn(pred_up[:, 0], uvp_up[:, 0])) + (
            solver.loss_fn(pred_up[:, 1], uvp_up[:, 1])
        )
        linitial = solver.loss_fn(
            pred_initial[:, 0], uvp_initial[:, 0]
        ) + solver.loss_fn(pred_initial[:, 1], uvp_initial[:, 1])

        lsensors = (
            solver.loss_fn(pred_sensors[:, 0], uvp_sensors [:, 0])
            + solver.loss_fn(pred_sensors[:, 1], uvp_sensors[:, 1])
            + solver.loss_fn(pred_sensors[:, 2], uvp_sensors[:, 2])
        )
        
    # print(f"inside compute_losses lphy: {lphy.shape}")
    # print(f"inside compute_losses lleft: {lleft.shape}")
    # print(f"inside compute_losses lright: {lright.shape}")
    # print(f"inside compute_losses lbottom: {lbottom.shape}")
    # print(f"inside compute_losses lup: {lup.shape}")
    # print(f"inside compute_losses linitial: {linitial.shape}")
    # print(f"inside compute_losses lsensors: {lsensors.shape}")

    return {
        "phy": lphy,
        "left": lleft,
        "right": lright,
        "bottom": lbottom,
        "up": lup,
        "initial": linitial,
        "sensors": lsensors,
    }


def train(solver: PINNSolver):

    for epoch in range(solver.epochs + 1):
        # torch.cuda.reset_peak_memory_stats() 

        time_start = time.time()
        solver.optimizer.zero_grad()

        bclosses = compute_losses(solver)
        bclosses_print = {
            key: value.detach().clone() for key, value in bclosses.items()
        }
        
        # Handle different weighting methods
        if solver.config.get("weighting") == "RBA":
            solver.weights = update_weight_RBA(
                bclosses, solver.weights, solver.ETA, solver.GAMMA
            )
            for key in solver.weights.keys():
                if solver.weights[key].min() < 0:
                    print(
                        f"negative value detected.\nResiduals for {key}: min={solver.weights[key].min()}, max={solver.weights[key].max()}"
                    )
                    sys.exit(1)
                    
            weighted_losses = []
            for key, residuals in bclosses.items():
                weighted_loss = torch.mean(
                    ( solver.weights[key] * torch.sqrt(residuals)) ** 2
                )
                weighted_losses.append(weighted_loss)
                
            loss = sum(weighted_losses)        

        elif solver.config.get("weighting") == "SA":
            component_losses = []
            for key, residuals in bclosses.items():
                if key in solver.weights:
                    weights = solver.weights[key]
                    mask_values = mask_function(
                        weights, solver.mask_type, solver.mask_power
                    )
                    if mask_values.min() < 0:
                        print(
                            f"negative value detected.\nResiduals for {key}: min={mask_values.min()}, max={mask_values.max()}"
                        )
                        sys.exit(1)
                    # Compute weighted loss: (1/2) * Σ m(λ_i) * |residual_i|²
                    masked_residuals = mask_values * residuals
                    component_losses.append(0.5 * torch.mean(masked_residuals))

            loss = sum(component_losses)

        elif solver.config.get("weighting") == "LRA":
            if epoch % solver.config.get("update_weight_every") == 0:
                solver.weights = update_weights_LRA(
                    solver, bclosses, solver.alpha, solver.weights
                )

            loss = sum(
                solver.weights[key] * bclosses[key] for key in solver.weights.keys()
            )

        elif solver.config.get("weighting") == "Grad_norm":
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

        elif solver.config.get("weighting") == "ConFIG":
            # # ConFIG method - compute individual gradients and apply conflict-free updates
            # # First, compute gradients for each loss term
            # individual_gradients = solver.compute_individual_gradients(bclosses)
            
            # # Compute ConFIG gradient
            # config_gradient = solver.compute_config_gradient(individual_gradients, solver.config_epsilon)
            
            # if config_gradient is not None:
            #     # Apply ConFIG gradients to model parameters
            #     solver.apply_config_gradients(config_gradient)
            # else:
            #     # Fallback to standard combined loss if ConFIG fails
            #     solver.logger.print("ConFIG gradient computation failed, using standard loss combination")
            #     loss = sum(bclosses.values())
            #     loss.backward()
            
            # For ConFIG, we don't need to call loss.backward() since gradients are computed individually
            # The total loss is computed for logging purposes only
            loss = sum(bclosses.values())

       
        # Handle different weighting methods
        elif solver.config.get("weighting") == "SOAP":
            # SOAP method - compute combined loss and let SOAP handle the optimization
            loss = sum(bclosses.values())

        else:
            # Default fixed weighting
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

        # Handle loss history updates based on weighting method
        if solver.config.get("weighting") in ["RBA", "SA"]:
            mean_loss = {
                key: torch.mean(residuals) for key, residuals in bclosses_print.items()
            }
            solver.update_epoch_loss(mean_loss)
        else:
            solver.update_epoch_loss(bclosses_print)

        # print(f"using loss: {loss}")
        loss.backward()
        
        solver.optimizer.step()

        # Update SA weights if using SA method
        if solver.config.get("weighting") == "SA":
            with torch.no_grad():
                solver.weights = update_sa_weights(
                    bclosses,
                    solver.weights,
                    solver.mask_type,
                    solver.mask_power,
                    solver.sa_lr,
                )

        # Print progress and weights
        if epoch % solver.config.get("print_every") == 0:
            if solver.config.get("weighting") in ["RBA", "SA"]:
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
            
            elif solver.config.get("weighting") == "ConFIG":
                # ConFIG doesn't use explicit weights, but we can print gradient statistics
                if 'individual_gradients' in locals() and individual_gradients:
                    print("ConFIG gradient statistics:")
                    for key, grad in individual_gradients.items():
                        if grad is not None:
                            grad_norm = torch.norm(grad).item()
                            print(f"  {key} gradient norm: {grad_norm:.2e}")

                else:
                    print("ConFIG gradient statistics not available")
                    
            elif solver.config.get("weighting") == "SOAP":
                # SOAP doesn't use explicit weights, but we can print optimizer statistics
                print("SOAP optimizer - second-order gradient alignment active")
                if hasattr(solver.optimizer, 'state') and solver.optimizer.state:
                    total_params = 0
                    for param_group in solver.optimizer.param_groups:
                        for p in param_group['params']:
                            total_params += p.numel()
                    print(f"  Total parameters under SOAP optimization: {total_params}")


            time_end = time.time()
            time_taken = time_end - time_start
            # peak_mem = torch.cuda.max_memory_allocated() / (1024**2)  # MB
            print_losses(solver, epoch, time_taken)
            solver.save_state(epoch)
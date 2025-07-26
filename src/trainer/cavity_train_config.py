import torch
import random
import time
import sys
from src.nn.pde import navier_stokes_2D_operator
from src.utils.printing import print_losses
from src.utils.max_eigenvlaue_of_hessian import power_iteration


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
        gradients = []
        loss_values = []
        time_start = time.time()
        bclosses = compute_losses(solver)
        bclosses_print = {
            key: value.detach().clone() for key, value in bclosses.items()
        } 
        
        for i, loss in enumerate(bclosses.values()):
            solver.optimizer.zero_grad()
            loss.backward(retain_graph=True)
            grad = solver.config_optimizer.get_gradient_vector(solver.model)
            gradients.append(grad.clone())  # Clone to avoid reference issues
            loss_values.append(loss.item())
        
        # Apply ConFIG to get conflict-free direction
        config_grad = solver.config_optimizer.config_update(gradients)
        
        # Apply the conflict-free gradient
        solver.optimizer.zero_grad()
        solver.config_optimizer.apply_gradient_vector(solver.model, config_grad)
        solver.optimizer.step()
              
        solver.update_epoch_loss(bclosses_print)

        

        time_end = time.time()
        time_taken = time_end - time_start

        # Print progress and weights
        if epoch % solver.config.get("print_every") == 0:
          
            print_losses(solver, epoch, time_taken)
            solver.save_state(epoch)
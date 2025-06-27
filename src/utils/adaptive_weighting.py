import torch
import sys
import torch.nn as nn
from typing import Dict


def update_weight_RBA(bclosses, weights, ETA=0.5, GAMMA=0.5, logger=None):
    """
    RBA implementation based on the paper:
    "Residual-based attention in physics-informed neural networks"

    The update rule from the paper (Equation 12):
    λ^(k+1)_i ← γλ^k_i + η* |e_i| / ||e||_∞

    Args:
        bclosses: Dictionary of loss tensors for each loss term
        weights: Dictionary of current RBA weights (same keys as bclosses)
        ETA: Learning rate for RBA weights (η* in paper)
        GAMMA: Decay parameter (γ in paper)

    Returns:
        Updated weights dictionary
    """
    updated_weights = {}

    for key in bclosses.keys():
        if key in weights:
            residuals = bclosses[key]  # Shape: [batch_size] or scalar

            # Compute |e_i| / ||e||_∞ (normalized residuals)
            abs_residuals = torch.abs(residuals)
            max_residual = torch.max(abs_residuals)
            # print(f"key: {key}, max_residual: {max_residual:.2e}")
            # Avoid division by zero
            if max_residual > 1e-10:
                normalized_residuals = abs_residuals / max_residual
            else:
                normalized_residuals = torch.zeros_like(abs_residuals)
                if logger is not None:
                    logger.print(
                        f"warning: key: {key}, max_residual is too small: {max_residual}, setting normalized_residuals to zero"
                    )
                else:
                    print(
                        f"warning: key: {key}, max_residual is too small: {max_residual}, setting normalized_residuals to zero"
                    )
                sys.exit(1)

            # Apply the RBA update rule: λ^(k+1) = γλ^k + η* * normalized_residuals
            current_weights = weights[key]

            # RBA update equation
            updated_weights[key] = (
                GAMMA * current_weights + ETA * normalized_residuals
            ).detach()

    return updated_weights


def mask_function(lambda_vals, mask_type="polynomial", mask_power=2):
    """
    Mask function m(λ) that is nonnegative, differentiable, and strictly increasing

    From SA-PINN paper: "where the self-adaptation mask function m(λ) defined on [0,∞)
    is a nonnegative, differentiable on (0,+∞), strictly increasing function of λ"
    """
    if mask_type == "polynomial":
        # m(λ) = c * λ^q where c, q > 0
        # This is the most common choice in the paper
        return torch.clamp(lambda_vals, min=1e-6, max=1.0e2) ** mask_power

    elif mask_type == "sigmoid":
        # Modified sigmoid that doesn't saturate
        # m(λ) = λ * sigmoid(λ) - always increasing and unbounded
        sig = torch.sigmoid(lambda_vals)
        return lambda_vals * sig

    elif mask_type == "exponential":
        # m(λ) = exp(λ) - 1 (shifted exponential)
        return torch.expm1(lambda_vals)  # exp(λ) - 1, numerically stable

    elif mask_type == "softplus":
        # m(λ) = log(1 + exp(λ)) - smooth ReLU-like function
        return torch.nn.functional.softplus(lambda_vals)

    elif mask_type == "scaled_sigmoid":
        # m(λ) = scale * sigmoid(λ) where scale grows with λ
        # This creates a smooth transition that doesn't saturate
        scale = 1 + lambda_vals
        return scale * torch.sigmoid(lambda_vals)

    else:
        raise ValueError(f"Unknown mask type: {mask_type}")


def mask_derivative(lambda_vals, mask_type="polynomial", mask_power=2):
    """
    Derivative of the mask function m'(λ)
    Required for gradient computation in SA-PINN training
    """
    if mask_type == "polynomial":
        return mask_power * torch.clamp(lambda_vals, min=1e-66, max=1.0e2) ** (
            mask_power - 1
        )

    elif mask_type == "sigmoid":
        sig = torch.sigmoid(lambda_vals)
        # d/dλ [λ * sigmoid(λ)] = sigmoid(λ) + λ * sigmoid(λ) * (1 - sigmoid(λ))
        return sig + lambda_vals * sig * (1 - sig)

    elif mask_type == "exponential":
        return torch.exp(lambda_vals)

    elif mask_type == "softplus":
        return torch.sigmoid(lambda_vals)

    elif mask_type == "scaled_sigmoid":
        sig = torch.sigmoid(lambda_vals)
        # d/dλ [(1 + λ) * sigmoid(λ)]
        return sig + (1 + lambda_vals) * sig * (1 - sig)

    else:
        raise ValueError(f"Unknown mask type: {mask_type}")
    """
    Mask function m(λ) that is nonnegative, differentiable, and strictly increasing
    """
    if mask_type == "polynomial":
        # m(λ) = c * λ^q where c, q > 0
        return torch.clamp(lambda_vals, min=1e-8) ** mask_power
    elif mask_type == "sigmoid":
        # Smooth sigmoid mask
        return torch.sigmoid(lambda_vals)
    else:
        raise ValueError(f"Unknown mask type: {mask_type}")


def update_sa_weights(
    residuals_dict, sa_weights, mask_type="polynomial", mask_power=2, sa_lr=0.001
):
    """
    Update SA weights using gradient ascent
    """
    for key, residuals in residuals_dict.items():
        if residuals.min() < 0:
            print(
                f"negative value detetected.\nResiduals for {key}: min={residuals.min()}, max={residuals.max()}"
            )
            sys.exit(1)

        if key in sa_weights:
            weights = sa_weights[key]
            # Compute gradient of loss w.r.t. weights
            # ∇_λ L = (1/2) * m'(λ) * |residual|²
            with torch.enable_grad():
                # Compute derivative of mask function
                mprime = mask_derivative(weights, mask_type, mask_power)
                if mprime.min() < 0:
                    print(
                        f"negative value detetected.\nResiduals for {key}: min={mprime.min()}, max={mprime.max()}"
                    )
                    sys.exit(1)
                # Gradient ascent update (maximizing loss w.r.t. weights)
                residuals = residuals.detach().squeeze(-1)
                weight_gradient = 0.5 * mprime * residuals
                # Update weights with gradient ascent
                with torch.no_grad():
                    sa_weights[key] += sa_lr * weight_gradient
                    # sa_weights[key] = torch.clamp(sa_weights[key], min=1e-6)

    return sa_weights


def compute_gradients(model, loss):
    network_params = []
    for name, param in model.named_parameters():
        if param.requires_grad and "layers" in name:
            network_params.append(param)

    # Compute gradients with respect to the model's parameters
    loss_gradients = torch.autograd.grad(
        loss,
        network_params,
        create_graph=True,
    )

    # Apply torch.abs to each tensor in loss_gradients
    loss_gradients_abs = [torch.abs(g) for g in loss_gradients if g is not None]

    # Flatten all gradients into one tensor
    loss_gradients_flat = torch.cat([g.view(-1) for g in loss_gradients_abs])

    # Compute mean and max of the flattened gradients
    mean_grad = loss_gradients_flat.mean()
    max_grad = loss_gradients_flat.max()

    return max_grad, mean_grad


def update_weights_LRA(model, loss_list, alpha, weights):
    loss_grads = {}

    for loss_name, loss in loss_list.items():
        loss_grads[loss_name] = compute_gradients(model, loss)

    if loss_grads and "phy" in loss_grads:
        max_residual_grad = loss_grads["phy"][0]  # max_θn{|∇_θL_r(θ_n)|}

        for loss_name in loss_list:
            if loss_name != "phy" and loss_name in loss_grads:
                grad_mean = loss_grads[loss_name][1]  # |∇_θL_i(θ_n)|

                if grad_mean > 1e-8:  # Prevent division by zero
                    lambda_hat = max_residual_grad / grad_mean
                else:
                    lambda_hat = max_residual_grad / 1e-8

                # Correct moving average: λ_i = (1-α)λ_i + αλ̂_i
                weights[loss_name].data = (1.0 - alpha) * weights[
                    loss_name
                ].data + alpha * lambda_hat.detach()

    return weights


def update_weights_grad_norm(model, loss_list, alpha, weights, initial_losses):
    """
    Update weights using GradNorm algorithm for balancing multiple tasks.
    Reference: 'GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks'

    Args:
        model: The neural network model
        loss_list: Dictionary of task losses {task_name: loss_value}
        alpha: Asymmetry parameter (controls strength of rate balancing)
        weights: Dictionary of current task weights {task_name: weight}
        initial_losses: Dictionary of initial losses {task_name: initial_loss}

    Returns:
        Updated weights dictionary
    """
    device = next(model.parameters()).device

    shared_params = []
    for name, param in model.named_parameters():
        if param.requires_grad and "layers" in name:
            shared_params.append(param)

    # Step 1: Compute gradient norms G_i^W(t) for each task
    gradient_norms = {}

    for task_name, loss_value in loss_list.items():
        # Compute weighted loss: w_i(t) * L_i(t)
        weighted_loss = weights[task_name] * loss_value

        # Compute gradients of weighted loss w.r.t. shared parameters
        grads = torch.autograd.grad(
            weighted_loss,
            shared_params,
            create_graph=True,
        )

        # Compute L2 norm of gradients
        grad_norm = torch.norm(torch.cat([g.view(-1) for g in grads if g is not None]))
        gradient_norms[task_name] = grad_norm

    # Step 2: Compute average gradient norm G_W(t)
    G_avg = torch.stack(list(gradient_norms.values())).mean()

    # Step 3: Compute loss ratios L̃_i(t) = L_i(t) / L_i(0)
    loss_ratios = {}
    for task_name, loss_value in loss_list.items():
        # Add small epsilon to avoid division by zero
        loss_ratios[task_name] = loss_value.detach() / (
            initial_losses[task_name].item() + 1e-8
        )

    # Step 4: Compute relative inverse training rates r_i(t)
    avg_loss_ratio = sum(loss_ratios.values()) / len(loss_ratios)
    relative_rates = {}
    for task_name in loss_list.keys():
        relative_rates[task_name] = loss_ratios[task_name] / (avg_loss_ratio + 1e-8)

    # Step 5: Compute target gradient norms
    # Target: G_W(t) × [r_i(t)]^α
    target_norms = {}
    for task_name in loss_list.keys():
        target_norms[task_name] = G_avg * (relative_rates[task_name] ** alpha)

    # Step 6: Compute GradNorm loss L_grad
    # L_grad = Σ |G_i^W(t) - G_W(t) × [r_i(t)]^α|_1
    grad_norm_loss = torch.tensor(0.0, device=device, requires_grad=True)
    for task_name in loss_list.keys():
        grad_norm_loss = grad_norm_loss + torch.abs(
            gradient_norms[task_name] - target_norms[task_name].detach()
        )

    # Step 7: Compute gradients of L_grad w.r.t. weights w_i
    weight_params = [weights[task_name] for task_name in loss_list.keys()]

    try:
        gradnorm_grads = torch.autograd.grad(
            grad_norm_loss, weight_params, retain_graph=False, create_graph=True
        )
    except RuntimeError as e:
        print(f"GradNorm gradient computation failed: {e}")
        return -1

    # Step 8: Update weights using gradient ascent (since we want to maximize in direction of gradient)
    learning_rate = model.config.get(
        "gradnorm_lr", 0.001
    )  # Use separate LR for GradNorm

    with torch.no_grad():
        for idx, task_name in enumerate(loss_list.keys()):
            if gradnorm_grads[idx] is not None:
                weights[task_name] = (
                    weights[task_name] - learning_rate * gradnorm_grads[idx]
                )

                weights[task_name] = torch.clamp(weights[task_name], min=1e-8)

    # Step 9: Renormalize weights so that Σ w_i = T (number of tasks)
    with torch.no_grad():
        total_weight = sum(weights[task_name].item() for task_name in weights.keys())
        num_tasks = len(weights)

        if total_weight > 1e-8:  # Avoid division by zero
            for task_name in weights.keys():
                weights[task_name] = weights[task_name] * (num_tasks / total_weight)

    return weights


def update_weights_unified_sa_gradnorm(
    model: nn.Module,
    loss_list: Dict[str, torch.Tensor],
    alpha: float,
    weights: nn.ParameterDict,
    initial_losses: Dict[str, torch.Tensor],
    sa_lr: float = 0.001,
    beta: float = 0.5,  # Balance between GradNorm and SA
    mask_type: str = "polynomial",
    mask_power: int = 2,
):
    """
    Update weights using GradNorm algorithm for balancing multiple tasks.
    Reference: 'GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks'

    Args:
        model: The neural network model
        loss_list: Dictionary of task losses {task_name: loss_value}
        alpha: Asymmetry parameter (controls strength of rate balancing)
        weights: Dictionary of current task weights {task_name: weight}
        initial_losses: Dictionary of initial losses {task_name: initial_loss}

    Returns:
        Updated weights dictionary

    """

    weights_4grad_nrom = {key: torch.mean(value) for key, value in weights.items()}

    lost_weights_4grad_norm = {
        key: torch.mean(value) for key, value in loss_list.items()
    }
    initial_losses_4grad_norm = {
        key: torch.mean(value) for key, value in initial_losses.items()
    }

    sa_weights = update_sa_weights(
        loss_list, weights, mask_type, mask_power
    )  # inplcae-modification of weights

    gradnorm_weights = update_weights_grad_norm(
        model,
        lost_weights_4grad_norm,
        alpha,
        weights_4grad_nrom,
        initial_losses_4grad_norm,
    )

    gradnorm_weights_expanded = {}
    device = next(iter(weights.values())).device

    for key in weights.keys():
        scalar_weight = gradnorm_weights[key]

        target_shape = sa_weights[key].shape
        gradnorm_weights_expanded[key] = torch.full(
            target_shape, scalar_weight, device=device, dtype=sa_weights[key].dtype
        )

    for key in weights.keys():
        beta = 0.5
        weights[key].data = (1 - beta) * sa_weights[
            key
        ] + beta * gradnorm_weights_expanded[key]

    return weights

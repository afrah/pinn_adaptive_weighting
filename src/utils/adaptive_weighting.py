import torch


def adapt_weight_RBA(bclosses, weights, ETA=0.5, GAMMA=0.5):
    """
    Correct RBA implementation based on the paper:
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
            # Get the residuals (loss values) for this term
            residuals = bclosses[key]  # Shape: [batch_size] or scalar

            # Ensure residuals is a tensor with proper shape
            if residuals.dim() == 0:  # scalar
                residuals = residuals.unsqueeze(0)

            # Compute |e_i| / ||e||_∞ (normalized residuals)
            # This is the key normalization from the paper
            abs_residuals = torch.abs(residuals)
            max_residual = torch.max(abs_residuals)

            # Avoid division by zero
            if max_residual > 1e-10:
                normalized_residuals = abs_residuals / max_residual
            else:
                normalized_residuals = torch.zeros_like(abs_residuals)

            # Apply the RBA update rule: λ^(k+1) = γλ^k + η* * normalized_residuals
            current_weights = weights[key]

            # Ensure shapes match for broadcasting
            if current_weights.shape != normalized_residuals.shape:
                if normalized_residuals.numel() == 1:
                    # If single residual, broadcast to match weights shape
                    normalized_residuals = normalized_residuals.expand_as(
                        current_weights
                    )
                else:
                    # Reshape weights to match residuals if needed
                    current_weights = current_weights.view_as(normalized_residuals)

            # RBA update equation
            updated_weights[key] = (
                GAMMA * current_weights + ETA * normalized_residuals
            ).detach()

    return updated_weights


def mask_function(lambda_vals, mask_type="polynomial", mask_power=2):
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
    residuals_dict, sa_weights, mask_type="polynomial", mask_power=2, sa_lr=0.01
):
    """
    Update SA weights using gradient ascent
    """
    for key, residuals in residuals_dict.items():
        if key in sa_weights:
            weights = sa_weights[key]

            # Ensure dimensions match
            if weights.shape[0] != residuals.shape[0]:
                weights = weights[: residuals.shape[0]]

            # Compute gradient of loss w.r.t. weights
            # ∇_λ L = (1/2) * m'(λ) * |residual|²
            with torch.enable_grad():
                mask_values = mask_function(weights)

                # Compute derivative of mask function
                if mask_type == "polynomial":
                    mask_derivative = mask_power * (
                        torch.clamp(weights, min=1e-8) ** (mask_power - 1)
                    )
                elif mask_type == "sigmoid":
                    sigmoid_vals = torch.sigmoid(weights)
                    mask_derivative = sigmoid_vals * (1 - sigmoid_vals)

                # Gradient ascent update (maximizing loss w.r.t. weights)
                weight_gradient = 0.5 * mask_derivative * residuals.detach()

                # Update weights with gradient ascent
                with torch.no_grad():
                    sa_weights[key][: residuals.shape[0]] += sa_lr * weight_gradient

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


def update_weights_grad_stat(model, loss_list, alpha, weights):
    loss_grads = {}
    device = next(model.parameters()).device

    # Compute gradients for each loss
    for loss_name, loss in loss_list.items():
        loss_grads[loss_name] = compute_gradients(model, loss)

    if loss_grads:
        # Collect max gradients across all losses
        max_grads = torch.tensor(
            [grad[0] for grad in loss_grads.values()],
        ).to(device)
        mean_of_maxs = max_grads.mean()

        # Update weights for each loss
        weight_values = {}
        for loss in loss_list:
            if loss in loss_grads:
                grad_mean = loss_grads[loss][1]
                if grad_mean != 0:  # Prevent division by zero
                    weight_values[loss] = (
                        alpha * weights[loss].data
                        + (1.0 - alpha) * (mean_of_maxs / grad_mean).detach()
                    )
                else:
                    weight_values[loss] = (
                        alpha * weights[loss].data
                        + (1.0 - alpha) * (mean_of_maxs / 1.0e-7).detach()
                    )

        # Find the maximum weight value for normalization
        max_weight_value = max([w.max() for w in weight_values.values()])

        for loss in weight_values:
            weights[loss].data = weight_values[loss] / max_weight_value
    return weights


def update_weights_grad_norm(model, loss_list, alpha, weights, initial_losses):
    """
    Update weights using GradNorm algorithm for balancing multiple tasks.
    Reference: 'GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks'
    """
    device = next(model.parameters()).device
    network_params = []
    for name, param in model.named_parameters():
        if param.requires_grad and "layers" in name:
            network_params.append(param)

    # Compute gradient norms for each task
    gradient_norms = {}
    for loss_name, loss in loss_list.items():
        weighted_loss = weights[loss_name] * loss

        grad = torch.autograd.grad(
            weighted_loss, network_params, retain_graph=True, create_graph=True
        )
        grad_norm = torch.norm(torch.cat([g.view(-1) for g in grad]))
        gradient_norms[loss_name] = grad_norm

    # Compute the average gradient norm across tasks
    G_avg = torch.stack(list(gradient_norms.values())).mean()

    # Compute relative inverse training rate for each task
    task_loss_ratios = {}
    for loss_name, loss in loss_list.items():
        task_loss_ratios[loss_name] = loss.detach() / (initial_losses[loss_name] + 1e-8)

    r_hat = {}
    r_avg = sum(task_loss_ratios.values()) / len(task_loss_ratios)
    for loss_name in loss_list:
        r_hat[loss_name] = task_loss_ratios[loss_name] / r_avg

    # Compute GradNorm loss
    grad_norm_loss = 0.0
    for loss_name in loss_list:
        target = (G_avg * (r_hat[loss_name] ** alpha)).detach()
        grad_norm_loss += torch.abs(gradient_norms[loss_name] - target)

    # Update the weights
    gradnorm_grads = torch.autograd.grad(
        grad_norm_loss, [weights[k] for k in weights.keys()], retain_graph=True
    )
    with torch.no_grad():
        for idx, key in enumerate(weights.keys()):
            weights[key] -= model.config["lr"] * gradnorm_grads[idx]

    # Re-normalize the weights to sum to the number of tasks
    total_weight = sum([weights[k].item() for k in weights.keys()])
    with torch.no_grad():
        for key in weights.keys():
            weights[key] *= len(weights) / (total_weight + 1e-8)

    return weights

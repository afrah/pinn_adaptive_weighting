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

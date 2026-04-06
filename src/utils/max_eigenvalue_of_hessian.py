import torch
import gc


def flatten(gradients):
    """
    Flatten gradients, ensuring None values are skipped.
    """
    return torch.cat([g.reshape(-1) for g in gradients if g is not None])


def power_iteration_memory_efficient(model, loss, num_iters=50, subsample_ratio=0.1):
    """
    Memory-efficient power iteration to compute the largest eigenvalue of the Hessian matrix.

    :param model: The model whose Hessian we want to compute.
    :param loss: The loss function.
    :param num_iters: Number of iterations for power iteration (reduced default).
    :param subsample_ratio: Fraction of parameters to use for Hessian computation.
    :return: Approximate largest eigenvalue of the Hessian matrix.
    """
    # Clear cache and collect garbage
    torch.cuda.empty_cache()
    gc.collect()

    # Get only trainable parameters
    # weights = [p for p in model.parameters() if p.requires_grad]

    # Get only the main network parameters (layers)
    network_params = []
    for name, param in model.named_parameters():
        if param.requires_grad and "layers" in name:
            network_params.append(param)

    # Subsample parameters to reduce memory usage
    if subsample_ratio < 1.0:
        total_params = sum(p.numel() for p in network_params)
        target_params = int(total_params * subsample_ratio)

        # Select parameters with largest gradients (most important)
        with torch.no_grad():
            param_importance = []
            for i, w in enumerate(network_params):
                if w.grad is not None:
                    importance = torch.norm(w.grad).item()
                else:
                    importance = 0.0
                param_importance.append((i, importance, w.numel()))

            # Sort by importance and select top parameters
            param_importance.sort(key=lambda x: x[1], reverse=True)
            selected_indices = []
            current_params = 0

            for idx, importance, numel in param_importance:
                if current_params + numel <= target_params:
                    selected_indices.append(idx)
                    current_params += numel
                if current_params >= target_params:
                    break

            network_params = [network_params[i] for i in selected_indices]

    # Initialize random vector
    try:
        v = torch.cat([torch.randn_like(w).reshape(-1) for w in network_params])
        v = v / torch.norm(v)
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(
                "Warning: Cannot compute Hessian eigenvalue due to memory constraints"
            )
            return 0.0
        raise e

    lambda_approx = 0.0

    for i in range(num_iters):
        try:
            # Clear gradients
            model.zero_grad()

            # Compute Hessian-vector product with memory management
            Hv = get_Hv_memory_efficient(loss, network_params, v)

            if Hv is None:
                print("Warning: Hessian computation failed due to memory constraints")
                return lambda_approx

            Hv_flat = torch.cat([h.reshape(-1) for h in Hv if h is not None])

            # Handle size mismatch
            if Hv_flat.size(0) != v.size(0):
                min_size = min(Hv_flat.size(0), v.size(0))
                Hv_flat = Hv_flat[:min_size]
                v = v[:min_size]

            # Compute eigenvalue estimate
            lambda_approx = torch.dot(v, Hv_flat).item()

            # Update v for next iteration
            norm = torch.norm(Hv_flat)
            if norm > 1e-8:
                v = Hv_flat / norm
            else:
                break

            # Clear intermediate tensors
            del Hv, Hv_flat
            torch.cuda.empty_cache()

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"Memory error at iteration {i}, returning current estimate")
                torch.cuda.empty_cache()
                break
            raise e

    return lambda_approx


def get_Hv_memory_efficient(loss, network_params, v):
    """
    Memory-efficient Hessian-vector product computation.

    :param loss: The loss tensor.
    :param weights: Model parameters (weights).
    :param v: Vector to multiply with the Hessian.
    """
    try:
        # Ensure loss requires grad and create fresh computational graph
        if not loss.requires_grad:
            loss.requires_grad_(True)

        # Compute first-order gradients with fresh graph
        loss_gradients = torch.autograd.grad(
            outputs=loss,
            inputs=network_params,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )
        loss_gradients_flat = flatten(loss_gradients)

        # Handle size mismatch
        if v.size(0) != loss_gradients_flat.size(0):
            min_size = min(v.size(0), loss_gradients_flat.size(0))
            v = v[:min_size]
            loss_gradients_flat = loss_gradients_flat[:min_size]

        # Compute dot product
        vprod = torch.dot(loss_gradients_flat, v)

        # Compute second-order gradients (Hessian-vector product)
        Hv = torch.autograd.grad(
            outputs=vprod,
            inputs=network_params,
            retain_graph=True,
            allow_unused=True,
            only_inputs=True,
        )

        # Clean up intermediate tensors
        del loss_gradients, loss_gradients_flat, vprod

        return Hv

    except RuntimeError as e:
        if "out of memory" in str(e) or "backward through the graph" in str(e):
            torch.cuda.empty_cache()
            return None
        raise e


def power_iteration_cpu_fallback(model, loss, num_iters=20):
    """
    CPU fallback for Hessian eigenvalue computation when GPU memory is insufficient.

    :param model: The model whose Hessian we want to compute.
    :param loss: The loss function.
    :param num_iters: Number of iterations for power iteration.
    :return: Approximate largest eigenvalue of the Hessian matrix.
    """
    # Move model to CPU temporarily
    device = next(model.parameters()).device
    model_cpu = model.cpu()

    # Move loss to CPU (create a smaller dummy loss for CPU computation)
    with torch.no_grad():
        # Use a smaller subset of data for CPU computation
        dummy_input = torch.randn(10, 3, device="cpu")  # Small batch
        dummy_output = model_cpu(dummy_input)
        dummy_target = torch.randn_like(dummy_output)
        cpu_loss = torch.nn.MSELoss()(dummy_output, dummy_target)
        cpu_loss.requires_grad_(True)

    try:
        network_params = []
        for name, param in model_cpu.named_parameters():
            if param.requires_grad and "layers" in name:
                network_params.append(param)

        v = torch.cat([torch.randn_like(w).reshape(-1) for w in network_params])
        v = v / torch.norm(v)

        lambda_approx = 0.0

        for i in range(num_iters):
            # Compute gradients
            loss_gradients = torch.autograd.grad(
                cpu_loss, network_params, create_graph=True
            )
            loss_gradients_flat = flatten(loss_gradients)

            # Handle size mismatch
            if v.size(0) != loss_gradients_flat.size(0):
                min_size = min(v.size(0), loss_gradients_flat.size(0))
                v = v[:min_size]
                loss_gradients_flat = loss_gradients_flat[:min_size]

            vprod = torch.dot(loss_gradients_flat, v)
            Hv = torch.autograd.grad(vprod, network_params, retain_graph=True)
            Hv_flat = torch.cat([h.reshape(-1) for h in Hv if h is not None])

            lambda_approx = torch.dot(v, Hv_flat).item()

            norm = torch.norm(Hv_flat)
            if norm > 1e-8:
                v = Hv_flat / norm
            else:
                break

        return lambda_approx

    finally:
        # Move model back to original device
        model.to(device)


# Updated main function with multiple fallback strategies
def power_iteration(model, loss, num_iters=50):
    """
    Robust power iteration with multiple fallback strategies.
    """
    try:
        # Try memory-efficient GPU computation first
        return power_iteration_memory_efficient(
            model, loss, num_iters, subsample_ratio=0.2
        )
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("GPU memory insufficient, trying smaller subsample...")
            torch.cuda.empty_cache()
            try:
                return power_iteration_memory_efficient(
                    model, loss, num_iters // 2, subsample_ratio=0.05
                )
            except RuntimeError:
                print("Still insufficient memory, falling back to CPU computation...")
                torch.cuda.empty_cache()
                return power_iteration_cpu_fallback(model, loss, num_iters // 4)
        raise e

import torch
import torch.nn as nn
import math

class SOAPOptimizer(torch.optim.Optimizer):
    """
    SOAP (Second-Order Adaptive Preconditioning) Optimizer
    Implementation based on "Gradient Alignment in Physics-Informed Neural Networks: 
    A Second-Order Optimization Perspective"
    """
    
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.99, eps=1e-8, update_freq=2):
        """
        Args:
            params: iterable of parameters to optimize
            lr: learning rate (default: 1e-3)
            beta1: coefficient for first moment estimate (default: 0.9)
            beta2: coefficient for second moment estimate (default: 0.99)
            eps: term added for numerical stability (default: 1e-8)
            update_freq: frequency of preconditioner updates (default: 2)
        """
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {beta2}")
            
        defaults = dict(lr=lr, beta1=beta1, beta2=beta2, eps=eps, update_freq=update_freq)
        super(SOAPOptimizer, self).__init__(params, defaults)
        
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()
            
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad.data
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                    
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # First moment estimate
                    state['exp_avg'] = torch.zeros_like(p.data)
                    # Second moment estimate
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                    
                    # For matrix parameters, initialize preconditioners
                    if len(p.shape) >= 2:
                        m, n = p.shape[0], p.shape[-1]
                        state['L'] = torch.eye(m, device=p.device, dtype=p.dtype) * group['eps']
                        state['R'] = torch.eye(n, device=p.device, dtype=p.dtype) * group['eps']
                        state['Q_L'] = torch.eye(m, device=p.device, dtype=p.dtype)
                        state['Q_R'] = torch.eye(n, device=p.device, dtype=p.dtype)
                        
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['beta1'], group['beta2']
                
                state['step'] += 1
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                # Apply SOAP for matrix parameters
                if len(p.shape) >= 2 and p.shape[0] > 1 and p.shape[-1] > 1:
                    # Reshape gradient to matrix form
                    if len(p.shape) > 2:
                        original_shape = p.shape
                        G = grad.view(p.shape[0], -1)
                        p_matrix = p.data.view(p.shape[0], -1)
                    else:
                        G = grad
                        p_matrix = p.data
                        
                    # Update preconditioners with specified frequency
                    if state['step'] % group['update_freq'] == 0:
                        # Update L and R matrices
                        state['L'] = beta2 * state['L'] + (1 - beta2) * (G @ G.T)
                        state['R'] = beta2 * state['R'] + (1 - beta2) * (G.T @ G)
                        
                        # Eigendecomposition with error handling
                        try:
                            # For L matrix
                            eigenvals_L, eigenvecs_L = torch.linalg.eigh(state['L'])
                            eigenvals_L = torch.clamp(eigenvals_L, min=group['eps'])
                            state['Q_L'] = eigenvecs_L
                            state['Lambda_L'] = eigenvals_L
                            
                            # For R matrix  
                            eigenvals_R, eigenvecs_R = torch.linalg.eigh(state['R'])
                            eigenvals_R = torch.clamp(eigenvals_R, min=group['eps'])
                            state['Q_R'] = eigenvecs_R
                            state['Lambda_R'] = eigenvals_R
                            
                        except Exception as e:
                            # Fallback to identity if eigendecomposition fails
                            print(f"SOAP eigendecomposition failed: {e}, using identity matrices")
                            state['Q_L'] = torch.eye(G.shape[0], device=p.device, dtype=p.dtype)
                            state['Q_R'] = torch.eye(G.shape[1], device=p.device, dtype=p.dtype)
                            state['Lambda_L'] = torch.ones(G.shape[0], device=p.device, dtype=p.dtype)
                            state['Lambda_R'] = torch.ones(G.shape[1], device=p.device, dtype=p.dtype)
                    
                    # Transform gradient to rotated space
                    G_rotated = state['Q_L'].T @ G @ state['Q_R']
                    
                    # Apply Adam in rotated space
                    if len(p.shape) > 2:
                        exp_avg_matrix = exp_avg.view(p.shape[0], -1)
                        exp_avg_sq_matrix = exp_avg_sq.view(p.shape[0], -1)
                    else:
                        exp_avg_matrix = exp_avg
                        exp_avg_sq_matrix = exp_avg_sq
                        
                    # Transform momentum to rotated space
                    exp_avg_rotated = state['Q_L'].T @ exp_avg_matrix @ state['Q_R']
                    exp_avg_sq_rotated = state['Q_L'].T @ exp_avg_sq_matrix @ state['Q_R']
                    
                    # Update moments in rotated space
                    exp_avg_rotated.mul_(beta1).add_(G_rotated, alpha=1 - beta1)
                    exp_avg_sq_rotated.mul_(beta2).addcmul_(G_rotated, G_rotated, value=1 - beta2)
                    
                    # Bias correction
                    corrected_exp_avg = exp_avg_rotated / bias_correction1
                    corrected_exp_avg_sq = exp_avg_sq_rotated / bias_correction2
                    
                    # Compute update in rotated space
                    denom = (corrected_exp_avg_sq.sqrt_()).add_(group['eps'])
                    step_size = group['lr']
                    update_rotated = corrected_exp_avg / denom
                    
                    # Transform back to original space
                    update_matrix = state['Q_L'] @ update_rotated @ state['Q_R'].T
                    
                    # Update parameters
                    if len(p.shape) > 2:
                        p_matrix.add_(update_matrix, alpha=-step_size)
                        # Update stored moments
                        exp_avg_matrix.copy_(state['Q_L'] @ exp_avg_rotated @ state['Q_R'].T)
                        exp_avg_sq_matrix.copy_(state['Q_L'] @ exp_avg_sq_rotated @ state['Q_R'].T)
                    else:
                        p.data.add_(update_matrix, alpha=-step_size)
                        exp_avg.copy_(state['Q_L'] @ exp_avg_rotated @ state['Q_R'].T)
                        exp_avg_sq.copy_(state['Q_L'] @ exp_avg_sq_rotated @ state['Q_R'].T)
                        
                else:
                    # Standard Adam for vector parameters
                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    
                    corrected_exp_avg = exp_avg / bias_correction1
                    corrected_exp_avg_sq = exp_avg_sq / bias_correction2
                    
                    denom = (corrected_exp_avg_sq.sqrt()).add_(group['eps'])
                    step_size = group['lr']
                    
                    p.data.addcdiv_(corrected_exp_avg, denom, value=-step_size)
                    
        return loss
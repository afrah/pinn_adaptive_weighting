
import torch
import torch.nn as nn
from typing import List


class ConFIGOptimizer(torch.optim.Optimizer):
    """ConFIG algorithm implementation for conflict-free gradients"""
    
    @staticmethod
    def get_gradient_vector(model: nn.Module) -> torch.Tensor:
        """Extract gradients as a single vector"""
        grads = []
        for param in model.parameters():
            if param.grad is not None:
                grads.append(param.grad.view(-1))
        return torch.cat(grads) if grads else torch.tensor([])
    
    @staticmethod
    def apply_gradient_vector(model: nn.Module, grad_vector: torch.Tensor):
        """Apply gradient vector to model parameters"""
        idx = 0
        for param in model.parameters():
            if param.grad is not None:
                param_size = param.grad.numel()
                param.grad.data = grad_vector[idx:idx + param_size].view(param.grad.shape)
                idx += param_size
    
    @staticmethod
    def config_update(gradients: List[torch.Tensor]) -> torch.Tensor:
        """
        ConFIG algorithm: Calculate conflict-free gradient direction
        
        The key insight: Instead of simply summing conflicting gradients,
        ConFIG finds a direction that has positive dot product with each
        individual gradient, ensuring progress on all objectives.
        """
        if len(gradients) <= 1:
            return gradients[0] if gradients else torch.tensor([])
        
        # Filter out zero gradients
        non_zero_grads = [g for g in gradients if torch.norm(g) > 1e-8]
        if len(non_zero_grads) <= 1:
            return non_zero_grads[0] if non_zero_grads else torch.zeros_like(gradients[0])
        
        # Stack gradients into matrix G where each column is a gradient ; i.e G = [g_1, g_2, ... g_n]
        G = torch.stack(non_zero_grads, dim=1)  # [param_dim, num_losses]
        
        # Compute the conflict-free direction using the ConFIG formula:
        # g_config = (sum_i g_i^T * g_u) * g_u
        # where g_u = G * (G^T * G)^(-1) * 1_m
        
        try:
            # Compute Gram matrix and its inverse
            GTG = G.T @ G  # [num_losses, num_losses]
            
            # Add small regularization for numerical stability
            reg = 1e-6 * torch.eye(GTG.size(0), device=GTG.device)
            GTG_reg = GTG + reg
            
            ones = torch.ones(len(non_zero_grads), 1, device=G.device)
            
            # Solve the linear system instead of computing inverse for stability
            coeffs = torch.linalg.solve(GTG_reg, ones).squeeze()  # [num_losses]
            
            # Compute the conflict-free direction
            g_u = G @ coeffs  # [param_dim]
            
            # Final ConFIG direction
            scaling = sum(grad.dot(g_u) for grad in non_zero_grads)
            g_config = scaling * g_u
            
            return g_config
            
        except (torch.linalg.LinAlgError, RuntimeError) as e:
            # Fallback to simple averaging if matrix operations fail
            print(f"Warning: ConFIG computation failed ({e}), falling back to gradient averaging")
            return torch.stack(non_zero_grads).mean(dim=0)

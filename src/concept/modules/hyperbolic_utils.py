"""
Hyperbolic geometry utilities for contrastive learning.

This module implements Poincaré ball operations for hyperbolic contrastive learning,
based on implementations from HCL, poincare-embeddings, and related works.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


def artanh(x: torch.Tensor) -> torch.Tensor:
    """
    Inverse hyperbolic tangent with numerical stability.
    
    Args:
        x: Input tensor, clamped to [-1+eps, 1-eps]
        
    Returns:
        artanh(x)
    """
    x = x.clamp(-1 + 1e-5, 1 - 1e-5)
    return (torch.log(1 + x) - torch.log(1 - x)) * 0.5


def project(x: torch.Tensor, c: float = 1.0, eps: float = 1e-3) -> torch.Tensor:
    """
    Safe projection on the Poincaré ball for numerical stability.
    
    Projects points to ensure they stay within the ball: ||x|| < (1-eps)/sqrt(c)
    
    Args:
        x: Points on the Poincaré ball [..., dim]
        c: Ball negative curvature (default: 1.0)
        eps: Epsilon for numerical stability (default: 1e-3)
        
    Returns:
        Projected points on the manifold
    """
    c = torch.as_tensor(c, device=x.device, dtype=x.dtype)
    norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-5)
    maxnorm = (1 - eps) / (c ** 0.5)
    cond = norm > maxnorm
    projected = x / norm * maxnorm
    return torch.where(cond, projected, x)


def lambda_x(x: torch.Tensor, c: float = 1.0, keepdim: bool = False) -> torch.Tensor:
    """
    Compute the conformal factor λ^c_x for a point on the Poincaré ball.
    
    λ^c_x = 2 / (1 - c * ||x||^2)
    
    Args:
        x: Point on the Poincaré ball [..., dim]
        c: Ball negative curvature (default: 1.0)
        keepdim: Whether to keep the last dimension
        
    Returns:
        Conformal factor
    """
    c = torch.as_tensor(c, device=x.device, dtype=x.dtype)
    return 2 / (1 - c * x.pow(2).sum(-1, keepdim=keepdim))


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """
    Möbius addition in hyperbolic space.
    
    x ⊕_c y = ((1 + 2c<x,y> + c||y||^2)x + (1 - c||x||^2)y) / (1 + 2c<x,y> + c^2||x||^2||y||^2)
    
    Args:
        x: First point on Poincaré ball [..., dim]
        y: Second point on Poincaré ball [..., dim]
        c: Ball negative curvature (default: 1.0)
        
    Returns:
        Result of Möbius addition
    """
    c = torch.as_tensor(c, device=x.device, dtype=x.dtype)
    x2 = x.pow(2).sum(dim=-1, keepdim=True)
    y2 = y.pow(2).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
    return num / (denom + 1e-5)


def poincare_dist(x: torch.Tensor, y: torch.Tensor, c: float = 1.0, keepdim: bool = False) -> torch.Tensor:
    """
    Distance on the Poincaré ball.
    
    d_c(x, y) = (2/√c) * artanh(√c * ||(-x) ⊕_c y||)
    
    Args:
        x: First point on Poincaré ball [..., dim]
        y: Second point on Poincaré ball [..., dim]
        c: Ball negative curvature (default: 1.0)
        keepdim: Whether to keep the last dimension
        
    Returns:
        Geodesic distance between x and y
    """
    c = torch.as_tensor(c, device=x.device, dtype=x.dtype)
    sqrt_c = c ** 0.5
    dist_c = artanh(sqrt_c * mobius_add(-x, y, c).norm(dim=-1, p=2, keepdim=keepdim))
    return dist_c * 2 / sqrt_c


def expmap0(u: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """
    Exponential map for Poincaré ball model from origin.
    
    Exp^c_0(u) = tanh(√c/2 * ||u||) * u / (√c * ||u||)
    
    Args:
        u: Speed vector in Euclidean space [..., dim]
        c: Ball negative curvature (default: 1.0)
        
    Returns:
        Point on Poincaré ball
    """
    c = torch.as_tensor(c, device=u.device, dtype=u.dtype)
    sqrt_c = c ** 0.5
    u_norm = torch.clamp_min(u.norm(dim=-1, keepdim=True, p=2), 1e-5)
    gamma_1 = torch.tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm)
    return gamma_1


class RiemannianGradient(torch.autograd.Function):
    """
    Riemannian gradient scaling for Poincaré ball.
    
    Scales gradients by the conformal factor: (1 - c||x||^2)^2 / 4
    """
    
    @staticmethod
    def forward(ctx, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, c)
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        x, c = ctx.saved_tensors
        scale = (1 - c * x.pow(2).sum(-1, keepdim=True)).pow(2) / 4
        return grad_output * scale, None


class ToPoincare(nn.Module):
    """
    Module which maps points in n-dim Euclidean space to n-dim Poincaré ball.
    
    This is the main layer for converting Euclidean embeddings to hyperbolic space.
    """
    
    def __init__(
        self,
        c: float = 1.0,
        train_c: bool = False,
        train_x: bool = False,
        ball_dim: Optional[int] = None,
        riemannian: bool = True,
    ):
        """
        Initialize ToPoincare layer.
        
        Args:
            c: Ball negative curvature (default: 1.0)
            train_c: Whether to make c a learnable parameter
            train_x: Whether to use a learnable origin point
            ball_dim: Dimension of the Poincaré ball (required if train_x=True)
            riemannian: Whether to apply Riemannian gradient scaling
        """
        super(ToPoincare, self).__init__()
        
        if train_x:
            if ball_dim is None:
                raise ValueError(
                    "if train_x=True, ball_dim has to be integer, got {}".format(ball_dim)
                )
            self.xp = nn.Parameter(torch.zeros((ball_dim,)))
        else:
            self.register_parameter("xp", None)

        if train_c:
            self.c = nn.Parameter(torch.Tensor([c,]))
        else:
            self.c = c

        self.train_x = train_x
        self.riemannian = riemannian

        if riemannian:
            # Store a reference to c for Riemannian gradient
            self.grad_fix = lambda x, c_val: RiemannianGradient.apply(x, c_val)
        else:
            self.grad_fix = lambda x, c_val: x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map Euclidean embeddings to Poincaré ball.
        
        Args:
            x: Euclidean embeddings [batch_size, dim] or [..., dim]
            
        Returns:
            Points on Poincaré ball
        """
        # Get curvature value (handle both float and Parameter)
        if isinstance(self.c, nn.Parameter):
            c_val = self.c
        else:
            c_val = torch.as_tensor(self.c, device=x.device, dtype=x.dtype)
        
        # Convert to scalar for operations that need it
        c_scalar = c_val.item() if isinstance(c_val, torch.Tensor) and c_val.numel() == 1 else float(c_val)
        
        if self.train_x:
            xp = project(expmap0(self.xp, c=c_scalar), c=c_scalar)
            result = expmap(xp, x, c=c_scalar)
        else:
            result = expmap0(x, c=c_scalar)
        
        result = project(result, c=c_scalar)
        return self.grad_fix(result, c_val)
    
    def extra_repr(self) -> str:
        c_val = self.c if isinstance(self.c, float) else self.c.item()
        return "c={}, train_x={}".format(c_val, self.train_x)


def expmap(x: torch.Tensor, u: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """
    Exponential map for Poincaré ball model from point x.
    
    Exp^c_x(u) = x ⊕_c tanh(√c/2 * λ_x * ||u||) * u / (√c * ||u||)
    
    Args:
        x: Starting point on Poincaré ball [..., dim]
        u: Speed vector [..., dim]
        c: Ball negative curvature (default: 1.0)
        
    Returns:
        End point on Poincaré ball
    """
    c = torch.as_tensor(c, device=x.device, dtype=x.dtype)
    sqrt_c = c ** 0.5
    u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), 1e-5)
    second_term = (
        torch.tanh(sqrt_c / 2 * lambda_x(x, c, keepdim=True) * u_norm)
        * u
        / (sqrt_c * u_norm)
    )
    gamma_1 = mobius_add(x, second_term, c)
    return gamma_1


class HyperbolicDistanceLayer(nn.Module):
    """
    Layer for computing hyperbolic distances between points on Poincaré ball.
    """
    
    def __init__(self, c: float = 1.0):
        """
        Initialize HyperbolicDistanceLayer.
        
        Args:
            c: Ball negative curvature (default: 1.0). Can be a float or nn.Parameter.
        """
        super(HyperbolicDistanceLayer, self).__init__()
        self.c = c

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute hyperbolic distance between two sets of points.
        
        Args:
            x1: First set of points [..., dim]
            x2: Second set of points [..., dim] (broadcastable with x1)
            c: Optional curvature override (tensor or float)
            
        Returns:
            Distances [..., 1] if keepdim=True, else [...]
        """
        c_val = c if c is not None else self.c
        # Convert to scalar for poincare_dist
        if isinstance(c_val, torch.Tensor):
            c_scalar = c_val.item() if c_val.numel() == 1 else float(c_val)
        else:
            c_scalar = float(c_val)
        return poincare_dist(x1, x2, c=c_scalar, keepdim=True)

    def extra_repr(self) -> str:
        c_val = self.c.item() if isinstance(self.c, torch.Tensor) else self.c
        return "c={}".format(c_val)


def hyperbolic_logits(
    embs_1: torch.Tensor,
    embs_2: torch.Tensor,
    to_poincare: ToPoincare,
    dist_layer: HyperbolicDistanceLayer,
    logit_scale: torch.Tensor,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute hyperbolic contrastive logits using negative hyperbolic distance.
    
    Args:
        embs_1: First set of embeddings [batch_size, dim]
        embs_2: Second set of embeddings [batch_size, dim]
        to_poincare: ToPoincare layer for mapping to hyperbolic space
        dist_layer: HyperbolicDistanceLayer for computing distances
        logit_scale: Logit scale parameter (temperature)
        
    Returns:
        Logits matrix [batch_size, batch_size] where logits[i,j] = -d_hyp(embs_1[i], embs_2[j]) * scale
    """
    # Map to Poincaré ball
    hyp_embs_1 = to_poincare(embs_1)
    hyp_embs_2 = to_poincare(embs_2)
    
    # Compute pairwise distances
    # Expand for broadcasting: [batch_size, 1, dim] and [1, batch_size, dim]
    hyp_embs_1_expanded = hyp_embs_1.unsqueeze(1)  # [batch_size, 1, dim]
    hyp_embs_2_expanded = hyp_embs_2.unsqueeze(0)  # [1, batch_size, dim]
    
    # Compute distances: [batch_size, batch_size, 1] -> [batch_size, batch_size]
    distances = dist_layer(hyp_embs_1_expanded, hyp_embs_2_expanded, c=c).squeeze(-1)
    
    # Use negative distance as logits (closer = higher logit)
    logits = -distances * logit_scale.exp()
    
    return logits

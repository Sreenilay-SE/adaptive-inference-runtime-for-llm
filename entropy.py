"""
Entropy computation utilities for adaptive inference.

Computes Shannon entropy from next-token logits to measure
model uncertainty at each transformer layer.
"""

import torch
import torch.nn.functional as F


def compute_entropy(logits: torch.Tensor) -> float:
    """
    Compute Shannon entropy from logits.
    
    Args:
        logits: Raw logits tensor of shape (vocab_size,) or (1, vocab_size)
        
    Returns:
        Scalar entropy value (float). Lower = more confident.
    """
    # Flatten to 1D if needed
    if logits.dim() > 1:
        logits = logits[-1]  # Take last token position
    
    # Softmax to get probability distribution
    probs = F.softmax(logits, dim=-1)
    
    # Shannon entropy: H(p) = -sum(p * log(p))
    # Add small epsilon to avoid log(0)
    log_probs = torch.log(probs + 1e-10)
    entropy = -torch.sum(probs * log_probs).item()
    
    return entropy


def compute_uncertainty_score(entropy: float, max_entropy: float = 10.0) -> float:
    """
    Normalize entropy to a 0-1 uncertainty score.
    
    Args:
        entropy: Raw entropy value
        max_entropy: Maximum expected entropy (for normalization)
        
    Returns:
        Uncertainty score between 0 (confident) and 1 (uncertain)
    """
    return min(entropy / max_entropy, 1.0)


def should_exit_early(entropy: float, threshold: float) -> bool:
    """
    Decide whether to exit inference early.
    
    Args:
        entropy: Current layer entropy
        threshold: Entropy threshold for early exit
        
    Returns:
        True if entropy is low enough to exit
    """
    return entropy < threshold

"""
Profiling utilities for adaptive inference runtime.

Tracks latency, estimates FLOPs, and computes savings
from adaptive early exit.
"""

import time


class InferenceProfiler:
    """Simple profiler for tracking inference metrics."""
    
    def __init__(self):
        self._start_time = None
        self._end_time = None
    
    def start(self):
        """Start timing."""
        self._start_time = time.perf_counter()
    
    def stop(self):
        """Stop timing."""
        self._end_time = time.perf_counter()
    
    def get_latency_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        if self._start_time is None or self._end_time is None:
            return 0.0
        return (self._end_time - self._start_time) * 1000


def estimate_flops_per_layer(hidden_size: int = 768, seq_length: int = 50,
                              num_heads: int = 12) -> float:
    """
    Rough FLOP estimate for one transformer layer.
    
    This is an approximation based on standard transformer FLOPs:
    - Self-attention: ~4 * seq_len * hidden^2 + 2 * seq_len^2 * hidden
    - FFN: ~8 * seq_len * hidden^2
    
    Args:
        hidden_size: Model hidden dimension (768 for DistilGPT2)
        seq_length: Input sequence length
        num_heads: Number of attention heads
        
    Returns:
        Approximate FLOPs for one layer
    """
    # Self-attention QKV projections + output projection
    attn_flops = 4 * seq_length * (hidden_size ** 2)
    # Attention scores
    attn_scores = 2 * seq_length * seq_length * hidden_size
    # FFN (2 linear layers with 4x expansion)
    ffn_flops = 8 * seq_length * (hidden_size ** 2)
    
    return attn_flops + attn_scores + ffn_flops


def compute_savings(trace: dict) -> dict:
    """
    Compute savings metrics from a runtime trace.
    
    Args:
        trace: Runtime trace dictionary with executed/skipped layers
        
    Returns:
        Dictionary with savings metrics
    """
    total = trace["total_layers"]
    executed = len(trace["executed_layers"])
    skipped = len(trace["skipped_layers"])
    
    layers_saved_pct = (skipped / total * 100) if total > 0 else 0
    
    # Estimate FLOP savings
    flops_per_layer = estimate_flops_per_layer()
    total_flops = total * flops_per_layer
    used_flops = executed * flops_per_layer
    saved_flops = total_flops - used_flops
    
    return {
        "layers_executed": executed,
        "layers_skipped": skipped,
        "total_layers": total,
        "layer_savings_pct": round(layers_saved_pct, 1),
        "total_flops": total_flops,
        "used_flops": used_flops,
        "saved_flops": saved_flops,
        "flop_savings_pct": round((saved_flops / total_flops * 100) if total_flops > 0 else 0, 1),
    }

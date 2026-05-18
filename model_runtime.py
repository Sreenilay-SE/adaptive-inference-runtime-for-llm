"""
Adaptive Inference Runtime for DistilGPT2.

Executes transformer layers sequentially with entropy-based early exit.
Optionally escalates to OpenAI API when uncertainty remains high.
"""

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from entropy import compute_entropy, should_exit_early
from profiler_utils import InferenceProfiler


def _get_last_logits(logits: torch.Tensor) -> torch.Tensor:
    """Safely extract logits for the last token position, regardless of tensor dims."""
    if logits.dim() == 3:
        return logits[0, -1, :]     # [batch, seq, vocab] -> [vocab]
    elif logits.dim() == 2:
        return logits[-1, :]        # [seq, vocab] -> [vocab]
    else:
        return logits               # Already 1D [vocab]


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

@torch.no_grad()
def load_model(device: str = None):
    """
    Load DistilGPT2 model and tokenizer.
    
    Returns:
        (model, tokenizer, device)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
    model = GPT2LMHeadModel.from_pretrained("distilgpt2")
    model.to(device)
    model.eval()
    
    # Set pad token
    tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer, device


# ---------------------------------------------------------------------------
# Adaptive Inference (Core Logic)
# ---------------------------------------------------------------------------

@torch.no_grad()
def adaptive_generate(model, tokenizer, prompt: str, device: str,
                      entropy_threshold: float = 1.5,
                      max_new_tokens: int = 50) -> dict:
    """
    Generate text with entropy-based adaptive early exit.
    
    For each new token, we run through DistilGPT2's transformer blocks
    one by one. After each block, we project hidden states to logits
    via lm_head and compute entropy. If entropy drops below the threshold,
    we skip the remaining layers.
    """
    profiler = InferenceProfiler()
    profiler.start()
    
    # Tokenize input
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    # DistilGPT2 architecture access
    transformer = model.transformer
    lm_head = model.lm_head
    wte = transformer.wte
    wpe = transformer.wpe
    ln_f = transformer.ln_f
    blocks = transformer.h  # 6 transformer blocks
    drop = transformer.drop  # Dropout (identity in eval mode)
    
    total_layers = len(blocks)
    generated_ids = input_ids.clone()
    
    per_token_traces = []
    all_exit_layers = []
    
    for token_step in range(max_new_tokens):
        seq_len = generated_ids.shape[1]
        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        
        # Embeddings: [batch=1, seq_len, hidden=768]
        inputs_embeds = wte(generated_ids)
        position_embeds = wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds
        hidden_states = drop(hidden_states)
        
        # Run layers one by one
        token_entropy_values = []
        token_executed_layers = []
        token_skipped_layers = []
        exit_layer = total_layers - 1
        
        for layer_idx, block in enumerate(blocks):
            # GPT2Block handles causal masking internally
            outputs = block(hidden_states)
            hidden_states = outputs[0]
            # Some transformers versions squeeze batch dim — restore it
            if hidden_states.dim() == 2:
                hidden_states = hidden_states.unsqueeze(0)
            token_executed_layers.append(layer_idx)
            
            # Compute entropy from intermediate logits (clone to avoid side effects)
            h_for_entropy = ln_f(hidden_states.clone())
            logits = lm_head(h_for_entropy)
            last_token_logits = _get_last_logits(logits)
            
            entropy = compute_entropy(last_token_logits)
            token_entropy_values.append(entropy)
            
            # Check early exit
            if should_exit_early(entropy, entropy_threshold):
                exit_layer = layer_idx
                token_skipped_layers = list(range(layer_idx + 1, total_layers))
                break
        else:
            token_skipped_layers = []
        
        # Final logits from exit point
        final_h = ln_f(hidden_states)
        logits = lm_head(final_h)
        next_token_logits = _get_last_logits(logits)
        
        # Greedy sampling
        next_token = torch.argmax(next_token_logits).unsqueeze(0).unsqueeze(0)
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        
        per_token_traces.append({
            "token_step": token_step,
            "token": tokenizer.decode(next_token[0]),
            "executed_layers": token_executed_layers,
            "skipped_layers": token_skipped_layers,
            "entropy_values": token_entropy_values,
            "exit_layer": exit_layer,
        })
        all_exit_layers.append(exit_layer)
        
        if next_token.item() == tokenizer.eos_token_id:
            break
    
    profiler.stop()
    
    # Decode generated text
    output_ids = generated_ids[0, input_ids.shape[1]:]
    output_text = tokenizer.decode(output_ids, skip_special_tokens=True)
    
    # Aggregate metrics
    avg_entropy_per_layer = []
    for layer_idx in range(total_layers):
        layer_entropies = [
            t["entropy_values"][layer_idx]
            for t in per_token_traces
            if layer_idx < len(t["entropy_values"])
        ]
        avg_entropy_per_layer.append(
            sum(layer_entropies) / len(layer_entropies) if layer_entropies else 0
        )
    
    avg_exit = sum(all_exit_layers) / len(all_exit_layers) if all_exit_layers else total_layers
    avg_exit_int = int(round(avg_exit))
    agg_executed = list(range(min(avg_exit_int + 1, total_layers)))
    agg_skipped = list(range(min(avg_exit_int + 1, total_layers), total_layers))
    
    final_entropies = [t["entropy_values"][-1] for t in per_token_traces if t["entropy_values"]]
    avg_final_entropy = sum(final_entropies) / len(final_entropies) if final_entropies else 0
    needs_escalation = avg_final_entropy > entropy_threshold
    
    trace = {
        "prompt": prompt,
        "output": output_text,
        "executed_layers": agg_executed,
        "skipped_layers": agg_skipped,
        "entropy_values": avg_entropy_per_layer,
        "exit_layer": avg_exit_int,
        "latency_ms": round(profiler.get_latency_ms(), 2),
        "total_layers": total_layers,
        "routed_to_openai": False,
        "needs_escalation": needs_escalation,
        "avg_final_entropy": round(avg_final_entropy, 4),
        "per_token_traces": per_token_traces,
        "tokens_generated": len(per_token_traces),
    }
    
    return trace


# ---------------------------------------------------------------------------
# Full Inference (Baseline — no early exit)
# ---------------------------------------------------------------------------

@torch.no_grad()
def full_inference(model, tokenizer, prompt: str, device: str,
                   max_new_tokens: int = 50) -> dict:
    """
    Standard full inference (all layers, no early exit).
    Used as baseline for comparison.
    """
    profiler = InferenceProfiler()
    profiler.start()
    
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    
    profiler.stop()
    
    output_text = tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True)
    total_layers = len(model.transformer.h)
    
    return {
        "prompt": prompt,
        "output": output_text,
        "executed_layers": list(range(total_layers)),
        "skipped_layers": [],
        "entropy_values": [],
        "exit_layer": total_layers - 1,
        "latency_ms": round(profiler.get_latency_ms(), 2),
        "total_layers": total_layers,
        "routed_to_openai": False,
    }


# ---------------------------------------------------------------------------
# OpenAI Escalation
# ---------------------------------------------------------------------------

def escalate_to_openai(prompt: str, api_key: str,
                       model_name: str = "gpt-4o-mini") -> dict:
    """
    Escalate a query to OpenAI API when local model is uncertain.
    
    Args:
        prompt: The user prompt
        api_key: OpenAI API key
        model_name: OpenAI model to use
        
    Returns:
        Response dictionary with routing metadata
    """
    try:
        from openai import OpenAI
        
        client = OpenAI(api_key=api_key)
        
        profiler = InferenceProfiler()
        profiler.start()
        
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Provide clear, concise answers."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=200,
            temperature=0.7,
        )
        
        profiler.stop()
        
        return {
            "output": response.choices[0].message.content,
            "routed_to_openai": True,
            "routed_model": model_name,
            "reason": "High uncertainty — entropy remained above threshold after all layers",
            "latency_ms": round(profiler.get_latency_ms(), 2),
        }
    
    except Exception as e:
        return {
            "output": f"OpenAI escalation failed: {str(e)}",
            "routed_to_openai": True,
            "routed_model": model_name,
            "reason": "Escalation attempted but failed",
            "latency_ms": 0,
            "error": str(e),
        }

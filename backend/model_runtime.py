import time
import asyncio
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from .entropy import compute_entropy
from .routing_engine import RoutingEngine

def _get_last_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 3:
        return logits[0, -1, :]
    elif logits.dim() == 2:
        return logits[-1, :]
    else:
        return logits

@torch.no_grad()
def load_model(device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
    model = GPT2LMHeadModel.from_pretrained("distilgpt2")
    model.to(device)
    model.eval()
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, device

@torch.no_grad()
async def adaptive_generate_stream(model, tokenizer, prompt: str, device: str, routing_engine: RoutingEngine, max_new_tokens: int = 50, websocket_manager=None, websocket=None):
    """
    Async generator that streams adaptive inference events.
    """
    start_time = time.time()
    
    # Event: Tokenization Started
    if websocket_manager and websocket:
        await websocket_manager.send_message({
            "event": "tokenization_started",
            "prompt": prompt
        }, websocket)
        
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    if websocket_manager and websocket:
        await websocket_manager.send_message({
            "event": "tokenization_completed",
            "input_tokens": input_ids[0].tolist(),
            "input_length": input_ids.shape[1]
        }, websocket)
        
    transformer = model.transformer
    lm_head = model.lm_head
    wte = transformer.wte
    wpe = transformer.wpe
    ln_f = transformer.ln_f
    blocks = transformer.h
    drop = transformer.drop
    
    total_layers = len(blocks)
    generated_ids = input_ids.clone()
    
    for token_step in range(max_new_tokens):
        seq_len = generated_ids.shape[1]
        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        
        inputs_embeds = wte(generated_ids)
        position_embeds = wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds
        hidden_states = drop(hidden_states)
        
        if websocket_manager and websocket:
            await websocket_manager.send_message({
                "event": "token_generation_started",
                "token_step": token_step
            }, websocket)
            
        exit_layer = total_layers - 1
        entropy_history = []
        skipped_layers = []
        
        for layer_idx, block in enumerate(blocks):
            layer_start_time = time.time()
            
            if websocket_manager and websocket:
                await websocket_manager.send_message({
                    "event": "layer_execution_started",
                    "layer_id": layer_idx,
                    "status": "executing",
                    "token_step": token_step
                }, websocket)
            
            # Artificial Hackathon Demo Delay
            await asyncio.sleep(0.05)
                
            outputs = block(hidden_states)
            hidden_states = outputs[0]
            if hidden_states.dim() == 2:
                hidden_states = hidden_states.unsqueeze(0)
                
            # Compute entropy at this layer
            h_for_entropy = ln_f(hidden_states.clone())
            logits = lm_head(h_for_entropy)
            last_token_logits = _get_last_logits(logits)
            
            entropy = compute_entropy(last_token_logits)
            entropy_history.append(entropy)
            layer_execution_time = (time.time() - layer_start_time) * 1000
            
            if websocket_manager and websocket:
                await websocket_manager.send_message({
                    "event": "layer_execution_completed",
                    "layer_id": layer_idx,
                    "status": "completed",
                    "entropy": entropy,
                    "confidence": max(0, 1.0 - (entropy / 5.0)), # Pseudo-confidence mapping
                    "execution_time": layer_execution_time,
                    "token_step": token_step
                }, websocket)
                
            action, reason = routing_engine.evaluate_layer(layer_idx, entropy)
            
            if action == 'EARLY_EXIT':
                exit_layer = layer_idx
                skipped_layers = list(range(layer_idx + 1, total_layers))
                if websocket_manager and websocket:
                    await websocket_manager.send_message({
                        "event": "early_exit_triggered",
                        "exit_layer": exit_layer,
                        "skipped_layers": skipped_layers,
                        "reason": reason,
                        "token_step": token_step
                    }, websocket)
                    
                    for skipped in skipped_layers:
                        await websocket_manager.send_message({
                            "event": "layer_skipped",
                            "layer_id": skipped,
                            "status": "skipped",
                            "token_step": token_step
                        }, websocket)
                break
                
        # Final logits
        final_h = ln_f(hidden_states)
        logits = lm_head(final_h)
        next_token_logits = _get_last_logits(logits).clone()
        
        # Apply repetition penalty to prevent looping during extreme early exits
        penalty = 1.5
        for token_id in set(generated_ids[0].tolist()):
            if next_token_logits[token_id] > 0:
                next_token_logits[token_id] /= penalty
            else:
                next_token_logits[token_id] *= penalty
                
        next_token = torch.argmax(next_token_logits).unsqueeze(0).unsqueeze(0)
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        
        token_str = tokenizer.decode(next_token[0])
        
        if websocket_manager and websocket:
            await websocket_manager.send_message({
                "event": "token_created",
                "token_id": next_token.item(),
                "token_str": token_str,
                "token_step": token_step
            }, websocket)
            
        if next_token.item() == tokenizer.eos_token_id:
            break
            
    latency_ms = (time.time() - start_time) * 1000
    output_ids = generated_ids[0, input_ids.shape[1]:]
    output_text = tokenizer.decode(output_ids, skip_special_tokens=True)
    
    final_entropy = entropy_history[-1] if entropy_history else 0.0
    needs_escalation, esc_reason = routing_engine.check_escalation(final_entropy)
    
    if needs_escalation and websocket_manager and websocket:
         await websocket_manager.send_message({
             "event": "escalation_triggered",
             "reason": esc_reason
         }, websocket)
         
    return {
        "generated_text": output_text,
        "needs_escalation": needs_escalation,
        "latency_ms": latency_ms,
        "tokens_generated": len(output_ids)
    }

async def escalate_to_openai_stream(prompt: str, api_key: str, websocket_manager=None, websocket=None):
    from openai import AsyncOpenAI
    import time
    import asyncio
    
    start_time = time.time()
    try:
        client = AsyncOpenAI(api_key=api_key)
        
        if websocket_manager and websocket:
             await websocket_manager.send_message({
                 "event": "openai_escalation_started",
                 "model": "gpt-4o-mini"
             }, websocket)
             
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Provide clear, concise answers."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=200,
            temperature=0.7,
        )
        latency_ms = (time.time() - start_time) * 1000
        output = response.choices[0].message.content
        
        if websocket_manager and websocket:
             await websocket_manager.send_message({
                 "event": "openai_escalation_completed",
                 "output": output,
                 "latency_ms": latency_ms
             }, websocket)
             
        return {
            "output": output,
            "latency_ms": latency_ms,
            "error": None
        }
    except Exception as e:
        return {
            "output": f"Escalation failed: {str(e)}",
            "latency_ms": (time.time() - start_time) * 1000,
            "error": str(e)
        }

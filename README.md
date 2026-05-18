# Adaptive Inference Runtime for LLMs

**Entropy-driven dynamic computation for transformer models.**

An adaptive inference system that dynamically reduces computation by using entropy-based early exits on DistilGPT2, with optional escalation to OpenAI for high-uncertainty queries.

---

## Features

- **Adaptive Layer Execution** — Skip unnecessary transformer layers when the model is already confident
- **Entropy-Based Routing** — Shannon entropy measures uncertainty after each layer to drive exit decisions
- **Runtime Observability** — Layer heatmaps, entropy trajectories, exit timelines, and compute savings
- **OpenAI Escalation** — Automatically route difficult queries to stronger models
- **Compute Profiling** — FLOP estimation, latency comparison, and savings metrics

## Architecture

```
User Prompt → Tokenization → Layer-by-Layer Execution
                                    ↓
                              Entropy Check
                              ↙         ↘
                    Low Entropy       High Entropy
                    (Early Exit)      (Continue / Escalate)
                         ↓                    ↓
                   Local Response      OpenAI Response
                         ↓                    ↓
                    Dashboard Visualization
```

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## File Structure

| File | Purpose |
|------|---------|
| `app.py` | Streamlit dashboard — UI, controls, layout |
| `model_runtime.py` | Adaptive inference engine, OpenAI escalation |
| `entropy.py` | Shannon entropy computation utilities |
| `visualization.py` | Plotly charts with cyberpunk theme |
| `profiler_utils.py` | Latency tracking and FLOP estimation |

## How It Works

1. DistilGPT2 has **6 transformer blocks**
2. For each generated token, we execute blocks **one at a time**
3. After each block, we project hidden states → logits via `lm_head` and compute **Shannon entropy**
4. If entropy drops below the threshold → **early exit** (skip remaining layers)
5. If entropy stays high after all layers → optionally **escalate to OpenAI**

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| Entropy Threshold | 1.5 | Lower = more aggressive early exit |
| Max New Tokens | 40 | Maximum tokens to generate |
| Auto-Escalate | Off | Send high-uncertainty queries to OpenAI |

## Tech Stack

- **Frontend**: Streamlit
- **Model**: DistilGPT2 (HuggingFace Transformers)
- **Compute**: PyTorch
- **Visualization**: Plotly
- **Escalation**: OpenAI API

## License

MIT — Built for hackathon demonstration purposes.

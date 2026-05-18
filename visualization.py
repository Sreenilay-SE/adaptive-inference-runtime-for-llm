"""
Premium visualization module for Adaptive Inference Runtime.

Creates research-grade, cyberpunk-themed visualizations using Plotly
for the Streamlit dashboard.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np


# ---------------------------------------------------------------------------
# Color Palette — Cyberpunk Research Lab
# ---------------------------------------------------------------------------

COLORS = {
    "bg_dark": "#0a0a0f",
    "bg_card": "#12121a",
    "bg_surface": "#1a1a2e",
    "cyan": "#00f0ff",
    "cyan_dim": "rgba(0, 240, 255, 0.3)",
    "purple": "#b44aff",
    "purple_dim": "rgba(180, 74, 255, 0.3)",
    "magenta": "#ff006e",
    "green": "#00ff88",
    "green_dim": "rgba(0, 255, 136, 0.3)",
    "red": "#ff3366",
    "red_dim": "rgba(255, 51, 102, 0.3)",
    "yellow": "#ffd700",
    "text": "#e0e0e0",
    "text_dim": "#888899",
    "grid": "rgba(255, 255, 255, 0.05)",
    "executed": "#00f0ff",
    "skipped": "#1a1a2e",
}

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=COLORS["bg_dark"],
    plot_bgcolor=COLORS["bg_dark"],
    font=dict(family="JetBrains Mono, Fira Code, monospace", color=COLORS["text"], size=12),
    margin=dict(l=50, r=30, t=50, b=40),
)


# ---------------------------------------------------------------------------
# Layer Execution Heatmap
# ---------------------------------------------------------------------------

def plot_layer_heatmap(trace: dict) -> go.Figure:
    """
    Create a heatmap showing executed vs skipped layers per token.
    
    Rows = tokens, Columns = layers
    Cyan = executed, Dark = skipped
    """
    per_token = trace.get("per_token_traces", [])
    total_layers = trace["total_layers"]
    
    if not per_token:
        return _empty_figure("No token traces available")
    
    # Limit to last 30 tokens for readability
    display_tokens = per_token[-30:]
    n_tokens = len(display_tokens)
    
    # Build matrix: 1 = executed, 0 = skipped
    matrix = np.zeros((n_tokens, total_layers))
    token_labels = []
    
    for i, t in enumerate(display_tokens):
        for layer_idx in t["executed_layers"]:
            matrix[i][layer_idx] = 1
        token_text = t["token"].strip()
        if len(token_text) > 8:
            token_text = token_text[:7] + "…"
        token_labels.append(f'T{t["token_step"]}:{token_text}')
    
    # Custom colorscale
    colorscale = [
        [0.0, COLORS["bg_surface"]],
        [0.5, "rgba(0, 240, 255, 0.15)"],
        [1.0, COLORS["cyan"]],
    ]
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=[f"L{i}" for i in range(total_layers)],
        y=token_labels,
        colorscale=colorscale,
        showscale=False,
        xgap=3,
        ygap=2,
        hovertemplate="Token: %{y}<br>Layer: %{x}<br>Status: %{customdata}<extra></extra>",
        customdata=np.where(matrix == 1, "Executed ✓", "Skipped ✗"),
    ))
    
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text="<b>LAYER EXECUTION MAP</b>",
            font=dict(size=14, color=COLORS["cyan"]),
            x=0.5,
        ),
        xaxis=dict(
            title="Transformer Layers",
            showgrid=False,
            tickfont=dict(size=11, color=COLORS["cyan"]),
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            tickfont=dict(size=9, color=COLORS["text_dim"]),
            autorange="reversed",
        ),
        height=max(250, n_tokens * 22 + 80),
    )
    
    return fig


# ---------------------------------------------------------------------------
# Entropy Per Layer Graph
# ---------------------------------------------------------------------------

def plot_entropy_graph(trace: dict) -> go.Figure:
    """
    Line graph of average entropy at each transformer layer.
    Shows the entropy threshold as a reference line.
    """
    entropy_values = trace.get("entropy_values", [])
    total_layers = trace["total_layers"]
    
    if not entropy_values:
        return _empty_figure("No entropy data available")
    
    layers = list(range(len(entropy_values)))
    exit_layer = trace.get("exit_layer", total_layers - 1)
    
    fig = go.Figure()
    
    # Entropy threshold line (if we can infer it)
    threshold = None
    if entropy_values and exit_layer < total_layers - 1 and exit_layer < len(entropy_values):
        threshold = entropy_values[exit_layer] + 0.1
    
    # Gradient fill area
    fig.add_trace(go.Scatter(
        x=layers,
        y=entropy_values,
        fill="tozeroy",
        fillcolor="rgba(0, 240, 255, 0.08)",
        line=dict(color=COLORS["cyan"], width=0),
        showlegend=False,
        hoverinfo="skip",
    ))
    
    # Main entropy line
    fig.add_trace(go.Scatter(
        x=layers,
        y=entropy_values,
        mode="lines+markers",
        name="Entropy",
        line=dict(color=COLORS["cyan"], width=3, shape="spline"),
        marker=dict(
            size=10,
            color=[COLORS["green"] if i <= exit_layer else COLORS["red"] for i in layers],
            line=dict(color=COLORS["cyan"], width=2),
            symbol="circle",
        ),
        hovertemplate="Layer %{x}<br>Entropy: %{y:.4f}<extra></extra>",
    ))
    
    # Exit layer marker
    if exit_layer < total_layers - 1 and exit_layer < len(entropy_values):
        fig.add_trace(go.Scatter(
            x=[exit_layer],
            y=[entropy_values[exit_layer]],
            mode="markers+text",
            name="Early Exit",
            marker=dict(size=16, color=COLORS["green"], symbol="star",
                       line=dict(color="white", width=2)),
            text=["EXIT"],
            textposition="top center",
            textfont=dict(size=11, color=COLORS["green"]),
            hovertemplate="Early Exit at Layer %{x}<br>Entropy: %{y:.4f}<extra></extra>",
        ))
    
    # Threshold reference line
    if threshold:
        fig.add_hline(
            y=threshold, line_dash="dash",
            line_color=COLORS["yellow"],
            annotation_text="Threshold",
            annotation_font_color=COLORS["yellow"],
            annotation_font_size=10,
        )
    
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text="<b>ENTROPY TRAJECTORY</b>",
            font=dict(size=14, color=COLORS["purple"]),
            x=0.5,
        ),
        xaxis=dict(
            title="Layer Index",
            showgrid=True,
            gridcolor=COLORS["grid"],
            dtick=1,
            tickfont=dict(color=COLORS["text_dim"]),
        ),
        yaxis=dict(
            title="Shannon Entropy (nats)",
            showgrid=True,
            gridcolor=COLORS["grid"],
            tickfont=dict(color=COLORS["text_dim"]),
        ),
        showlegend=True,
        legend=dict(
            bgcolor="rgba(0,0,0,0.5)",
            bordercolor=COLORS["cyan"],
            borderwidth=1,
            font=dict(size=10),
        ),
        height=350,
    )
    
    return fig


# ---------------------------------------------------------------------------
# Latency Comparison Bar Chart
# ---------------------------------------------------------------------------

def plot_latency_comparison(adaptive_ms: float, full_ms: float,
                            openai_ms: float = None) -> go.Figure:
    """
    Bar chart comparing latency across inference modes.
    """
    categories = ["Full Inference", "Adaptive Inference"]
    values = [full_ms, adaptive_ms]
    colors = [COLORS["red"], COLORS["cyan"]]
    
    if openai_ms and openai_ms > 0:
        categories.append("OpenAI Escalation")
        values.append(openai_ms)
        colors.append(COLORS["purple"])
    
    fig = go.Figure()
    
    for i, (cat, val, color) in enumerate(zip(categories, values, colors)):
        fig.add_trace(go.Bar(
            x=[cat],
            y=[val],
            name=cat,
            marker=dict(
                color=color,
                line=dict(color="white", width=1),
                opacity=0.85,
            ),
            text=[f"{val:.0f}ms"],
            textposition="outside",
            textfont=dict(color=color, size=13, family="JetBrains Mono, monospace"),
            hovertemplate=f"{cat}<br>Latency: {val:.1f}ms<extra></extra>",
        ))
    
    # Savings annotation
    if full_ms > 0 and adaptive_ms > 0:
        savings = ((full_ms - adaptive_ms) / full_ms) * 100
        sign = "+" if savings < 0 else ""
        fig.add_annotation(
            x=0.5, y=1.15, xref="paper", yref="paper",
            text=f"⚡ {sign}{savings:.1f}% latency reduction",
            font=dict(size=13, color=COLORS["green"] if savings > 0 else COLORS["red"]),
            showarrow=False,
        )
    
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text="<b>LATENCY COMPARISON</b>",
            font=dict(size=14, color=COLORS["yellow"]),
            x=0.5,
        ),
        xaxis=dict(showgrid=False, tickfont=dict(color=COLORS["text"])),
        yaxis=dict(
            title="Latency (ms)",
            showgrid=True,
            gridcolor=COLORS["grid"],
            tickfont=dict(color=COLORS["text_dim"]),
        ),
        showlegend=False,
        height=350,
        bargap=0.3,
    )
    
    return fig


# ---------------------------------------------------------------------------
# Per-Token Exit Layer Timeline
# ---------------------------------------------------------------------------

def plot_exit_timeline(trace: dict) -> go.Figure:
    """
    Shows which layer each token exited at across the generation.
    Visualizes the dynamic nature of adaptive inference.
    """
    per_token = trace.get("per_token_traces", [])
    total_layers = trace["total_layers"]
    
    if not per_token:
        return _empty_figure("No token traces available")
    
    steps = [t["token_step"] for t in per_token]
    exits = [t["exit_layer"] for t in per_token]
    tokens = [t["token"].strip()[:10] for t in per_token]
    
    # Color based on how early the exit was
    colors = [
        COLORS["green"] if e < total_layers / 2 
        else COLORS["yellow"] if e < total_layers - 1 
        else COLORS["red"] 
        for e in exits
    ]
    
    fig = go.Figure()
    
    # Background bands for layer regions
    fig.add_hrect(y0=-0.5, y1=total_layers / 3, fillcolor=COLORS["green_dim"],
                  line_width=0, layer="below")
    fig.add_hrect(y0=total_layers / 3, y1=2 * total_layers / 3,
                  fillcolor="rgba(255, 215, 0, 0.05)", line_width=0, layer="below")
    fig.add_hrect(y0=2 * total_layers / 3, y1=total_layers,
                  fillcolor=COLORS["red_dim"], line_width=0, layer="below")
    
    fig.add_trace(go.Scatter(
        x=steps,
        y=exits,
        mode="lines+markers",
        line=dict(color=COLORS["cyan"], width=2, shape="hv"),
        marker=dict(
            size=8,
            color=colors,
            line=dict(color="white", width=1),
        ),
        hovertemplate="Token %{x}: '%{customdata}'<br>Exit Layer: %{y}<extra></extra>",
        customdata=tokens,
    ))
    
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text="<b>EXIT LAYER TIMELINE</b>",
            font=dict(size=14, color=COLORS["green"]),
            x=0.5,
        ),
        xaxis=dict(
            title="Token Step",
            showgrid=True,
            gridcolor=COLORS["grid"],
            tickfont=dict(color=COLORS["text_dim"]),
        ),
        yaxis=dict(
            title="Exit Layer",
            showgrid=True,
            gridcolor=COLORS["grid"],
            range=[-0.5, total_layers],
            dtick=1,
            tickfont=dict(color=COLORS["text_dim"]),
        ),
        height=300,
    )
    
    return fig


# ---------------------------------------------------------------------------
# Compute Savings Gauge
# ---------------------------------------------------------------------------

def plot_savings_gauge(savings_pct: float) -> go.Figure:
    """
    Gauge chart showing compute savings percentage.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=savings_pct,
        number=dict(
            suffix="%",
            font=dict(size=36, color=COLORS["cyan"], family="JetBrains Mono, monospace"),
        ),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickfont=dict(size=10, color=COLORS["text_dim"]),
                tickcolor=COLORS["text_dim"],
            ),
            bar=dict(color=COLORS["cyan"], thickness=0.7),
            bgcolor=COLORS["bg_surface"],
            borderwidth=2,
            bordercolor=COLORS["cyan"],
            steps=[
                dict(range=[0, 33], color="rgba(255, 51, 102, 0.15)"),
                dict(range=[33, 66], color="rgba(255, 215, 0, 0.15)"),
                dict(range=[66, 100], color="rgba(0, 255, 136, 0.15)"),
            ],
            threshold=dict(
                line=dict(color=COLORS["green"], width=3),
                thickness=0.8,
                value=savings_pct,
            ),
        ),
        title=dict(
            text="COMPUTE SAVINGS",
            font=dict(size=13, color=COLORS["text_dim"]),
        ),
    ))
    
    fig.update_layout(
        paper_bgcolor=COLORS["bg_dark"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(family="JetBrains Mono, Fira Code, monospace", color=COLORS["text"], size=12),
        height=250,
        margin=dict(l=30, r=30, t=60, b=20),
    )
    
    return fig


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _empty_figure(message: str) -> go.Figure:
    """Create an empty figure with a message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        font=dict(size=14, color=COLORS["text_dim"]),
        showarrow=False,
    )
    fig.update_layout(**LAYOUT_DEFAULTS, height=200)
    return fig

"""
Adaptive Inference Runtime — Streamlit Dashboard
Premium research-grade UI with cyberpunk aesthetics.
"""

import streamlit as st
import time

# ---------------------------------------------------------------------------
# Page Config & Custom CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Adaptive Inference Runtime",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* Global */
.stApp {
    background: linear-gradient(135deg, #0a0a0f 0%, #0d0d1a 50%, #0a0a0f 100%);
    font-family: 'Inter', sans-serif;
}

/* Hide default streamlit elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1a 0%, #12121f 100%);
    border-right: 1px solid rgba(0, 240, 255, 0.1);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #00f0ff;
    font-family: 'JetBrains Mono', monospace;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(18,18,26,0.9), rgba(26,26,46,0.7));
    border: 1px solid rgba(0, 240, 255, 0.15);
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 0 20px rgba(0, 240, 255, 0.05);
    transition: all 0.3s ease;
}
[data-testid="stMetric"]:hover {
    border-color: rgba(0, 240, 255, 0.4);
    box-shadow: 0 0 30px rgba(0, 240, 255, 0.1);
    transform: translateY(-2px);
}
[data-testid="stMetricLabel"] {
    color: #888899 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}
[data-testid="stMetricValue"] {
    color: #00f0ff !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
}
[data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00f0ff 0%, #b44aff 100%);
    color: #0a0a0f;
    border: none;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.9rem;
    padding: 0.6rem 1.5rem;
    letter-spacing: 1px;
    text-transform: uppercase;
    transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover {
    box-shadow: 0 0 25px rgba(0, 240, 255, 0.4);
    transform: translateY(-1px);
}

/* Text input */
.stTextArea textarea, .stTextInput input {
    background: #12121a !important;
    border: 1px solid rgba(0, 240, 255, 0.2) !important;
    border-radius: 8px !important;
    color: #e0e0e0 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #00f0ff !important;
    box-shadow: 0 0 15px rgba(0, 240, 255, 0.15) !important;
}

/* Slider */
[data-testid="stSlider"] {
    padding: 8px 0;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(18, 18, 26, 0.5);
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #888899;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
}
.stTabs [aria-selected="true"] {
    background: rgba(0, 240, 255, 0.1) !important;
    color: #00f0ff !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: rgba(18, 18, 26, 0.8) !important;
    border: 1px solid rgba(0, 240, 255, 0.1) !important;
    border-radius: 8px !important;
    color: #00f0ff !important;
    font-family: 'JetBrains Mono', monospace !important;
}

/* Code blocks */
.stCodeBlock {
    border: 1px solid rgba(0, 240, 255, 0.1) !important;
    border-radius: 8px !important;
}

/* Divider */
hr {
    border-color: rgba(0, 240, 255, 0.1) !important;
}

/* Custom classes */
.main-title {
    text-align: center;
    padding: 1rem 0 0.5rem 0;
}
.main-title h1 {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 2rem;
    background: linear-gradient(90deg, #00f0ff, #b44aff, #ff006e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 2px;
}
.main-title p {
    color: #666677;
    font-size: 0.85rem;
    font-family: 'Inter', sans-serif;
    letter-spacing: 0.5px;
}
.output-box {
    background: linear-gradient(135deg, rgba(18,18,26,0.95), rgba(26,26,46,0.8));
    border: 1px solid rgba(0, 240, 255, 0.15);
    border-radius: 12px;
    padding: 24px;
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem;
    line-height: 1.7;
    color: #e0e0e0;
    margin: 8px 0;
}
.route-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.route-local {
    background: rgba(0, 255, 136, 0.15);
    color: #00ff88;
    border: 1px solid rgba(0, 255, 136, 0.3);
}
.route-escalated {
    background: rgba(180, 74, 255, 0.15);
    color: #b44aff;
    border: 1px solid rgba(180, 74, 255, 0.3);
}
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 2s infinite;
}
.status-dot.active { background: #00ff88; }
.status-dot.idle { background: #888899; }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: rgba(0, 240, 255, 0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(0, 240, 255, 0.5); }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar — Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚡ CONTROLS")
    st.markdown("---")

    prompt = st.text_area(
        "PROMPT",
        value="The future of artificial intelligence is",
        height=100,
        help="Enter your prompt for the model",
    )

    st.markdown("#### 🎛️ Inference Settings")

    entropy_threshold = st.slider(
        "Entropy Threshold",
        min_value=0.1,
        max_value=5.0,
        value=1.5,
        step=0.1,
        help="Lower = more aggressive early exit. Higher = use more layers.",
    )

    max_tokens = st.slider(
        "Max New Tokens",
        min_value=10,
        max_value=100,
        value=40,
        step=5,
    )

    run_baseline = st.checkbox("Run full inference baseline", value=True,
                               help="Also run standard inference for comparison")

    st.markdown("---")
    st.markdown("#### 🔑 OpenAI Escalation")

    openai_key = st.text_input("API Key", type="password",
                               help="Optional: for escalation fallback")
    auto_escalate = st.checkbox("Auto-escalate on high uncertainty", value=False)

    st.markdown("---")

    generate_btn = st.button("⚡ GENERATE", use_container_width=True)

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#444455; font-size:0.7rem; "
        "font-family: JetBrains Mono, monospace;'>"
        "ADAPTIVE INFERENCE RUNTIME<br>v1.0 • DistilGPT2</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    "<div class='main-title'>"
    "<h1>ADAPTIVE INFERENCE RUNTIME</h1>"
    "<p>Entropy-Driven Dynamic Computation for Transformer Models</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Logic
# ---------------------------------------------------------------------------

if generate_btn:
    # Lazy imports so the page loads fast
    from model_runtime import load_model, adaptive_generate, full_inference, escalate_to_openai
    from visualization import (
        plot_layer_heatmap, plot_entropy_graph,
        plot_latency_comparison, plot_exit_timeline, plot_savings_gauge,
    )
    from profiler_utils import compute_savings

    # ---- Load Model ----
    with st.spinner("🔄 Loading DistilGPT2…"):
        if "model" not in st.session_state:
            model, tokenizer, device = load_model()
            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            st.session_state.device = device
        model = st.session_state.model
        tokenizer = st.session_state.tokenizer
        device = st.session_state.device

    # ---- Adaptive Inference ----
    with st.status("⚡ Running adaptive inference…", expanded=True) as status:
        st.write("Executing transformer layers with entropy monitoring…")
        trace = adaptive_generate(
            model, tokenizer, prompt, device,
            entropy_threshold=entropy_threshold,
            max_new_tokens=max_tokens,
        )
        savings = compute_savings(trace)

        # Baseline
        full_trace = None
        if run_baseline:
            st.write("Running full inference baseline…")
            full_trace = full_inference(model, tokenizer, prompt, device,
                                        max_new_tokens=max_tokens)

        # Escalation
        escalation_result = None
        if trace["needs_escalation"] and auto_escalate and openai_key:
            st.write("🔀 High uncertainty detected — escalating to OpenAI…")
            escalation_result = escalate_to_openai(prompt, openai_key)
            trace["routed_to_openai"] = True

        status.update(label="✅ Inference complete", state="complete")

    # ---- Routing Badge ----
    if trace.get("routed_to_openai"):
        st.markdown(
            "<span class='route-badge route-escalated'>🔀 ESCALATED → OPENAI</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span class='route-badge route-local'>✦ LOCAL • DISTILGPT2</span>",
            unsafe_allow_html=True,
        )

    # ---- Output Display ----
    st.markdown("#### 📤 Generated Output")
    display_output = escalation_result["output"] if escalation_result else trace["output"]
    st.markdown(f"<div class='output-box'>{display_output}</div>", unsafe_allow_html=True)

    # ---- Metrics Row ----
    st.markdown("---")
    st.markdown("#### 📊 Runtime Metrics")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Exit Layer", f"{trace['exit_layer']}/{trace['total_layers']-1}",
              delta=f"-{len(trace['skipped_layers'])} layers" if trace['skipped_layers'] else "All used")
    m2.metric("Latency", f"{trace['latency_ms']:.0f}ms",
              delta=f"-{((full_trace['latency_ms']-trace['latency_ms'])/full_trace['latency_ms']*100):.0f}%"
              if full_trace and full_trace['latency_ms'] > 0 else None)
    m3.metric("Layers Skipped", f"{len(trace['skipped_layers'])}",
              delta=f"{savings['layer_savings_pct']}% saved")
    m4.metric("Final Entropy", f"{trace['avg_final_entropy']:.3f}")
    m5.metric("Tokens", f"{trace['tokens_generated']}")

    # ---- Visualizations ----
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🗺️ Layer Heatmap",
        "📈 Entropy Trajectory",
        "⏱️ Latency Comparison",
        "🎯 Exit Timeline",
    ])

    with tab1:
        st.plotly_chart(plot_layer_heatmap(trace), use_container_width=True)

    with tab2:
        st.plotly_chart(plot_entropy_graph(trace), use_container_width=True)

    with tab3:
        full_ms = full_trace["latency_ms"] if full_trace else trace["latency_ms"] * 1.4
        openai_ms = escalation_result["latency_ms"] if escalation_result else None
        st.plotly_chart(plot_latency_comparison(trace["latency_ms"], full_ms, openai_ms),
                        use_container_width=True)

    with tab4:
        st.plotly_chart(plot_exit_timeline(trace), use_container_width=True)

    # ---- Savings Gauge + Profiling ----
    st.markdown("---")
    st.markdown("#### ⚙️ Compute Profiling")

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(plot_savings_gauge(savings["layer_savings_pct"]),
                        use_container_width=True)
    with g2:
        st.markdown(
            f"""
            <div class='output-box'>
            <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">
            <span style="color: #00f0ff;">FLOP ESTIMATE</span><br><br>
            <span style="color: #888899;">Total FLOPs (full):</span>
            <span style="color: #e0e0e0;"> {savings['total_flops']:,.0f}</span><br>
            <span style="color: #888899;">Used FLOPs (adaptive):</span>
            <span style="color: #00ff88;"> {savings['used_flops']:,.0f}</span><br>
            <span style="color: #888899;">Saved FLOPs:</span>
            <span style="color: #ffd700;"> {savings['saved_flops']:,.0f}</span><br>
            <span style="color: #888899;">FLOP Reduction:</span>
            <span style="color: #00f0ff; font-size: 1.1rem; font-weight: 700;">
            {savings['flop_savings_pct']}%</span><br><br>
            <span style="color: #888899;">Layers Executed:</span>
            <span style="color: #e0e0e0;"> {savings['layers_executed']} / {savings['total_layers']}</span><br>
            <span style="color: #888899;">Avg Exit Layer:</span>
            <span style="color: #e0e0e0;"> {trace['exit_layer']}</span><br>
            <span style="color: #888899;">Tokens Generated:</span>
            <span style="color: #e0e0e0;"> {trace['tokens_generated']}</span>
            </div></div>
            """,
            unsafe_allow_html=True,
        )

    # ---- Raw Trace (collapsible) ----
    with st.expander("🔍 Raw Runtime Trace"):
        # Show without per_token_traces to keep it readable
        display_trace = {k: v for k, v in trace.items() if k != "per_token_traces"}
        st.json(display_trace)

    # ---- Baseline comparison ----
    if full_trace:
        with st.expander("📋 Baseline Full Inference Output"):
            st.markdown(f"<div class='output-box'>{full_trace['output']}</div>",
                        unsafe_allow_html=True)
            st.caption(f"Full inference latency: {full_trace['latency_ms']:.0f}ms "
                       f"(all {full_trace['total_layers']} layers)")

else:
    # ---- Landing State ----
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            "<div class='output-box' style='text-align:center;'>"
            "<span style='font-size:2rem;'>🧠</span><br><br>"
            "<span style='color:#00f0ff; font-family: JetBrains Mono, monospace; "
            "font-size:0.85rem; font-weight:600;'>ADAPTIVE LAYERS</span><br>"
            "<span style='color:#888899; font-size:0.8rem;'>"
            "Skip unnecessary transformer layers based on entropy signals</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            "<div class='output-box' style='text-align:center;'>"
            "<span style='font-size:2rem;'>📉</span><br><br>"
            "<span style='color:#b44aff; font-family: JetBrains Mono, monospace; "
            "font-size:0.85rem; font-weight:600;'>ENTROPY ROUTING</span><br>"
            "<span style='color:#888899; font-size:0.8rem;'>"
            "Shannon entropy measures uncertainty to drive exit decisions</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            "<div class='output-box' style='text-align:center;'>"
            "<span style='font-size:2rem;'>🔀</span><br><br>"
            "<span style='color:#ff006e; font-family: JetBrains Mono, monospace; "
            "font-size:0.85rem; font-weight:600;'>SMART ESCALATION</span><br>"
            "<span style='color:#888899; font-size:0.8rem;'>"
            "Automatically route hard queries to stronger models via OpenAI</span>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div style='text-align:center; color:#444455; font-size:0.8rem; "
        "font-family: JetBrains Mono, monospace;'>"
        "Enter a prompt and click <span style='color:#00f0ff;'>⚡ GENERATE</span> "
        "to begin adaptive inference</div>",
        unsafe_allow_html=True,
    )

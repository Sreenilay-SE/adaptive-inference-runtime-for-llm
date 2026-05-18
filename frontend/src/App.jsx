import { useState, useEffect, useRef } from 'react';
import { Activity, Play, Settings, Database, BrainCircuit, ActivitySquare, GitBranch, XCircle, X } from 'lucide-react';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';
import { motion, AnimatePresence } from 'framer-motion';
import ForceGraph2D from 'react-force-graph-2d';
import './index.css';
import './modal.css';

function App() {
  const [prompt, setPrompt] = useState('Explain quantum entanglement mathematically');
  const [entropyThreshold, setEntropyThreshold] = useState(0.5);
  const [isConnected, setIsConnected] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [layers, setLayers] = useState(Array.from({ length: 6 }, (_, i) => ({
    id: i, status: 'idle', entropy: null, time: null
  })));
  const [finalOutput, setFinalOutput] = useState('');
  const [metrics, setMetrics] = useState({ latency: 0, tokens: 0, exitLayer: null, escalated: false });
  const [activeTokens, setActiveTokens] = useState([]);

  const [showStateGraph, setShowStateGraph] = useState(false);
  const [graphData, setGraphData] = useState({ nodes: [], links: [] });

  // Track average exit layer across all generated tokens to build a stable graph
  const [exitLayerHistory, setExitLayerHistory] = useState([]);

  const wsRef = useRef(null);

  useEffect(() => {
    let ws;
    let reconnectTimer;

    const connect = () => {
      ws = new WebSocket('ws://localhost:8000/api/stream');

      ws.onopen = () => setIsConnected(true);

      ws.onclose = () => {
        setIsConnected(false);
        reconnectTimer = setTimeout(connect, 3000);
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.event === 'tokenization_completed') {
          setActiveTokens(data.input_tokens.slice(0, 10).map((t, i) => ({ id: i, text: `T${t}` })));
        }
        else if (data.event === 'layer_execution_started') {
          setLayers(prev => prev.map(l => l.id === data.layer_id ? { ...l, status: 'executing' } : l));
        }
        else if (data.event === 'layer_execution_completed') {
          setLayers(prev => prev.map(l => l.id === data.layer_id ? {
            ...l,
            status: 'completed',
            entropy: data.entropy,
            time: data.execution_time
          } : l));
        }
        else if (data.event === 'layer_skipped') {
          setLayers(prev => prev.map(l => l.id === data.layer_id ? { ...l, status: 'skipped' } : l));
        }
        else if (data.event === 'early_exit_triggered') {
          setMetrics(prev => ({ ...prev, exitLayer: data.exit_layer }));
          setExitLayerHistory(prev => [...prev, data.exit_layer]);
        }
        else if (data.event === 'token_created') {
          setFinalOutput(prev => prev + data.token_str);
          setMetrics(prev => ({ ...prev, tokens: prev.tokens + 1 }));
          // Build Graph Data
          updateGraphData();
          // Reset layers for next token
          setLayers(prev => prev.map(l => ({ ...l, status: 'idle', entropy: null, time: null })));
        }
        else if (data.event === 'escalation_triggered') {
          setMetrics(prev => ({ ...prev, escalated: true }));
        }
        else if (data.event === 'error') {
          setIsRunning(false);
          setFinalOutput("Error: " + data.message);
          updateGraphData(true);
        }
        else if (data.event === 'inference_completed') {
          setIsRunning(false);
          if (data.escalated) {
            setFinalOutput(data.final_output);
          }
          setMetrics(prev => ({ ...prev, latency: data.latency_ms }));
          setActiveTokens([]);
          updateGraphData(true);
        }
      };
      wsRef.current = ws;
    };

    connect();

    return () => {
      clearTimeout(reconnectTimer);
      if (ws) ws.close();
    };
  }, []);

  const updateGraphData = (completed = false) => {
    setLayers(currentLayers => {
      setExitLayerHistory(history => {
        const nodes = [{ id: 'Input', group: 0, val: 5 }];
        const links = [];

        // Use average exit layer for stable graph
        let avgExit = 5; // Default full traversal
        if (history.length > 0) {
          avgExit = Math.round(history.reduce((a, b) => a + b, 0) / history.length);
        }

        let prevId = 'Input';
        for (let i = 0; i < 6; i++) {
          const isExecuted = i <= avgExit;
          let color = isExecuted ? '#3b82f6' : '#ef4444'; // blue executed, red skipped

          if (i === avgExit && completed) color = '#10b981'; // Green for actual exit point

          nodes.push({ id: `Layer ${i}`, group: isExecuted ? 1 : 2, val: isExecuted ? 6 : 3, color });
          links.push({ source: prevId, target: `Layer ${i}` });
          prevId = `Layer ${i}`;
        }

        nodes.push({ id: 'Output', group: 3, val: 5, color: completed ? '#8b5cf6' : '#9ca3af' });
        // The path branches from the exit layer directly to output
        links.push({ source: `Layer ${avgExit}`, target: 'Output' });

        setGraphData({ nodes, links });
        return history;
      });
      return currentLayers;
    });
  };

  const handleGenerate = () => {
    if (!wsRef.current || !isConnected) return;

    setFinalOutput('');
    setLayers(Array.from({ length: 6 }, (_, i) => ({
      id: i, status: 'idle', entropy: null, time: null
    })));
    setMetrics({ latency: 0, tokens: 0, exitLayer: null, escalated: false });
    setExitLayerHistory([]);
    setIsRunning(true);
    setGraphData({ nodes: [], links: [] });

    wsRef.current.send(JSON.stringify({
      prompt,
      entropy_threshold: entropyThreshold,
      max_new_tokens: 15,
      auto_escalate: true,
      openai_key: "YOUR_KEY_HERE"
    }));
  };

  const getEntropyData = () => {
    return layers.filter(l => l.entropy !== null).map(l => ({
      name: `L${l.id}`,
      entropy: parseFloat(l.entropy.toFixed(2))
    }));
  };

  return (
    <div className="app-wrapper">
      <div className="animated-bg" />

      <header className="app-header">
        <div className="header-content">
          <h1 className="hero-title">Adaptive Inference Runtime for LLM's</h1>
          <p className="subtitle">Dynamic Reasoning • Adaptive Compute • Real-Time Inference Observability</p>
        </div>
        <div className="status-indicator">
          <div className={`status-dot ${isConnected ? 'active' : 'idle'}`} />
          <span className="mono status-text">{isConnected ? 'SYSTEM ONLINE' : 'OFFLINE'}</span>
        </div>
      </header>

      <main className="dashboard-grid">
        {/* LEFT COLUMN: Input & Controls */}
        <div className="grid-col left-col">
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="glass-card input-card">
            <div className="card-header">
              <Settings size={18} className="icon-primary" />
              <h3>INFERENCE CONTROLS</h3>
            </div>

            <div className="input-group">
              <label className="mono label">PROMPT INPUT</label>
              <textarea
                className="premium-textarea"
                value={prompt}
                onChange={e => setPrompt(e.target.value)}
                placeholder="Enter your prompt here..."
              />
              <div className="suggestion-chips">
                <span className="chip" onClick={() => setPrompt("What is the capital of France?")}>Simple</span>
                <span className="chip" onClick={() => setPrompt("Write a Python binary search")}>Moderate</span>
                <span className="chip" onClick={() => setPrompt("Explain quantum entanglement mathematically")}>Deep Reasoning</span>
              </div>
            </div>

            <div className="input-group" style={{ marginTop: 24 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <label className="mono label">ENTROPY THRESHOLD</label>
                <span className="mono value">{entropyThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.05" max="2.0" step="0.05"
                value={entropyThreshold}
                onChange={e => setEntropyThreshold(parseFloat(e.target.value))}
                className="premium-slider"
              />
            </div>

            <button
              className="btn-premium"
              onClick={handleGenerate}
              disabled={!isConnected || isRunning}
            >
              {isRunning ? <Activity className="animate-spin" size={18} /> : <Play size={18} />}
              {isRunning ? 'GENERATING...' : 'GENERATE'}
            </button>
          </motion.div>
        </div>

        {/* CENTER COLUMN: Visualization */}
        <div className="grid-col center-col">
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="glass-card viz-card">
            <div className="card-header">
              <BrainCircuit size={18} className="icon-primary" />
              <h3>LIVE TRANSFORMER PIPELINE</h3>
            </div>

            <AnimatePresence>
              {activeTokens.length > 0 && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="token-flow-container"
                >
                  <p className="mono label" style={{ marginBottom: 8 }}>TOKENIZATION PIPELINE</p>
                  <div className="token-stream">
                    {activeTokens.map((t, i) => (
                      <motion.div
                        key={i}
                        initial={{ x: -20, opacity: 0 }}
                        animate={{ x: 0, opacity: 1 }}
                        transition={{ delay: i * 0.05 }}
                        className="token-chip mono"
                      >
                        {t.text}
                      </motion.div>
                    ))}
                    <div className="token-stream-pulse" />
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            <div className="layers-container">
              {layers.map((layer) => (
                <div key={layer.id} className={`transformer-layer ${layer.status}`}>
                  <div className="layer-content">
                    <div className="layer-ident">
                      <div className="layer-id mono">L{layer.id}</div>
                      <div>
                        <div className="layer-name">DistilGPT2 Block</div>
                        <div className="layer-status mono">{layer.status.toUpperCase()}</div>
                      </div>
                    </div>

                    <div className="layer-metrics">
                      {layer.entropy !== null && (
                        <div className={`metric-badge ${layer.entropy > entropyThreshold ? 'danger' : 'success'}`}>
                          ENTROPY: {layer.entropy.toFixed(3)}
                        </div>
                      )}
                      {layer.time !== null && (
                        <div className="metric-badge neutral">
                          {layer.time.toFixed(1)}ms
                        </div>
                      )}
                    </div>
                  </div>

                  {layer.status === 'executing' && (
                    <div className="layer-active-scan">
                      <div className="scan-line" />
                    </div>
                  )}

                  {layer.status === 'skipped' && (
                    <div className="layer-skipped-overlay">
                      <XCircle size={24} className="icon-skipped" />
                      <div style={{ display: 'flex', flexDirection: 'column' }}>
                        <span style={{ marginLeft: 8, color: '#dc2626', fontSize: '0.9rem', fontWeight: 700 }}>COMPUTE SKIPPED</span>
                        <span style={{ marginLeft: 8, color: 'var(--text-muted)', fontSize: '0.7rem' }}>Energy & Time Saved</span>
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>

            {metrics.exitLayer !== null && (
              <motion.div
                initial={{ scale: 0.9, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                className="exit-banner"
              >
                <ActivitySquare size={18} /> EARLY EXIT TRIGGERED @ LAYER {metrics.exitLayer} — CONFIDENCE ACHIEVED
              </motion.div>
            )}

            {metrics.escalated && (
              <motion.div
                initial={{ scale: 0.9, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                className="escalation-banner"
              >
                <GitBranch size={18} /> HIGH UNCERTAINTY DETECTED — ESCALATING TO OPENAI API
              </motion.div>
            )}
          </motion.div>
        </div>

        {/* RIGHT COLUMN: Metrics & Output */}
        <div className="grid-col right-col">
          <motion.div initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} className="glass-card metrics-card" style={{ marginBottom: 24 }}>
            <div className="card-header">
              <Database size={18} className="icon-primary" />
              <h3>OBSERVABILITY METRICS</h3>
            </div>

            <div className="metrics-grid">
              <div className="metric-item">
                <span className="mono label">LATENCY</span>
                <span className="mono value">{metrics.latency.toFixed(0)} ms</span>
              </div>
              <div className="metric-item">
                <span className="mono label">TOKENS</span>
                <span className="mono value">{metrics.tokens}</span>
              </div>
              <div className="metric-item">
                <span className="mono label">EXIT LAYER</span>
                <span className="mono value">{metrics.exitLayer !== null ? `L${metrics.exitLayer}` : '-'}</span>
              </div>
              <div className="metric-item highlight" style={{ background: 'linear-gradient(135deg, #dbeafe, #eff6ff)' }}>
                <span className="mono label">COMPUTE SAVED</span>
                <span className="mono value" style={{ fontSize: '1.5rem', color: '#2563eb' }}>
                  {metrics.exitLayer !== null ? `${Math.round(((5 - metrics.exitLayer) / 6) * 100)}%` : '0%'}
                </span>
              </div>
            </div>

            <div className="chart-container" style={{ height: 180, minHeight: 180, marginTop: 24, position: 'relative' }}>
              <span className="mono label" style={{ display: 'block', marginBottom: 12 }}>ENTROPY TRAJECTORY</span>
              <div style={{ width: '100%', height: '140px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={getEntropyData()}>
                    <XAxis dataKey="name" tick={{ fontSize: 10, fontFamily: 'monospace' }} stroke="#8892b0" />
                    <YAxis domain={[0, 4]} tick={{ fontSize: 10, fontFamily: 'monospace' }} stroke="#8892b0" width={30} />
                    <Tooltip contentStyle={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, fontFamily: 'monospace' }} />
                    <Line type="monotone" dataKey="entropy" stroke="#3525cd" strokeWidth={3} dot={{ r: 4 }} activeDot={{ r: 6 }} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <button className="btn-secondary" style={{ marginTop: 24, width: '100%' }} onClick={() => setShowStateGraph(true)}>
              <GitBranch size={16} /> View State Graph
            </button>
          </motion.div>

          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="glass-card output-card">
            <div className="card-header">
              <h3>FINAL GENERATION</h3>
            </div>
            <div className="output-content">
              {finalOutput ? (
                <div className="typing-text">{finalOutput}</div>
              ) : (
                <div className="placeholder-text">Awaiting inference...</div>
              )}
            </div>
          </motion.div>
        </div>
      </main>

      {/* STATE GRAPH MODAL */}
      <AnimatePresence>
        {showStateGraph && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="modal-overlay"
          >
            <motion.div
              initial={{ scale: 0.9, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.9, opacity: 0 }}
              className="modal-content"
            >
              <div className="modal-header">
                <h2>Live Inference State Graph</h2>
                <div style={{ display: 'flex', gap: '16px', alignItems: 'center' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><div style={{ width: 12, height: 12, borderRadius: 6, background: '#3b82f6' }}></div><span className="mono" style={{ fontSize: '0.8rem' }}>Executed</span></div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><div style={{ width: 12, height: 12, borderRadius: 6, background: '#10b981' }}></div><span className="mono" style={{ fontSize: '0.8rem' }}>Early Exit</span></div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><div style={{ width: 12, height: 12, borderRadius: 6, background: '#ef4444' }}></div><span className="mono" style={{ fontSize: '0.8rem' }}>Skipped / Saved Compute</span></div>
                </div>
                <button className="close-btn" onClick={() => setShowStateGraph(false)}><X size={24} /></button>
              </div>
              <div className="modal-body" style={{ height: '600px', background: '#0f172a' }}>
                <ForceGraph2D
                  graphData={graphData}
                  nodeAutoColorBy="group"
                  nodeCanvasObject={(node, ctx, globalScale) => {
                    const label = node.id;
                    const fontSize = 12 / globalScale;
                    ctx.font = `${fontSize}px Sans-Serif`;
                    const textWidth = ctx.measureText(label).width;

                    ctx.fillStyle = node.color || '#3b82f6';
                    ctx.beginPath();
                    ctx.arc(node.x, node.y, node.val, 0, 2 * Math.PI, false);
                    ctx.fill();

                    ctx.textAlign = 'center';
                    ctx.textBaseline = 'middle';
                    ctx.fillStyle = '#ffffff';
                    ctx.fillText(label, node.x, node.y + 12);
                  }}
                  linkColor={() => 'rgba(255,255,255,0.2)'}
                  linkDirectionalParticles={d => (d.target.group === 2 ? 0 : 2)}
                  linkDirectionalParticleSpeed={0.005}
                />
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default App;

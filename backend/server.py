import json
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os

from .model_runtime import load_model, adaptive_generate_stream, escalate_to_openai_stream
from .websocket_manager import manager
from .routing_engine import RoutingEngine

app = FastAPI(title="Adaptive Inference Runtime API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model globally on startup
model = None
tokenizer = None
device = None

@app.on_event("startup")
async def startup_event():
    global model, tokenizer, device
    print("Loading model...")
    model, tokenizer, device = load_model()
    print("Model loaded.")

class ConfigRequest(BaseModel):
    prompt: str
    entropy_threshold: float = 1.5
    max_new_tokens: int = 50
    auto_escalate: bool = False
    openai_key: str = ""

@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Wait for client to send configuration to start inference
            data = await websocket.receive_text()
            config_data = json.loads(data)
            
            prompt = config_data.get("prompt", "Hello")
            entropy_threshold = float(config_data.get("entropy_threshold", 1.5))
            max_new_tokens = int(config_data.get("max_new_tokens", 50))
            auto_escalate = bool(config_data.get("auto_escalate", False))
            openai_key = config_data.get("openai_key", "")
            
            routing_engine = RoutingEngine(entropy_threshold, max_layers=6)
            
            try:
                # Run adaptive generation stream
                result = await adaptive_generate_stream(
                    model, 
                    tokenizer, 
                    prompt, 
                    device, 
                    routing_engine, 
                    max_new_tokens, 
                    manager, 
                    websocket
                )
                
                # Handle Escalation if needed
                escalated = False
                escalation_result = None
                if result.get("needs_escalation") and auto_escalate and openai_key:
                    escalation_result = await escalate_to_openai_stream(prompt, openai_key, manager, websocket)
                    escalated = True
                
                # Send final inference completed event
                await manager.send_message({
                    "event": "inference_completed",
                    "final_output": escalation_result["output"] if escalated else result["generated_text"],
                    "latency_ms": result["latency_ms"],
                    "escalated": escalated
                }, websocket)
                
            except Exception as e:
                await manager.send_message({"event": "error", "message": str(e)}, websocket)
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)

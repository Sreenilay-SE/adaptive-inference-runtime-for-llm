import json
import asyncio
from typing import List
from fastapi import WebSocket

class WebSocketManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def send_message(self, message: dict, websocket: WebSocket = None):
        """Send message to a specific connection or all if not specified"""
        if websocket:
            try:
                await websocket.send_json(message)
            except:
                self.disconnect(websocket)
        else:
            for connection in self.active_connections:
                try:
                    await connection.send_json(message)
                except:
                    self.disconnect(connection)

manager = WebSocketManager()

"""HTTP/WebSocket transport for miner-validator protocol messages."""
from __future__ import annotations

import asyncio
import json
import secrets
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional

import websockets


@dataclass
class TransportMessage:
    request_id: str
    protocol_type: str
    hotkey: str
    payload: Dict[str, Any]
    remote_ip: str = ""
    remote_port: int = 0

    def encode(self) -> str:
        return json.dumps({
            "request_id": self.request_id,
            "protocol_type": self.protocol_type,
            "hotkey": self.hotkey,
            "payload": self.payload,
        }, separators=(",", ":"))

    @classmethod
    def decode(cls, raw: str) -> "TransportMessage":
        data = json.loads(raw)
        return cls(
            request_id=str(data["request_id"]),
            protocol_type=str(data["protocol_type"]),
            hotkey=str(data.get("hotkey", "")),
            payload=dict(data.get("payload") or {}),
        )


def _signed_bytes(kind: str, challenge: str, recipient: str, body: dict) -> bytes:
    # Include direction, recipient and a single-use server nonce in every signature.
    return json.dumps(
        ["byteleap/ws/1", kind, challenge, recipient, body],
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()


def _verify(sender: str, signature: str, data: bytes) -> None:
    from bittensor.sp_core import Keypair

    key = Keypair(ss58_address=sender)
    if not key.verify(data, bytes.fromhex(signature)):
        raise PermissionError("invalid transport signature")


Handler = Callable[[TransportMessage], Awaitable[Dict[str, Any]]]


class WebSocketServer:
    def __init__(self, host: str, port: int, handler: Handler, signer: Any) -> None:
        self.host = host
        self.port = port
        self.handler = handler
        self.signer = signer
        self._server: Optional[Any] = None

    async def _client(self, websocket: Any) -> None:
        while True:
            challenge = secrets.token_hex(32)
            try:
                await websocket.send(challenge)
                raw = await asyncio.wait_for(websocket.recv(), timeout=30)
            except (websockets.ConnectionClosed, asyncio.TimeoutError):
                return
            try:
                body = json.loads(raw)
                signature = body.pop("signature")
                message = TransportMessage.decode(raw)
                _verify(message.hotkey, signature, _signed_bytes(
                    "request", challenge, self.signer.ss58_address, body
                ))
            except Exception:
                await websocket.close(code=1008, reason="invalid signed request")
                return
            try:
                peer = websocket.remote_address
                if isinstance(peer, tuple):
                    message.remote_ip, message.remote_port = peer[:2]
                payload = await self.handler(message)
                response = {"request_id": message.request_id, "ok": True, "payload": payload}
            except Exception as error:
                reason = "permission denied" if isinstance(error, PermissionError) else "request failed"
                response = {"request_id": message.request_id, "ok": False, "error": reason}
            response["signature"] = self.signer.sign(
                _signed_bytes("response", challenge, message.hotkey, response)
            ).hex()
            await websocket.send(json.dumps(response, separators=(",", ":")))

    async def start(self) -> None:
        self._server = await websockets.serve(self._client, self.host, self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None


class WebSocketClient:
    def __init__(self, uri: str, signer: Any, peer: str, connect_timeout: float = 15.0) -> None:
        self.uri = uri
        self.signer = signer
        self.hotkey = signer.ss58_address
        self.peer = peer
        self.connect_timeout = connect_timeout
        self._socket: Any = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._socket is None:
            self._socket = await websockets.connect(self.uri, open_timeout=self.connect_timeout)

    async def close(self) -> None:
        if self._socket is not None:
            await self._socket.close()
            self._socket = None

    async def request(self, protocol_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        async with self._lock:
            await self.connect()
            request_id = str(uuid.uuid4())
            message = TransportMessage(request_id, protocol_type, self.hotkey, payload)
            try:
                challenge = await asyncio.wait_for(self._socket.recv(), self.connect_timeout)
                if not isinstance(challenge, str) or len(challenge) != 64:
                    raise ValueError("invalid transport challenge")
                body = json.loads(message.encode())
                body["signature"] = self.signer.sign(
                    _signed_bytes("request", challenge, self.peer, body)
                ).hex()
                await self._socket.send(json.dumps(body, separators=(",", ":")))
                raw = await asyncio.wait_for(self._socket.recv(), self.connect_timeout)
                response = json.loads(raw)
                signature = response.pop("signature")
                _verify(self.peer, signature, _signed_bytes(
                    "response", challenge, self.hotkey, response
                ))
            except Exception:
                await self.close()
                raise
            if response.get("request_id") != request_id:
                raise RuntimeError("transport response request_id mismatch")
            if not response.get("ok"):
                raise RuntimeError(response.get("error", "transport request failed"))
            return dict(response.get("payload") or {})

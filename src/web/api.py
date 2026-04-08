"""FastAPI backend for the Hybrid Intelligence Council GUI.

Provides REST endpoints for:
- Submitting prompts and receiving results
- Viewing/updating configuration
- Browsing documentation
- Session history and monitoring
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DOCS_DIR = BASE_DIR / "docs"
CONFIG_PATH = BASE_DIR / "config" / "settings.yaml"

app = FastAPI(title="Hybrid Intelligence Council", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

sessions_store: dict[str, dict[str, Any]] = {}
active_ws: list[WebSocket] = []


class AskRequest(BaseModel):
    prompt: str
    timeout: float = 120.0
    session_id: str | None = None


class ConfigUpdate(BaseModel):
    content: str


class EnvUpdate(BaseModel):
    keys: dict[str, str]


async def _broadcast(msg: dict) -> None:
    dead = []
    for ws in active_ws:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        active_ws.remove(ws)


@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
async def system_status():
    env_keys = {
        "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
        "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "GOOGLE_API_KEY": bool(os.environ.get("GOOGLE_API_KEY")),
        "GROQ_API_KEY": bool(os.environ.get("GROQ_API_KEY")),
        "GROK_API_KEY": bool(os.environ.get("GROK_API_KEY")),
    }
    config_exists = CONFIG_PATH.exists()
    return {
        "status": "ready" if config_exists and any(env_keys.values()) else "needs_setup",
        "config_exists": config_exists,
        "api_keys": env_keys,
        "total_sessions": len(sessions_store),
        "python_version": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
    }


@app.post("/api/ask")
async def ask(req: AskRequest):
    session_id = req.session_id or str(uuid.uuid4())
    await _broadcast({"type": "progress", "session_id": session_id, "phase": "starting", "message": "Starting processing..."})

    try:
        from src.utils.config import get_config
        from src.utils.orchestrator import CouncilOrchestrator

        config = get_config()
        orchestrator = CouncilOrchestrator(config)

        await _broadcast({"type": "progress", "session_id": session_id, "phase": "meta_router", "message": "Analyzing prompt..."})

        result = await orchestrator.run(
            prompt=req.prompt,
            session_id=session_id,
            timeout=req.timeout,
        )

        session_data = {
            "session_id": session_id,
            "prompt": req.prompt,
            "final_output": result.final_output,
            "is_success": result.is_success,
            "elapsed_seconds": result.elapsed_seconds,
            "total_tokens": result.total_tokens,
            "phases_completed": result.phases_completed,
            "quality_scores": result.quality_scores,
            "errors": result.errors,
            "timestamp": time.time(),
        }
        sessions_store[session_id] = session_data

        await _broadcast({"type": "complete", "session_id": session_id, "message": "Processing completed!"})
        return session_data

    except Exception as e:
        error_data = {
            "session_id": session_id,
            "prompt": req.prompt,
            "final_output": "",
            "is_success": False,
            "elapsed_seconds": 0,
            "total_tokens": 0,
            "phases_completed": [],
            "quality_scores": {},
            "errors": [str(e)],
            "timestamp": time.time(),
        }
        sessions_store[session_id] = error_data
        await _broadcast({"type": "error", "session_id": session_id, "message": str(e)})
        return error_data


@app.get("/api/sessions")
async def list_sessions():
    items = sorted(sessions_store.values(), key=lambda x: x.get("timestamp", 0), reverse=True)
    return {"sessions": items}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    if session_id in sessions_store:
        return sessions_store[session_id]
    return {"error": "Session not found"}


@app.get("/api/config")
async def get_config_content():
    if CONFIG_PATH.exists():
        return {"content": CONFIG_PATH.read_text(encoding="utf-8")}
    return {"content": "", "error": "Config file not found"}


@app.post("/api/config")
async def save_config(update: ConfigUpdate):
    try:
        CONFIG_PATH.write_text(update.content, encoding="utf-8")
        return {"success": True, "message": "Configuration saved successfully."}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/env")
async def get_env():
    env_file = BASE_DIR / ".env"
    keys_status = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key = line.split("=", 1)[0].strip()
                val = line.split("=", 1)[1].strip()
                keys_status[key] = "***" + val[-4:] if len(val) > 4 else "****"
    return {"keys": keys_status}


@app.post("/api/env")
async def save_env(update: EnvUpdate):
    try:
        env_file = BASE_DIR / ".env"
        existing = {}
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k = line.split("=", 1)[0].strip()
                    v = line.split("=", 1)[1].strip()
                    existing[k] = v

        for k, v in update.keys.items():
            if v and not v.startswith("***"):
                existing[k] = v

        content = "\n".join(f"{k}={v}" for k, v in existing.items()) + "\n"
        env_file.write_text(content, encoding="utf-8")

        from dotenv import load_dotenv
        load_dotenv(str(env_file), override=True)

        return {"success": True, "message": "Environment keys saved successfully."}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/docs")
async def list_docs():
    docs = []
    guide_dir = DOCS_DIR / "guides"
    if guide_dir.exists():
        for f in sorted(guide_dir.glob("*.md")):
            docs.append({"name": f.stem, "path": f"guides/{f.name}", "category": ""})

    arch_dir = DOCS_DIR / "architecture"
    if arch_dir.exists():
        for f in sorted(arch_dir.glob("*.md")):
            docs.append({"name": f.stem, "path": f"architecture/{f.name}", "category": ""})

    for subdir in ["phase_1", "phase_2", "phase_3", "phase_4", "phase_5", "phase_6", "phase_7"]:
        phase_dir = DOCS_DIR / subdir
        if phase_dir.exists():
            for f in sorted(phase_dir.glob("*.md")):
                docs.append({"name": f.stem, "path": f"{subdir}/{f.name}", "category": f"{subdir.split('_')[1]}"})

    appendix_dir = DOCS_DIR / "appendix"
    if appendix_dir.exists():
        for f in sorted(appendix_dir.glob("*.md")):
            docs.append({"name": f.stem, "path": f"appendix/{f.name}", "category": ""})

    overview = DOCS_DIR / "00_OVERVIEW.md"
    if overview.exists():
        docs.insert(0, {"name": "00_OVERVIEW", "path": "00_OVERVIEW.md", "category": ""})

    return {"docs": docs}


@app.get("/api/docs/{path:path}")
async def get_doc(path: str):
    file_path = DOCS_DIR / path
    if file_path.exists() and file_path.suffix == ".md":
        return {"content": file_path.read_text(encoding="utf-8"), "name": file_path.stem}
    return {"error": "Document not found", "content": ""}


@app.get("/api/source-tree")
async def source_tree():
    src_dir = BASE_DIR / "src"
    tree = []
    for f in sorted(src_dir.rglob("*.py")):
        rel = f.relative_to(BASE_DIR)
        tree.append({"path": str(rel).replace("\\", "/"), "size": f.stat().st_size})
    return {"files": tree}


@app.get("/api/source/{path:path}")
async def get_source(path: str):
    file_path = BASE_DIR / path
    if file_path.exists() and file_path.suffix == ".py":
        return {"content": file_path.read_text(encoding="utf-8"), "name": file_path.name}
    return {"error": "File not found", "content": ""}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    active_ws.append(ws)
    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)
            if msg.get("type") == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        if ws in active_ws:
            active_ws.remove(ws)

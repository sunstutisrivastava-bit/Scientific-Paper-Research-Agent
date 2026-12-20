import hmac
import json
import os
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import agent
import docs

app = FastAPI(title="Scientific Paper Agent")
ACCESS_CODE = os.getenv("ACCESS_CODE", "")  # optional password for public deployment


def auth(x_access_code: str = Header(default="")):
    if ACCESS_CODE and not hmac.compare_digest(x_access_code, ACCESS_CODE):
        raise HTTPException(status_code=401, detail="Wrong access code")


def sse(gen):
    async def events():
        try:
            async for event in gen:
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'text': f'{type(e).__name__}: {e}'})}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


class Query(BaseModel):
    query: str = Field(min_length=3, max_length=2000)


class Resume(BaseModel):
    action: str = Field(pattern="^(approve|revise)$")
    text: str = Field(default="", max_length=2000)


class Enhance(BaseModel):
    text: str = Field(min_length=3, max_length=2000)


class FileRequest(BaseModel):
    mode: str = Field(pattern="^(generate|new|modify)$")
    fmt: str = Field(default="md", pattern="^(md|docx)$")
    instruction: str = Field(default="", max_length=2000)
    file_id: Optional[str] = None


@app.post("/api/session", dependencies=[Depends(auth)])
async def start(q: Query):
    return sse(agent.start_session(q.query))


@app.post("/api/session/{sid}/resume", dependencies=[Depends(auth)])
async def resume(sid: str, r: Resume):
    return sse(agent.resume_session(sid, r.action, r.text))


@app.post("/api/session/{sid}/enhance", dependencies=[Depends(auth)])
async def enhance(sid: str, e: Enhance):
    return sse(agent.enhance_session(sid, e.text))


@app.post("/api/session/{sid}/file", dependencies=[Depends(auth)])
def make_file(sid: str, f: FileRequest):
    try:
        return {"ok": True, "file": docs.create_file(sid, f.mode, f.fmt, f.instruction, f.file_id)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@app.get("/api/files/{fid}")
def download(fid: str):
    if fid not in docs.FILES:
        raise HTTPException(status_code=404, detail="File not found")
    path, name = docs.FILES[fid]
    return FileResponse(path, filename=name)


def run(fn):
    try:
        return {"ok": True, **fn()}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@app.get("/api/check/versions")
def check_versions():
    return run(agent.check_versions)


@app.get("/api/check/gemini", dependencies=[Depends(auth)])
def check_gemini():
    return run(agent.check_gemini)


@app.get("/api/check/core", dependencies=[Depends(auth)])
def check_core():
    return run(agent.check_core)


@app.get("/api/check/tools", dependencies=[Depends(auth)])
def check_tools():
    return run(agent.check_tool_calling)


@app.get("/api/workflow")
def workflow():
    return run(agent.workflow_info)


# Serve the website from ../frontend (must be mounted last)
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")

"""File generation: turns the agent's answer into documents, and edits earlier documents as new versions."""
import re
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

import agent

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
FILES = {}  # file id -> (path, download name)

SYSTEM = ("You turn research answers into well-structured documents in Markdown. Keep every fact and citation "
          "from the source material, never invent papers, authors or numbers, and return only the document.")


def _slug(text, default):
    words = re.findall(r"[A-Za-z0-9]+", text or "")[:4]
    return "_".join(w.lower() for w in words) or default


def _write_docx(path, md):
    from docx import Document
    d = Document()
    for line in md.splitlines():
        t = re.sub(r"\*\*(.+?)\*\*", r"\1", line.rstrip()).replace("`", "")
        if not t.strip():
            continue
        h = re.match(r"^(#{1,4})\s+(.*)", t)
        if h:
            d.add_heading(h.group(2), level=len(h.group(1)))
        elif re.match(r"^\s*[-*]\s+", t):
            d.add_paragraph(re.sub(r"^\s*[-*]\s+", "", t), style="List Bullet")
        elif re.match(r"^\s*\d+[.)]\s+", t):
            d.add_paragraph(re.sub(r"^\s*\d+[.)]\s+", "", t), style="List Number")
        else:
            d.add_paragraph(t)
    d.save(path)


def create_file(session_id, mode, fmt, instruction="", file_id=None):
    s = agent.sessions.get(session_id)
    if not s or not s.get("final"):
        raise ValueError("There is no answer to turn into a file yet.")
    if fmt not in ("md", "docx"):
        raise ValueError("Format must be md or docx.")
    instruction = (instruction or "").strip()

    prev = next((f for f in s["files"] if f["id"] == file_id), None) if mode == "modify" else None
    if mode == "modify" and not prev:
        raise ValueError("The file to change was not found.")

    if prev:
        ask = (f"Current document:\n\n{prev['content']}\n\nApply this change and return the full updated document:\n"
               f"{instruction or 'Improve clarity and structure.'}")
        base, version = prev["base"], prev["version"] + 1
    else:
        ask = (f"Research answer:\n\n{s['final']}\n\nCreate this document: "
               f"{instruction or 'A clear, well-structured report with a title, summary, and a section per paper.'}")
        base = _slug(instruction, "research_report")
        version = 1
        if any(f["base"] == base for f in s["files"]):
            base = f"{base}_{len(s['files']) + 1}"

    reply = agent.base_llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=ask)])
    content = agent.content_to_text(reply.content).strip()
    content = re.sub(r"^```(?:markdown|md)?\s*|\s*```$", "", content).strip()

    fid = uuid.uuid4().hex[:10]
    name = f"{base}_v{version}.{fmt}"
    path = OUT / f"{fid}.{fmt}"
    if fmt == "md":
        path.write_text(content, encoding="utf-8")
    else:
        _write_docx(str(path), content)
    FILES[fid] = (path, name)
    rec = {"id": fid, "name": name, "fmt": fmt, "base": base, "version": version,
           "instruction": instruction, "content": content, "url": f"/api/files/{fid}"}
    s["files"].append(rec)
    return rec

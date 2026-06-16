import uuid
import os
import io
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from .models import (
    UploadResponse, SelectRequest, SelectResponse,
    LearnRequest, LearnResponse,
    TeachStartRequest, TeachStartResponse, TeachChatRequest, TeachChatResponse,
    TestStartRequest, TestStartResponse,
    TestAnswerRequest, TestAnswerResponse,
    TestPassRequest, TestNavRequest, TestNavResponse,
)
from .study_agent import (
    generate_learn_response,
    teach_start, teach_chat,
    generate_first_question, evaluate_answer, generate_next_after_pass,
)

if not os.environ.get("ANTHROPIC_API_KEY"):
    raise RuntimeError(
        "\n\n  ANTHROPIC_API_KEY is not set!\n\n"
        "  Create a .env file in the 'Aadya Study Agent' folder:\n"
        "  ANTHROPIC_API_KEY=sk-ant-your-key-here\n"
    )

app = FastAPI(title="Aadya Study Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class NgrokMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["ngrok-skip-browser-warning"] = "true"
        return response


app.add_middleware(NgrokMiddleware)

SESSIONS: dict[str, dict] = {}


def _extract_pdf(data: bytes) -> dict:
    """Returns {pages: [str, ...], headings: [str, ...]}"""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    # Detect headings: short lines (<80 chars) that look like titles
    headings = []
    for i, text in enumerate(pages):
        for line in text.splitlines():
            line = line.strip()
            if line and len(line) < 80 and line[0].isupper() and not line.endswith(('.', ',', ';')):
                if line not in headings:
                    headings.append(line)
                if len(headings) >= 40:
                    break
        if len(headings) >= 40:
            break
    return {"pages": pages, "headings": headings[:30]}


def _extract_docx(data: bytes) -> dict:
    """Returns {pages: [str], headings: [str]}"""
    import docx
    doc = docx.Document(io.BytesIO(data))
    headings, sections, current = [], [], []
    for p in doc.paragraphs:
        if p.style.name.startswith("Heading"):
            if current:
                sections.append("\n".join(current))
                current = []
            if p.text.strip():
                headings.append(p.text.strip())
        if p.text.strip():
            current.append(p.text.strip())
    if current:
        sections.append("\n".join(current))
    full = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    # pages = sections if we found headings, else treat whole doc as one page
    return {"pages": sections if sections else [full], "headings": headings[:30]}


def _active_content(sess: dict) -> str:
    return sess.get("active_content") or sess["content"]


# ── Upload ────────────────────────────────────────────────────────────────────

@app.post("/upload", response_model=UploadResponse)
async def upload_material(file: UploadFile = File(...)):
    data = await file.read()
    fname = file.filename or "upload"
    ext = Path(fname).suffix.lower()

    if ext == ".pdf":
        extracted = _extract_pdf(data)
    elif ext in (".docx", ".doc"):
        extracted = _extract_docx(data)
    elif ext == ".txt":
        raw = data.decode("utf-8", errors="replace")
        extracted = {"pages": [raw], "headings": []}
    else:
        raise HTTPException(400, "Unsupported file type. Upload PDF, DOCX, or TXT.")

    pages = extracted["pages"]
    headings = extracted["headings"]
    full_text = "\n\n".join(p for p in pages if p.strip())

    if not full_text.strip():
        raise HTTPException(400, "Could not extract any text from the file.")

    sid = str(uuid.uuid4())
    SESSIONS[sid] = {
        "filename": fname,
        "content": full_text,
        "active_content": full_text,   # currently selected slice
        "pages": pages,                # list of per-page or per-section texts
        "headings": headings,
        "test_sessions": {},
        "teach_sessions": {},
    }
    return UploadResponse(
        session_id=sid,
        filename=fname,
        preview=full_text[:300],
        total_pages=len(pages),
        headings=headings,
    )


# ── Select ────────────────────────────────────────────────────────────────────

@app.post("/select", response_model=SelectResponse)
async def select_content(req: SelectRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")

    pages = sess["pages"]

    if req.heading:
        # Find the heading in the content and extract from there to the next heading
        full = sess["content"]
        idx = full.find(req.heading)
        if idx == -1:
            raise HTTPException(400, f"Heading not found: {req.heading}")
        # Find next heading
        next_idx = len(full)
        for h in sess["headings"]:
            if h == req.heading:
                continue
            hi = full.find(h, idx + len(req.heading))
            if hi != -1 and hi < next_idx:
                next_idx = hi
        selected = full[idx:next_idx].strip()

    elif req.page_from is not None:
        pf = max(1, req.page_from) - 1        # 0-based
        pt = min(len(pages), req.page_to or len(pages))
        selected = "\n\n".join(pages[pf:pt]).strip()

    else:
        # Reset to full content
        selected = sess["content"]

    sess["active_content"] = selected
    return SelectResponse(active_preview=selected[:300], total_chars=len(selected))


# ── Learn ─────────────────────────────────────────────────────────────────────

@app.post("/learn", response_model=LearnResponse)
async def learn(req: LearnRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")
    content = generate_learn_response(_active_content(sess), req.mode, req.topic)
    return LearnResponse(content=content)


# ── Teach ─────────────────────────────────────────────────────────────────────

@app.post("/teach/start", response_model=TeachStartResponse)
async def teach_start_ep(req: TeachStartRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")
    message = teach_start(_active_content(sess), req.topic)
    tsid = str(uuid.uuid4())
    sess["teach_sessions"][tsid] = {
        "history": [{"role": "assistant", "content": message}],
    }
    return TeachStartResponse(teach_session_id=tsid, message=message)


@app.post("/teach/chat", response_model=TeachChatResponse)
async def teach_chat_ep(req: TeachChatRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")
    ts = sess["teach_sessions"].get(req.teach_session_id)
    if not ts:
        raise HTTPException(404, "Teach session not found.")
    reply = teach_chat(_active_content(sess), ts["history"], req.message)
    ts["history"].append({"role": "user", "content": req.message})
    ts["history"].append({"role": "assistant", "content": reply})
    return TeachChatResponse(reply=reply)


# ── Test ──────────────────────────────────────────────────────────────────────

def _new_test_session(test_type: str, num_questions: int, first_q: str) -> dict:
    return {
        "test_type": test_type,
        "total_questions": num_questions,
        "current_question": 1,
        "current_q_text": first_q,
        "view_index": None,          # None = live; int = reviewing past item
        "items": [],                 # completed: [{question, answer, evaluation, score}]
        "history": [first_q],        # flat Q/A alternating for LLM context
        "complete": False,
    }


@app.post("/test/start", response_model=TestStartResponse)
async def test_start(req: TestStartRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")
    first_q = generate_first_question(_active_content(sess), req.test_type, req.num_questions)
    tsid = str(uuid.uuid4())
    sess["test_sessions"][tsid] = _new_test_session(req.test_type, req.num_questions, first_q)
    return TestStartResponse(
        test_session_id=tsid,
        first_question=first_q,
        question_number=1,
        total_questions=req.num_questions,
    )


@app.post("/test/answer", response_model=TestAnswerResponse)
async def test_answer(req: TestAnswerRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")
    ts = sess["test_sessions"].get(req.test_session_id)
    if not ts or ts["complete"]:
        raise HTTPException(404, "Test session not found or already complete.")
    if ts["view_index"] is not None:
        raise HTTPException(400, "You are in review mode. Navigate back to the current question first.")

    ts["history"].append(req.answer)
    result = evaluate_answer(
        content=_active_content(sess),
        test_type=ts["test_type"],
        history=ts["history"],
        answer=req.answer,
        question_number=ts["current_question"],
        total_questions=ts["total_questions"],
    )

    ts["items"].append({
        "question": ts["current_q_text"],
        "answer": req.answer,
        "evaluation": result["evaluation"],
        "score": result["score"],
        "passed": False,
    })

    if result["is_complete"]:
        ts["complete"] = True
    else:
        ts["current_question"] += 1
        ts["current_q_text"] = result["next_question"] or ""
        if result["next_question"]:
            ts["history"].append(result["next_question"])

    return TestAnswerResponse(
        evaluation=result["evaluation"],
        score=result["score"],
        next_question=result["next_question"],
        question_number=ts["current_question"] if not result["is_complete"] else None,
        total_questions=ts["total_questions"],
        is_complete=result["is_complete"],
        final_report=result["final_report"],
    )


@app.post("/test/pass", response_model=TestAnswerResponse)
async def test_pass(req: TestPassRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")
    ts = sess["test_sessions"].get(req.test_session_id)
    if not ts or ts["complete"]:
        raise HTTPException(404, "Test session not found or already complete.")
    if ts["view_index"] is not None:
        raise HTTPException(400, "Navigate back to current question before passing.")

    is_last = ts["current_question"] >= ts["total_questions"]

    ts["items"].append({
        "question": ts["current_q_text"],
        "answer": "— passed —",
        "evaluation": "Question was skipped.",
        "score": None,
        "passed": True,
    })
    ts["history"].append("(passed)")

    next_q = None
    if not is_last:
        next_q = generate_next_after_pass(
            content=_active_content(sess),
            test_type=ts["test_type"],
            history=ts["history"],
            question_number=ts["current_question"],
            total_questions=ts["total_questions"],
        )
        ts["current_question"] += 1
        ts["current_q_text"] = next_q or ""
        if next_q:
            ts["history"].append(next_q)
    else:
        ts["complete"] = True

    final_report = (
        "Test complete. You passed (skipped) one or more questions. "
        "Review the questions you passed to strengthen your understanding."
        if is_last else None
    )

    return TestAnswerResponse(
        evaluation="You passed this question. No worries — review it later!",
        score=None,
        next_question=next_q,
        question_number=ts["current_question"] if not is_last else None,
        total_questions=ts["total_questions"],
        is_complete=is_last,
        final_report=final_report,
    )


@app.post("/test/back", response_model=TestNavResponse)
async def test_back(req: TestNavRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")
    ts = sess["test_sessions"].get(req.test_session_id)
    if not ts:
        raise HTTPException(404, "Test session not found.")

    items = ts["items"]
    if not items:
        raise HTTPException(400, "No previous questions to go back to.")

    # Determine new view_index
    if ts["view_index"] is None:
        new_idx = len(items) - 1
    else:
        new_idx = ts["view_index"] - 1
        if new_idx < 0:
            raise HTTPException(400, "Already at the first question.")

    ts["view_index"] = new_idx
    item = items[new_idx]

    return TestNavResponse(
        question=item["question"],
        answer=item["answer"],
        evaluation=item["evaluation"],
        score=item["score"],
        item_index=new_idx,
        total_items=len(items),
        is_current=False,
        current_q_text=ts["current_q_text"],
        question_number=new_idx + 1,
        total_questions=ts["total_questions"],
        is_complete=ts["complete"],
    )


@app.post("/test/forward", response_model=TestNavResponse)
async def test_forward(req: TestNavRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session not found.")
    ts = sess["test_sessions"].get(req.test_session_id)
    if not ts:
        raise HTTPException(404, "Test session not found.")

    items = ts["items"]
    if ts["view_index"] is None:
        raise HTTPException(400, "Already at the current question.")

    new_idx = ts["view_index"] + 1

    if new_idx >= len(items):
        # Back to live question
        ts["view_index"] = None
        return TestNavResponse(
            question=ts["current_q_text"],
            answer=None,
            evaluation=None,
            score=None,
            item_index=len(items),
            total_items=len(items),
            is_current=True,
            current_q_text=ts["current_q_text"],
            question_number=ts["current_question"],
            total_questions=ts["total_questions"],
            is_complete=ts["complete"],
        )

    ts["view_index"] = new_idx
    item = items[new_idx]
    return TestNavResponse(
        question=item["question"],
        answer=item["answer"],
        evaluation=item["evaluation"],
        score=item["score"],
        item_index=new_idx,
        total_items=len(items),
        is_current=False,
        current_q_text=ts["current_q_text"],
        question_number=new_idx + 1,
        total_questions=ts["total_questions"],
        is_complete=ts["complete"],
    )


# Serve frontend
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="static")

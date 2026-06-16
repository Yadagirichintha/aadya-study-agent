from pydantic import BaseModel
from typing import Optional, List, Any


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    preview: str
    total_pages: int                 # 0 for non-PDF
    headings: List[str]             # section/chapter headings detected


class SelectRequest(BaseModel):
    session_id: str
    page_from: Optional[int] = None  # 1-based; None = not a page selection
    page_to: Optional[int] = None
    heading: Optional[str] = None    # select by heading/section name


class SelectResponse(BaseModel):
    active_preview: str              # first 300 chars of the selected slice
    total_chars: int


class LearnRequest(BaseModel):
    session_id: str
    mode: str
    topic: Optional[str] = None


class LearnResponse(BaseModel):
    content: str


class TeachStartRequest(BaseModel):
    session_id: str
    topic: Optional[str] = None


class TeachStartResponse(BaseModel):
    teach_session_id: str
    message: str


class TeachChatRequest(BaseModel):
    session_id: str
    teach_session_id: str
    message: str


class TeachChatResponse(BaseModel):
    reply: str


class TestStartRequest(BaseModel):
    session_id: str
    test_type: str        # viva | written
    num_questions: int = 5


class TestStartResponse(BaseModel):
    test_session_id: str
    first_question: str
    question_number: int
    total_questions: int


class TestAnswerRequest(BaseModel):
    session_id: str
    test_session_id: str
    answer: str


class TestAnswerResponse(BaseModel):
    evaluation: str
    score: Optional[int]
    next_question: Optional[str]
    question_number: Optional[int]
    total_questions: int
    is_complete: bool
    final_report: Optional[str]


class TestPassRequest(BaseModel):
    session_id: str
    test_session_id: str


class TestNavRequest(BaseModel):
    session_id: str
    test_session_id: str


class TestNavResponse(BaseModel):
    question: str
    answer: Optional[str]
    evaluation: Optional[str]
    score: Optional[int]
    item_index: int          # 0-based index of the item being viewed
    total_items: int         # how many completed items exist
    is_current: bool         # True if we're back at the live question
    current_q_text: Optional[str]   # live question text when is_current=True
    question_number: int
    total_questions: int
    is_complete: bool

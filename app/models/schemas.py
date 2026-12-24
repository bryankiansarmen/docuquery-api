from enum import Enum
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from typing import Optional

class Question(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    document_id: str
    session_id: Optional[str] = Field(default=None, max_length=100)

class DocumentMetadata(BaseModel):
    document_id: str
    file_name: str
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    chunk_count: int
    page_count: int
    user_id: Optional[str] = None

class JobStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"

from pydantic import BaseModel
from typing import List, Optional

class ChatMessage(BaseModel):
    message: str
    user_id: Optional[str] = "anonymous"
    
class DocumentProcessResponse(BaseModel):
    success: bool
    message: str
    processed_files: List[str]
    failed_files: List[str]
from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str


class Agent_request(BaseModel):
    question: str
    thread_id: int


class ChatResponse(BaseModel):
    answer: str

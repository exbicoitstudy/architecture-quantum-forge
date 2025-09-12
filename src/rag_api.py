from fastapi import FastAPI
from pydantic import BaseModel
from src.rag_core import answer_question

app = FastAPI()

class Query(BaseModel):
    q: str
    k: int = 5

@app.post("/ask")
def ask(payload: Query):
    return answer_question(payload.q, k=payload.k)

from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager
from main import RecipeRAGSystem


@asynccontextmanager
async def lifespan(app: FastAPI):
    rag_system = RecipeRAGSystem()
    rag_system.initialize_system()
    rag_system.build_knowledge_base()
    app.state.rag_system = rag_system
    yield


app = FastAPI(lifespan=lifespan)


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    answer = app.state.rag_system.ask_with_source(request.question)
    return {"answer": answer["answers"], "source": answer["sources"]}

from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from rag_pipeline import create_rag_chain
app=FastAPI()
security = HTTPBearer()
users = {
    "token_user_a": "user_a",
    "token_user_b": "user_b"
}
def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    token = credentials.credentials

    user_id = users.get(token)

    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token"
        )

    return user_id

rag_chain = create_rag_chain()
class QuestionRequest(BaseModel):
    question: str = Field(min_length=1,max_length=1000)
    @field_validator("question")
    @classmethod
    def validate_question(cls, value):
        if not value.strip():
            raise ValueError("Question cannot contain only whitespace")

        return value.strip()

@app.post("/ask")
def ask_question(request: QuestionRequest, current_user: str =Depends(get_current_user)):
    result = rag_chain.invoke({
    "question": request.question,
    "user_id": current_user
})

    sources = []
    seen_sources = set()

    for doc in result["context"]:
        source = doc.metadata["source"]
        page = doc.metadata.get("page")

        source_key = (source, page)

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "source": source,
                "page": page + 1 if page is not None else None
            })

    return {
        "answer": result["answer"],
        "sources": sources
    }
# @app.post("/ask")
# def ask_question(request:QuestionRequest):
#     result=rag_chain.invoke(request.question)
#     sources=[]

#     for doc in result["context"]:
#         source = doc.metadata["source"]
#         page = doc.metadata.get("page")
#         sources.append((source, page+1))

#     return {
#        "answer":result["answer"]
      
#     }

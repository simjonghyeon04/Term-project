import json
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from google import genai
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="AI 댓글 분석 & 자동 답장 API")

DATA_FILE = Path("comments.json")
MODEL_NAME = "gemini-2.5-flash-lite"


class CommentCreate(BaseModel):
    comment_id: str
    post_id: str
    author: str
    content: str
    tone: str = "친절함"


def load_comments() -> list[dict]:
    if not DATA_FILE.exists():
        return []
    try:
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_comments(items: list[dict]) -> None:
    DATA_FILE.write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def analyze_and_reply(comment_id: str, content: str, tone: str) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    items = load_comments()
    target = next((c for c in items if c["comment_id"] == comment_id), None)
    if not target:
        return

    try:
        client = genai.Client(api_key=api_key) if api_key else genai.Client()
        prompt = (
            "다음 댓글의 유형을 [긍정, 질문, 불만/건의, 중립] 중 하나만 골라 첫 줄에 적고, "
            "두 번째 줄부터는 지정된 말투로 자연스러운 답장 한 가지만 작성하세요. "
            "부가 설명이나 선택지는 쓰지 마세요.\n"
            f"말투: {tone}\n"
            f"댓글: {content}"
        )
        res = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        text = (res.text or "").strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        category = "중립"
        for cat in ["긍정", "질문", "불만/건의", "중립"]:
            if lines and cat in lines[0]:
                category = cat
                break

        reply = "\n".join(lines[1:]).strip() if len(lines) > 1 else text
        target["category"] = category
        target["reply"] = reply
        target["status"] = "completed"
    except Exception as exc:
        target["category"] = "중립"
        target["reply"] = f"답장 생성 중 오류가 발생했습니다: {exc}"
        target["status"] = "failed"

    save_comments(items)


@app.get("/api/comments")
def get_comments(category: Optional[str] = None):
    items = load_comments()
    if category and category != "전체":
        items = [c for c in items if c.get("category") == category]
    return items


@app.get("/api/comments/{comment_id}")
def get_comment(comment_id: str):
    items = load_comments()
    target = next((c for c in items if c["comment_id"] == comment_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="댓글을 찾을 수 없습니다.")
    return target


@app.post("/api/comments", status_code=201)
def create_comment(payload: CommentCreate, background_tasks: BackgroundTasks):
    if not payload.comment_id.strip() or not payload.content.strip():
        raise HTTPException(status_code=400, detail="comment_id와 content는 비어 있을 수 없습니다.")

    items = load_comments()
    if any(c["comment_id"] == payload.comment_id for c in items):
        raise HTTPException(status_code=400, detail="이미 존재하는 댓글 ID입니다.")

    new_item = {
        "comment_id": payload.comment_id,
        "post_id": payload.post_id,
        "author": payload.author,
        "content": payload.content,
        "tone": payload.tone,
        "category": "분석중",
        "reply": "",
        "status": "processing",
    }
    items.append(new_item)
    save_comments(items)

    background_tasks.add_task(
        analyze_and_reply,
        payload.comment_id,
        payload.content,
        payload.tone,
    )
    return new_item


@app.post("/webhook/comment", status_code=202)
def webhook_comment(payload: CommentCreate, background_tasks: BackgroundTasks):
    return create_comment(payload, background_tasks)


@app.delete("/api/comments/{comment_id}")
def delete_comment(comment_id: str):
    items = load_comments()
    filtered = [c for c in items if c["comment_id"] != comment_id]
    if len(filtered) == len(items):
        raise HTTPException(status_code=404, detail="댓글을 찾을 수 없습니다.")
    save_comments(filtered)
    return {"deleted": comment_id}
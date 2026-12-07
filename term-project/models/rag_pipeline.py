import os
from io import BytesIO
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

MODEL_NAME = "gemini-2.5-flash-lite"


def extract_text_from_upload(uploaded_file) -> str:
    name = (uploaded_file.name or "").lower()
    raw_bytes = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        reader = PdfReader(BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    try:
        return raw_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        return raw_bytes.decode("cp949", errors="ignore").strip()


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        chunks.append(cleaned[start : start + chunk_size])
        start += step
    return chunks


def retrieve_relevant_chunks(question: str, chunks: list[str], top_k: int = 3) -> list[str]:
    if not chunks:
        return []
    q_tokens = {w.strip(".,?!\"'()[]{}:;").lower() for w in question.split() if len(w.strip()) > 1}
    if not q_tokens:
        return chunks[:top_k]

    scored = []
    for idx, ch in enumerate(chunks):
        c_low = ch.lower()
        score = sum(1 for tok in q_tokens if tok in c_low)
        scored.append((score, idx, ch))

    scored.sort(key=lambda x: (-x[0], x[1]))
    top = [ch for score, _, ch in scored[:top_k] if score > 0]
    return top if top else chunks[:top_k]


def answer_with_rag(question: str, chunks: list[str]) -> dict:
    if not question.strip():
        return {"answer": "질문을 입력해 주세요.", "contexts": []}
    if not chunks:
        return {"answer": "먼저 문서를 업로드해 주세요.", "contexts": []}

    contexts = retrieve_relevant_chunks(question, chunks, top_k=3)
    context_block = "\n\n---\n\n".join(
        [f"[근거 {i+1}]\n{c}" for i, c in enumerate(contexts)]
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    try:
        client = genai.Client(api_key=api_key) if api_key else genai.Client()
        prompt = (
            "제공된 문서 근거만을 바탕으로 질문에 정확하고 간결하게 한국어로 답하세요. "
            "문서에 없는 내용은 지어내지 말고 문서에서 확인되지 않는다고 답하세요.\n\n"
            f"{context_block}\n\n"
            f"질문: {question}"
        )
        res = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        return {
            "answer": (res.text or "").strip() or "답변을 생성하지 못했습니다.",
            "contexts": contexts,
        }
    except Exception as e:
        return {
            "answer": f"Gemini 호출 오류: {e}",
            "contexts": contexts,
        }
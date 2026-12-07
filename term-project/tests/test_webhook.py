import time
import uuid
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

WEBHOOK_PATH = "/webhook/comment"
COMMENTS_PATH = "/api/comments"


def test_webhook_success_and_async_status():
    cid = f"test-cmt-{uuid.uuid4().hex[:8]}"
    sample = {
        "comment_id": cid,
        "post_id": "post-101",
        "author": "tester",
        "content": "배송이 언제쯤 오나요?",
        "tone": "친절함",
    }
    res = client.post(WEBHOOK_PATH, json=sample)
    assert res.status_code in (200, 201, 202), f"응답 오류: {res.status_code} {res.text}"

    final_status = None
    for _ in range(30):
        detail = client.get(f"{COMMENTS_PATH}/{cid}")
        if detail.status_code == 200:
            status = detail.json().get("status")
            if status in ("completed", "failed"):
                final_status = status
                break
        time.sleep(0.2)

    assert final_status in ("completed", "failed"), f"최종 상태 미도달: {final_status}"
    client.delete(f"{COMMENTS_PATH}/{cid}")


def test_webhook_validation_error_4xx():
    res = client.post(WEBHOOK_PATH, json={"comment_id": ""})
    assert 400 <= res.status_code < 500


def test_webhook_duplicate_comment_id():
    cid = f"test-cmt-dup-{uuid.uuid4().hex[:8]}"
    sample = {
        "comment_id": cid,
        "post_id": "post-102",
        "author": "tester",
        "content": "교환 절차 알려주세요.",
        "tone": "친절함",
    }
    first = client.post(WEBHOOK_PATH, json=sample)
    assert first.status_code in (200, 201, 202)

    second = client.post(WEBHOOK_PATH, json=sample)
    assert second.status_code == 400

    client.delete(f"{COMMENTS_PATH}/{cid}")
import pandas as pd
from PIL import Image
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="AI Analytics & Auto-Reply Platform", layout="wide")
st.title("AI Analytics & Auto-Reply Platform")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. 댓글 분석 & 자동 답장",
    "2. Titanic ML",
    "3. ResNet-18 분류",
    "4. YOLOv8 탐지",
    "5. RAG 문서 Q&A",
])

with tab1:
    st.subheader("웹훅 댓글 전송 & 자동 답장 관리")
    col_left, col_right = st.columns([1, 1.5])

    with col_left:
        st.markdown("### 새 댓글 웹훅 전송")
        with st.form("webhook_form"):
            comment_id = st.text_input("comment_id", value="cmt-101")
            post_id = st.text_input("post_id", value="post-1")
            author = st.text_input("author", value="홍길동")
            content = st.text_area("content", value="배송이 언제 오나요?")
            tone = st.selectbox("tone", ["친절함", "정중함", "간결함", "유쾌함"])
            submitted = st.form_submit_button("웹훅 전송 (/webhook/comment)")

        if submitted:
            if not comment_id.strip() or not content.strip():
                st.error("comment_id와 content를 입력하세요.")
            else:
                try:
                    res = requests.post(
                        f"{API_BASE_URL}/webhook/comment",
                        json={
                            "comment_id": comment_id.strip(),
                            "post_id": post_id.strip(),
                            "author": author.strip(),
                            "content": content.strip(),
                            "tone": tone,
                        },
                        timeout=3,
                    )
                    if res.status_code in (200, 201, 202):
                        st.success("웹훅 접수 완료! 새로고침으로 답장을 확인하세요.")
                    else:
                        st.error(f"오류 ({res.status_code}): {res.text}")
                except Exception as e:
                    st.error(f"백엔드 연결 실패: {e}")

    with col_right:
        st.markdown("### 댓글 & 답장 목록")
        top_c1, top_c2 = st.columns([2, 1])
        with top_c1:
            selected_cat = st.selectbox(
                "유형 필터", ["전체", "긍정", "질문", "불만/건의", "중립", "분석중"]
            )
        with top_c2:
            st.write("")
            if st.button("목록 새로고침", use_container_width=True):
                st.rerun()

        try:
            params = {"category": selected_cat} if selected_cat != "전체" else {}
            r = requests.get(f"{API_BASE_URL}/api/comments", params=params, timeout=2)
            r.raise_for_status()
            comments = r.json()

            if not comments:
                st.info("표시할 댓글이 없습니다.")
            else:
                for c in reversed(comments):
                    cid = c.get("comment_id", "")
                    with st.container(border=True):
                        st.markdown(
                            f"**ID:** `{cid}` | **작성자:** {c.get('author', '')} | "
                            f"**유형:** `{c.get('category', '')}` | **상태:** `{c.get('status', '')}`"
                        )
                        st.write(f"**댓글:** {c.get('content', '')}")
                        st.success(f"**자동 답장:** {c.get('reply', '') or '(생성 중...)'}")
                        if st.button("삭제", key=f"del_{cid}"):
                            d = requests.delete(f"{API_BASE_URL}/api/comments/{cid}", timeout=2)
                            if d.status_code == 200:
                                st.rerun()
                            else:
                                st.error(f"삭제 실패: {d.text}")
        except Exception:
            st.warning("FastAPI(8000포트)가 꺼져 있거나 아직 응답하지 않습니다. 백엔드를 먼저 실행해 주세요.")

with tab2:
    st.subheader("Titanic 6개 모델 비교 & test.csv 검증")
    if st.button("Titanic 6개 모델 학습 및 평가 실행", key="run_titanic_btn"):
        with st.spinner("6개 모델 교차검증 및 예측 실행 중..."):
            from models.ml_titanic import run_titanic_pipeline

            result = run_titanic_pipeline()

        if result.get("error"):
            st.error(result["error"])
        else:
            st.success(f"최고 성능 모델(CV Accuracy 기준): **{result['best_model_name']}**")
            st.dataframe(result["leaderboard"], use_container_width=True)

            preds = result.get("predictions")
            if preds is not None and not preds.empty:
                st.markdown(f"### test.csv 예측 결과 ({len(preds)}행)")
                st.dataframe(preds.head(20), use_container_width=True)
                st.download_button(
                    "예측 결과 CSV 다운로드",
                    data=preds.to_csv(index=False).encode("utf-8-sig"),
                    file_name="titanic_predictions.csv",
                    mime="text/csv",
                )
            else:
                st.info("`data/test.csv`가 없어 학습/검증 리더보드만 출력했습니다.")

with tab3:
    st.subheader("사전학습 ResNet-18 개·고양이 분류")
    img_file3 = st.file_uploader("이미지를 업로드하세요", type=["jpg", "jpeg", "png", "webp"], key="resnet_up")
    if img_file3 is not None:
        pil_img = Image.open(img_file3)
        st.image(pil_img, caption="업로드된 이미지", use_container_width=True)
        if st.button("ResNet-18 분류 실행", key="run_resnet_btn"):
            with st.spinner("ResNet-18 추론 중..."):
                from models.vision_resnet import predict_cat_or_dog

                res = predict_cat_or_dog(pil_img)
            st.success(f"분류 결과: **{res['binary_label']}** (신뢰도: {res['binary_confidence']:.2%})")
            c1, c2, c3 = st.columns(3)
            c1.metric("고양이 점수", f"{res['cat_score']:.2%}")
            c2.metric("개 점수", f"{res['dog_score']:.2%}")
            c3.metric("ImageNet Top-1", res["imagenet_top1"])
            st.dataframe(pd.DataFrame(res["top3"]), use_container_width=True)

with tab4:
    st.subheader("사전학습 YOLOv8 Nano 객체 탐지")
    conf_val = st.slider("신뢰도 임계값 (Confidence)", 0.1, 0.9, 0.25, 0.05)
    img_file4 = st.file_uploader("객체 탐지할 이미지를 업로드하세요", type=["jpg", "jpeg", "png", "webp"], key="yolo_up")
    if img_file4 is not None:
        pil_img4 = Image.open(img_file4)
        if st.button("YOLOv8 객체 탐지 실행", key="run_yolo_btn"):
            with st.spinner("YOLOv8 탐지 중..."):
                from models.vision_yolo import detect_objects

                res4 = detect_objects(pil_img4, conf_threshold=conf_val)
            st.image(res4["annotated_image"], caption=f"탐지 결과 ({res4['count']}개 객체)", use_container_width=True)
            if res4["detections"]:
                st.dataframe(pd.DataFrame(res4["detections"]), use_container_width=True)
            else:
                st.info("탐지된 객체가 없습니다. 임계값을 낮춰 보세요.")

with tab5:
    st.subheader("RAG 문서 업로드 & Gemini Q&A")
    if "rag_chunks" not in st.session_state:
        st.session_state.rag_chunks = []

    doc_file = st.file_uploader("문서 업로드 (.txt, .md, .pdf)", type=["txt", "md", "pdf"], key="rag_up")
    if doc_file is not None and st.button("문서 인덱싱", key="index_doc_btn"):
        with st.spinner("문서 청크 분할 중..."):
            from models.rag_pipeline import chunk_text, extract_text_from_upload

            raw_text = extract_text_from_upload(doc_file)
            chunks = chunk_text(raw_text)
            st.session_state.rag_chunks = chunks
        if chunks:
            st.success(f"총 {len(chunks)}개 청크로 분할 완료!")
        else:
            st.warning("문서에서 텍스트를 추출하지 못했습니다.")

    question = st.text_input("문서에 대해 질문하세요", placeholder="예: 핵심 요약이나 주요 규칙을 알려줘")
    if st.button("질문하기", key="ask_rag_btn"):
        with st.spinner("답변 생성 중..."):
            from models.rag_pipeline import answer_with_rag

            rag_res = answer_with_rag(question, st.session_state.rag_chunks)
        st.markdown("### 답변")
        st.write(rag_res["answer"])
        if rag_res["contexts"]:
            with st.expander("참고한 문서 조각 보기"):
                for i, ctx in enumerate(rag_res["contexts"], 1):
                    st.markdown(f"**조각 {i}**")
                    st.write(ctx)
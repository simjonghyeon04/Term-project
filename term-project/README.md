# 💬 AI 댓글 분석 및 자동 답장 대시보드

FastAPI 백엔드와 Streamlit 프론트엔드, 그리고 Google Gemini (`gemini-3.5-flash-lite`)를 연동해 사용자 댓글의 유형(긍정/질문/불만/중립)을 자동 분류하고 설정한 말투에 맞춰 답글을 생성하는 웹 애플리케이션입니다.

## 주요 기능
- **비동기 댓글 처리 (`BackgroundTasks`)**: 댓글 접수 즉시 응답을 반환하고 백그라운드에서 AI 분석 및 답글 생성
- **댓글 유형 자동 분류 및 말투 제어**: `친절함`, `정중함`, `유쾌함`, `간결함` 4가지 톤앤매너 지원
- **데이터 영구 저장**: `comments.json` 로컬 스토리지 연동으로 서버 재시작 후에도 기록 유지
- **실시간 관리 대시보드**: 유형별 통계, 필터링, 원클릭 답글 복사 및 삭제 기능

## 실행 방법

1. 가상환경 활성화 및 패키지 설치
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
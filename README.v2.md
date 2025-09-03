# Chatbot-Backend

진단 결과/요약/유사질환 등 컨텍스트를 기반으로 환자 질의응답을 수행하는 FastAPI 챗봇 백엔드입니다. OpenAI API를 이용해 대화를 생성하고, 세션 메모리를 관리합니다.

## 요구사항
- Python 3.12+
- pip / virtualenv (또는 Docker)

## 빠른 시작
- 로컬 실행
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8003 --reload
```
- Docker
```bash
docker build -t skinmatch/chatbot-backend:latest .
docker run -p 8003:8003 skinmatch/chatbot-backend:latest
# 또는
docker compose up -d
```

## 환경 변수(예시)
- PORT=8003, LOG_LEVEL=info
- OPENAI_API_KEY=your_openai_api_key
- ALLOWED_ORIGINS (선택)

## API 개요
- Base URL: `http://localhost:8003`
- 문서: `/docs`, `/redoc`

- 세션
  - POST `/session/init`: 컨텍스트로 세션 생성
  - GET `/session/{session_id}`: 세션 스냅샷 조회
  - POST `/session/reset`: 세션 초기화(히스토리만 or 전체 삭제)
  - POST `/session/append-context`: 컨텍스트 일부 필드 추가/병합

- 상담
  - POST `/consult/start`: 분석 결과로 세션 생성 후 인사/첫 응답
  - POST `/consult/message`: 기존 세션에 사용자 메시지 전송 후 응답

## 디렉터리 구조
- `app/main.py`: FastAPI 진입점
- `app/api/chat_clean.py`: 세션/대화 API
- `app/services/*`: OpenAI 클라이언트, 세션 메모리, 컨텍스트 매핑
- `app/models/schemas.py`: 요청/응답 스키마


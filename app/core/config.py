from pydantic_settings import BaseSettings
from dotenv import load_dotenv
import os

load_dotenv()


class Settings(BaseSettings):
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    MODEL: str = os.getenv("MODEL", "gpt-4o-mini")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "info")
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8003"))
    ALLOWED_ORIGINS: str = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000")

    # Optional Rerank settings (kept to avoid extra env validation errors)
    RERANK_STRATEGY: str = os.getenv("RERANK_STRATEGY", "none")  # none | llm
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "10"))
    RERANK_WEIGHT: float = float(os.getenv("RERANK_WEIGHT", "0.5"))
    
    # Qdrant 설정
    QDRANT_URL: str = os.getenv("QDRANT_URL", "")
    QDRANT_API_KEY: str = os.getenv("QDRANT_API_KEY", "")
    
    # 컬렉션 이름
    CHILDREN_COLLECTION: str = os.getenv("CHILDREN_COLLECTION", "derm_children")
    PARENTS_COLLECTION: str = os.getenv("PARENTS_COLLECTION", "derm_parents")
    MEDICAL_COLLECTION: str = os.getenv("MEDICAL_COLLECTION", "medical_data")
    DISEASES_COLLECTION: str = os.getenv("DISEASES_COLLECTION", "diseases_wiki_v1")
    
    # 검색 설정
    DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "50"))
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "1536"))
    
    # 질환 검색(RAG) 리트리버 파라미터
    DISEASES_RETRIEVER_K: int = int(os.getenv("DISEASES_RETRIEVER_K", "6"))
    DISEASES_MMR_LAMBDA: float = float(os.getenv("DISEASES_MMR_LAMBDA", "0.5"))

    # AI 기반 쿼리 보강 가드레일
    DISEASES_AI_ENHANCE: bool = os.getenv("DISEASES_AI_ENHANCE", "true").lower() == "true"
    DISEASES_AI_CONFIDENCE: float = float(os.getenv("DISEASES_AI_CONFIDENCE", "0.6"))
    DISEASES_AI_MAX_LEN: int = int(os.getenv("DISEASES_AI_MAX_LEN", "200"))

    # 병원 데이터 프리패치 토글 (세션 초기화 시 선제적 검색 여부)
    HOSPITAL_PREFETCH: bool = os.getenv("HOSPITAL_PREFETCH", "false").lower() == "true"

    # 선택: 부모 레코드를 로컬 JSONL에서 직접 조회할 경로(인덱스 없이 사용 시)
    PARENTS_JSONL_PATH: str = os.getenv("PARENTS_JSONL_PATH", "")

    # 질환명 감지 및 동의어 보강 관련(하드코딩 방지용 외부 설정)
    # 콤마 구분 문자열: "흑색점,모반,사마귀" 형태
    DISEASE_EXPLICIT_TERMS: str = os.getenv("DISEASE_EXPLICIT_TERMS", "")
    # JSON 문자열: '{"흑색점":["악성흑색종","모반"]}' 형태, 기본 비움
    DISEASE_SYNONYMS_JSON: str = os.getenv("DISEASE_SYNONYMS_JSON", "")

    class Config:
        env_file = ".env"


settings = Settings()

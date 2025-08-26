"""
OpenAI 임베딩 생성 유틸리티
"""

from openai import OpenAI
from typing import List
import logging
from config.settings import OPENAI_API_KEY, EMBEDDING_MODEL

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """OpenAI 임베딩 생성 클래스"""
    
    def __init__(self):
        """OpenAI 클라이언트 초기화"""
        try:
            self.client = OpenAI(api_key=OPENAI_API_KEY)
            logger.info("OpenAI 클라이언트 초기화 성공")
        except Exception as e:
            logger.error(f"OpenAI 클라이언트 초기화 실패: {e}")
            raise
    
    async def generate_embedding(self, text: str) -> List[float]:
        """
        텍스트에서 임베딩 벡터 생성 (코사인 유사도 검색용)
        
        Args:
            text: 임베딩할 텍스트 (질환명 + 증상)
            
        Returns:
            임베딩 벡터
        """
        try:
            # 텍스트 전처리 - 의료용어 정규화
            clean_text = text.replace("\n", " ").strip()
            
            # 빈 텍스트 검사
            if not clean_text:
                raise ValueError("임베딩할 텍스트가 비어있습니다")
            
            logger.info(f"임베딩 생성 시작: '{clean_text[:100]}...'")
            
            response = self.client.embeddings.create(
                input=clean_text,
                model=EMBEDDING_MODEL
            )
            
            embedding = response.data[0].embedding
            logger.info(f"✅ 임베딩 생성 완료: {len(embedding)}차원")
            
            return embedding
            
        except Exception as e:
            logger.error(f"❌ 임베딩 생성 실패: {e}")
            raise
    
    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        여러 텍스트에 대한 배치 임베딩 생성
        
        Args:
            texts: 임베딩할 텍스트 리스트
            
        Returns:
            임베딩 벡터 리스트
        """
        try:
            # 텍스트 전처리
            clean_texts = [text.replace("\n", " ").strip() for text in texts]
            
            response = self.client.embeddings.create(
                input=clean_texts,
                model=EMBEDDING_MODEL
            )
            
            embeddings = [data.embedding for data in response.data]
            logger.info(f"배치 임베딩 생성 완료: {len(embeddings)}개")
            
            return embeddings
            
        except Exception as e:
            logger.error(f"배치 임베딩 생성 실패: {e}")
            raise
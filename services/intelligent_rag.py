"""
지능적 RAG 시스템 - LLM 기반 질의 이해 + 고급 검색

주의: 현재 프로젝트 경로에서 이 모듈은 사용되지 않는 실험용 코드입니다.
      동작 보장은 하지 않으며, 실제 검색 파이프라인은
      DynamicHospitalSearch/DiseaseSearchService를 사용합니다.
"""

from typing import Dict, List, Any, Optional, Tuple
import logging
import json
import asyncio
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

from config.settings import OPENAI_API_KEY, EMBEDDING_MODEL
from utils.embeddings import EmbeddingGenerator
from services.context_manager import ContextManager

logger = logging.getLogger(__name__)

class IntelligentRAG:
    """지능적 RAG 시스템 - LLM + 다중 검색 기법 통합"""
    
    def __init__(self):
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)
        self.embedding_generator = EmbeddingGenerator()
        self.context_manager = ContextManager()
        
        # BM25용 TF-IDF 벡터라이저 (키워드 기반 검색)
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words=None,  # 한국어는 직접 처리
            max_features=1000
        )
        
        # 한국어 불용어 (간단한 버전)
        self.korean_stopwords = {
            '의', '가', '이', '을', '를', '에', '와', '과', '로', '으로', 
            '은', '는', '도', '만', '부터', '까지', '에서', '에게', '한테',
            '알려', '줘', '주세요', '해줘', '보여', '찾아', '어디'
        }

    async def understand_query(self, question: str, session_id: str) -> Dict[str, Any]:
        """
        LLM을 사용하여 사용자 질의 의도 파악
        
        Args:
            question: 사용자 질문
            session_id: 세션 ID
            
        Returns:
            질의 이해 결과
        """
        try:
            # 1. LLM에게 질의 분석 요청
            system_prompt = """
            당신은 병원 정보 질의 분석 전문가입니다. 
            사용자의 질문을 분석하여 다음 JSON 형태로 응답하세요:

            {
                "intent": "hospital_info|general_question|disease_recommendation",
                "info_type": ["phone", "address", "hours", "specialties", "all"],
                "hospital_identifier": {
                    "type": "number|name|none",
                    "value": "식별값 (예: 1, '삼성병원')",
                    "position": "first|last|specific"
                },
                "confidence": 0.0-1.0,
                "reasoning": "분석 이유"
            }

            예시:
            - "1번 병원 전화번호 알려줘" → {"intent": "hospital_info", "info_type": ["phone"], "hospital_identifier": {"type": "number", "value": "1"}}
            - "삼성병원 위치 어디야?" → {"intent": "hospital_info", "info_type": ["address"], "hospital_identifier": {"type": "name", "value": "삼성병원"}}
            - "첫번째 병원 정보 다 보여줘" → {"intent": "hospital_info", "info_type": ["all"], "hospital_identifier": {"type": "number", "value": "1", "position": "first"}}
            """

            user_prompt = f"질문: {question}"

            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1
            )

            # JSON 파싱 (공용 유틸 사용)
            analysis_text = response.choices[0].message.content.strip()
            from utils.text import parse_json_object
            
            analysis = parse_json_object(analysis_text)
            if analysis is None:
                raise ValueError("JSON 파싱 실패")
            
            logger.info(f"LLM 질의 분석 완료: {analysis}")
            return analysis
            
        except Exception as e:
            logger.error(f"LLM 질의 분석 실패: {e}")
            # 폴백: 기본 분석
            return self._fallback_analysis(question)

    def _fallback_analysis(self, question: str) -> Dict[str, Any]:
        """LLM 분석 실패 시 폴백 분석"""
        return {
            "intent": "hospital_info" if any(keyword in question for keyword in ['병원', '전화', '주소', '위치']) else "general_question",
            "info_type": ["all"],
            "hospital_identifier": {"type": "none", "value": None},
            "confidence": 0.3,
            "reasoning": "폴백 분석"
        }

    async def find_hospitals_hybrid_search(
        self, 
        session_id: str, 
        query_analysis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        하이브리드 검색: BM25 + Dense Retrieval + 크로스인코더
        
        Args:
            session_id: 세션 ID
            query_analysis: LLM 분석 결과
            
        Returns:
            검색된 병원 리스트
        """
        try:
            logger.info(f"병원 검색 시작: {session_id}, 분석: {query_analysis}")
            
            # 1. 캐시된 병원 정보 가져오기
            context = self.context_manager.get_context(session_id)
            if not context:
                logger.warning(f"컨텍스트를 찾을 수 없습니다: {session_id}")
                return []
                
            if not context.recommended_hospitals:
                logger.warning(f"캐시된 병원 정보가 없습니다: {session_id}")
                return []
            
            hospitals = list(context.recommended_hospitals.values())
            logger.info(f"캐시된 병원 {len(hospitals)}개 확인")
            
            hospital_identifier = query_analysis.get("hospital_identifier", {})
            
            # 2. 병원 식별자가 있는 경우
            if hospital_identifier.get("type") != "none":
                logger.info(f"특정 병원 식별 시도: {hospital_identifier}")
                identified_hospitals = await self._identify_specific_hospital(
                    hospitals, hospital_identifier
                )
                if identified_hospitals:
                    logger.info(f"특정 병원 {len(identified_hospitals)}개 찾음")
                    return identified_hospitals
                else:
                    logger.warning("특정 병원을 찾지 못함")
            
            # 3. 전체 병원 반환 (순위 정렬)
            logger.info("전체 병원 목록 반환")
            ranked_hospitals = await self._rank_hospitals(hospitals, query_analysis)
            logger.info(f"순위 정렬된 병원 {len(ranked_hospitals)}개 반환")
            return ranked_hospitals
            
        except Exception as e:
            logger.error(f"하이브리드 검색 실패: {e}")
            return []

    async def _identify_specific_hospital(
        self, 
        hospitals: List[Dict], 
        identifier: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """특정 병원 식별"""
        
        logger.info(f"병원 식별 시도: type={identifier.get('type')}, value={identifier.get('value')}")
        
        if identifier["type"] == "number":
            # 번호 기반 식별
            try:
                number = int(identifier["value"])
                logger.info(f"번호 기반 식별: {number}, 총 병원 수: {len(hospitals)}")
                if 1 <= number <= len(hospitals):
                    selected = hospitals[number - 1]  # 1-based indexing
                    logger.info(f"번호 {number}에 해당하는 병원 찾음: {selected.get('name', 'N/A')}")
                    return [selected]
                else:
                    logger.warning(f"번호 {number}가 범위를 벗어남 (1-{len(hospitals)})")
            except (ValueError, IndexError) as e:
                logger.warning(f"번호 파싱 실패: {e}")
                
            # 순서 기반 식별
            position = identifier.get("position", "")
            if position == "first":
                if hospitals:
                    logger.info(f"첫 번째 병원 선택: {hospitals[0].get('name', 'N/A')}")
                    return [hospitals[0]]
            elif position == "last":
                if hospitals:
                    logger.info(f"마지막 병원 선택: {hospitals[-1].get('name', 'N/A')}")
                    return [hospitals[-1]]
                
        elif identifier["type"] == "name":
            # 병원명 기반 유사도 검색
            target_name = identifier["value"]
            logger.info(f"병원명 검색: '{target_name}'")
            return await self._find_by_name_similarity(hospitals, target_name)
        
        logger.warning("적합한 병원을 찾지 못함")
        return []

    async def _find_by_name_similarity(
        self, 
        hospitals: List[Dict], 
        target_name: str
    ) -> List[Dict[str, Any]]:
        """병원명 유사도 기반 검색"""
        
        try:
            logger.info(f"병원명 유사도 검색 시작: '{target_name}', 총 {len(hospitals)}개 병원")
            
            # 1. 정확한 매치 우선
            for i, hospital in enumerate(hospitals):
                hospital_name = hospital.get("name", "")
                if target_name in hospital_name:
                    logger.info(f"정확한 매치 찾음: {hospital_name}")
                    return [hospital]
            
            logger.info("정확한 매치 없음, 임베딩 유사도 검색 시도")
            
            # 2. 간단한 문자열 유사도 (임베딩 대신)
            best_match = None
            best_score = 0
            
            for hospital in hospitals:
                hospital_name = hospital.get("name", "").lower()
                target_lower = target_name.lower()
                
                # 부분 문자열 매치 점수
                if target_lower in hospital_name:
                    score = len(target_lower) / len(hospital_name)
                    if score > best_score:
                        best_score = score
                        best_match = hospital
                        
                # 키워드 일부 매치
                target_words = target_lower.split()
                for word in target_words:
                    if word in hospital_name and len(word) > 1:
                        score = len(word) / len(hospital_name) * 0.5
                        if score > best_score:
                            best_score = score
                            best_match = hospital
            
            if best_match and best_score > 0.1:
                logger.info(f"유사도 매치 찾음: {best_match.get('name', 'N/A')} (점수: {best_score:.2f})")
                return [best_match]
            
            logger.warning("유사도 검색에서도 매치를 찾지 못함")
            return []
            
        except Exception as e:
            logger.error(f"병원명 유사도 검색 실패: {e}")
            return []

    def _bm25_hospital_search(
        self, 
        hospitals: List[Dict], 
        query: str
    ) -> List[Dict[str, Any]]:
        """BM25 기반 키워드 검색"""
        
        try:
            # 병원 이름과 설명 텍스트 준비
            documents = []
            for hospital in hospitals:
                doc = f"{hospital.get('name', '')} {hospital.get('description', '')} {' '.join(hospital.get('specialties', []))}"
                documents.append(doc)
            
            if not documents:
                return []
            
            # TF-IDF 벡터화
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
            query_vector = self.tfidf_vectorizer.transform([query])
            
            # 코사인 유사도 계산
            similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
            
            # 상위 결과 반환 (임계값 0.1 이상)
            ranked_indices = similarities.argsort()[::-1]
            results = []
            
            for idx in ranked_indices:
                if similarities[idx] >= 0.1:
                    results.append(hospitals[idx])
                if len(results) >= 3:  # 최대 3개
                    break
            
            return results
            
        except Exception as e:
            logger.error(f"BM25 검색 실패: {e}")
            return hospitals[:3]  # 폴백: 상위 3개

    async def _rank_hospitals(
        self, 
        hospitals: List[Dict], 
        query_analysis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """병원 순위 정렬 (관련성 기반)"""
        
        try:
            # 요청된 정보 타입에 따른 가중치 적용
            info_types = query_analysis.get("info_type", ["all"])
            
            # 완전성 점수 계산 (요청된 정보를 모두 가지고 있는지)
            scored_hospitals = []
            
            for hospital in hospitals:
                completeness_score = 0
                total_requested = len(info_types)
                
                for info_type in info_types:
                    if info_type == "phone" and hospital.get("phone"):
                        completeness_score += 1
                    elif info_type == "address" and hospital.get("address"):
                        completeness_score += 1
                    elif info_type == "hours" and hospital.get("hours"):
                        completeness_score += 1
                    elif info_type == "specialties" and hospital.get("specialties"):
                        completeness_score += 1
                    elif info_type == "all":
                        # 전체 정보 요청 시 모든 필드 확인
                        available_fields = sum([
                            1 for field in ["phone", "address", "hours", "specialties"]
                            if hospital.get(field)
                        ])
                        completeness_score = available_fields / 4
                        break
                
                score = completeness_score / max(total_requested, 1)
                scored_hospitals.append((score, hospital))
            
            # 점수 기준 정렬
            scored_hospitals.sort(key=lambda x: x[0], reverse=True)
            
            return [hospital for _, hospital in scored_hospitals]
            
        except Exception as e:
            logger.error(f"병원 순위 정렬 실패: {e}")
            return hospitals

    async def generate_intelligent_response(
        self, 
        hospitals: List[Dict], 
        query_analysis: Dict[str, Any],
        original_question: str
    ) -> str:
        """
        LLM 기반 지능적 응답 생성
        
        Args:
            hospitals: 검색된 병원 리스트
            query_analysis: 질의 분석 결과
            original_question: 원본 질문
            
        Returns:
            자연스러운 응답
        """
        try:
            if not hospitals:
                return "죄송하지만 해당 조건에 맞는 병원 정보를 찾을 수 없습니다."
            
            # 병원 정보를 구조화된 텍스트로 변환
            hospital_info = self._format_hospitals_for_llm(hospitals, query_analysis)
            
            system_prompt = """
            당신은 친근한 의료 정보 도우미입니다.
            사용자의 질문에 대해 제공된 병원 정보를 바탕으로 자연스럽고 도움이 되는 응답을 생성하세요.
            
            규칙:
            1. 사용자가 요청한 정보에 집중하세요
            2. 이모지를 적절히 사용하여 읽기 쉽게 하세요
            3. 번호가 있는 경우 순서대로 나열하세요
            4. 정보가 없는 항목은 "문의 바랍니다" 등으로 안내하세요
            5. 따뜻하고 도움이 되는 톤을 유지하세요
            """
            
            user_prompt = f"""
            사용자 질문: {original_question}
            질의 의도: {query_analysis.get('intent')}
            요청 정보: {', '.join(query_analysis.get('info_type', []))}
            
            병원 정보:
            {hospital_info}
            
            위 정보를 바탕으로 사용자 질문에 적합한 응답을 생성해주세요.
            """
            
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"지능적 응답 생성 실패: {e}")
            return self._fallback_response_generation(hospitals, query_analysis)

    def _format_hospitals_for_llm(
        self, 
        hospitals: List[Dict], 
        query_analysis: Dict[str, Any]
    ) -> str:
        """LLM용 병원 정보 포매팅"""
        
        formatted_info = []
        info_types = query_analysis.get("info_type", ["all"])
        
        for i, hospital in enumerate(hospitals, 1):
            hospital_text = [f"{i}. {hospital.get('name', '정보 없음')}"]
            
            if "all" in info_types or "phone" in info_types:
                phone = hospital.get('phone', '문의 바랍니다')
                hospital_text.append(f"   전화: {phone}")
                
            if "all" in info_types or "address" in info_types:
                address = hospital.get('address', '주소 정보 없음')
                hospital_text.append(f"   주소: {address}")
                
            if "all" in info_types or "hours" in info_types:
                hours = hospital.get('hours', '진료시간 문의 바랍니다')
                hospital_text.append(f"   진료시간: {hours}")
                
            if "all" in info_types or "specialties" in info_types:
                specialties = hospital.get('specialties', [])
                if isinstance(specialties, list):
                    specialties = ', '.join(specialties) if specialties else '전문분야 정보 없음'
                hospital_text.append(f"   전문분야: {specialties}")
            
            formatted_info.append('\n'.join(hospital_text))
        
        return '\n\n'.join(formatted_info)

    def _fallback_response_generation(
        self, 
        hospitals: List[Dict], 
        query_analysis: Dict[str, Any]
    ) -> str:
        """폴백 응답 생성"""
        
        if not hospitals:
            return "죄송하지만 해당하는 병원 정보를 찾을 수 없습니다."
        
        info_types = query_analysis.get("info_type", ["all"])
        response_parts = []
        
        if len(hospitals) == 1:
            response_parts.append("요청하신 병원 정보입니다:")
        else:
            response_parts.append(f"관련 병원 정보 {len(hospitals)}곳을 찾았습니다:")
        
        response_parts.append("")
        
        for i, hospital in enumerate(hospitals, 1):
            hospital_info = [f"{i}. {hospital.get('name', '정보 없음')}"]
            
            if "all" in info_types or "phone" in info_types:
                phone = hospital.get('phone', '문의 바랍니다')
                hospital_info.append(f"   📞 {phone}")
                
            if "all" in info_types or "address" in info_types:
                address = hospital.get('address', '주소 정보 없음')
                hospital_info.append(f"   📍 {address}")
            
            response_parts.append('\n'.join(hospital_info))
        
        return '\n\n'.join(response_parts)

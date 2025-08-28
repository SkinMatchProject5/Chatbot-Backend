"""
동적 병원 검색 시스템 - 사용자 질문에 따라 실시간 Qdrant 검색
"""

from typing import Dict, List, Any, Optional
import logging
import json
import asyncio
import re
from openai import OpenAI
from rank_bm25 import BM25Okapi
import pickle
import os

from config.settings import (
    OPENAI_API_KEY,
    MODEL,
    RERANK_STRATEGY,
    RERANK_TOP_K,
    RERANK_WEIGHT,
    DISEASES_AI_ENHANCE,
    DISEASES_AI_CONFIDENCE,
    DISEASES_AI_MAX_LEN,
)
from utils.embeddings import EmbeddingGenerator
from utils.text import parse_json_object, parse_json_array
from utils.logging import log_search_result, log_query_enhancement, log_quality_filtering, log_adaptive_return
from utils.retry import retry_openai
from utils.qdrant_client import QdrantManager
from services.disease_search import DiseaseSearchService

logger = logging.getLogger(__name__)

class DynamicHospitalSearch:
    """사용자 질문 기반 실시간 병원 검색"""
    
    def __init__(self):
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)
        self.embedding_generator = EmbeddingGenerator()
        self.qdrant_manager = QdrantManager()
        self.disease_search = DiseaseSearchService()
        
        # BM25 인덱스 (병원 검색용)
        self.bm25_index = None
        self.hospital_docs = []
        self.bm25_cache_file = "./cache/hospital_bm25_index.pkl"

    async def analyze_unified_query_intent(self, user_query: str, session_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        통합 질의 분석: 개인 컨텍스트 vs 병원 검색 vs 질환 정보 질문 구분
        
        Args:
            user_query: 사용자 질문
            session_context: 세션 컨텍스트
            
        Returns:
            통합 분석 결과
        """
        try:
            # 1. 개인 컨텍스트 정보 질문인지 AI 분석
            personal_context_analysis = await self.analyze_personal_context_query(user_query, session_context)
            personal_confidence = personal_context_analysis.get("confidence", 0.0)
            
            # 개인 컨텍스트 질문이 확실한 경우 바로 반환
            if personal_context_analysis.get("is_personal_context", False) and personal_confidence > 0.7:
                return {
                    "query_type": "personal_context",
                    "confidence": personal_confidence,
                    "reasoning": f"개인 컨텍스트 질문 (신뢰도: {personal_confidence})"
                }
            
            # 2. 병원 검색 의도 분석
            hospital_analysis = await self.analyze_query_intent(user_query, session_context)
            
            # 3. 질환 정보 질문 분석
            disease_analysis = await self.disease_search.analyze_disease_query(user_query, session_context)
            
            # 3. 의도 결정 로직
            hospital_confidence = hospital_analysis.get("confidence", 0.0)
            disease_confidence = disease_analysis.get("confidence", 0.0)
            
            # 지능적 의도 결정 로직 (AI 분석 결과 기반)
            
            # 1. 고신뢰도 질환 정보 질문 우선 처리
            if (disease_analysis.get("is_disease_query", False) and 
                disease_confidence > 0.6):
                return {
                    "query_type": "disease_info",
                    "confidence": disease_confidence,
                    "hospital_analysis": hospital_analysis,
                    "disease_analysis": disease_analysis,
                    "reasoning": f"AI 분석: 질환 정보 우선 판단 (신뢰도: {disease_confidence})"
                }
            
            # 2. 고신뢰도 병원 검색 질문 처리
            elif (hospital_analysis.get("is_hospital_query", False) and 
                  hospital_confidence > 0.7):
                return {
                    "query_type": "hospital_search",
                    "confidence": hospital_confidence,
                    "hospital_analysis": hospital_analysis,
                    "disease_analysis": disease_analysis,
                    "reasoning": f"AI 분석: 병원 검색 확실 (신뢰도: {hospital_confidence})"
                }
            
            # 3. 세션 컨텍스트 활용한 지능적 판단
            elif session_context and (session_context.get("diagnosis") or session_context.get("similar_diseases")):
                # 세션에 진단 정보가 있고, 질환 정보 가능성이 있으면 우선 처리
                if disease_confidence > 0.3 and disease_confidence >= hospital_confidence - 0.1:
                    return {
                        "query_type": "disease_info",
                        "confidence": max(disease_confidence, 0.6),
                        "hospital_analysis": hospital_analysis,
                        "disease_analysis": disease_analysis,
                        "reasoning": f"세션 컨텍스트 활용: 질환 정보 추정 (질환: {disease_confidence}, 병원: {hospital_confidence})"
                    }
            
            # 4. 신뢰도 비교 판단
            if disease_confidence > hospital_confidence + 0.15:
                return {
                    "query_type": "disease_info",
                    "confidence": disease_confidence,
                    "hospital_analysis": hospital_analysis,
                    "disease_analysis": disease_analysis,
                    "reasoning": f"질환 정보 신뢰도 우세 ({disease_confidence} > {hospital_confidence})"
                }
            elif hospital_confidence > disease_confidence + 0.15:
                return {
                    "query_type": "hospital_search", 
                    "confidence": hospital_confidence,
                    "hospital_analysis": hospital_analysis,
                    "disease_analysis": disease_analysis,
                    "reasoning": f"병원 검색 신뢰도 우세 ({hospital_confidence} > {disease_confidence})"
                }
            
            # 5. 기본 처리 - 더 높은 신뢰도 선택
            else:
                if disease_confidence >= hospital_confidence:
                    return {
                        "query_type": "disease_info",
                        "confidence": max(disease_confidence, 0.4),
                        "hospital_analysis": hospital_analysis,
                        "disease_analysis": disease_analysis,
                        "reasoning": f"근소한 차이로 질환 정보 선택 (질환: {disease_confidence}, 병원: {hospital_confidence})"
                    }
                else:
                    return {
                        "query_type": "hospital_search",
                        "confidence": max(hospital_confidence, 0.4),
                        "hospital_analysis": hospital_analysis,
                        "disease_analysis": disease_analysis,
                        "reasoning": f"근소한 차이로 병원 검색 선택 (병원: {hospital_confidence}, 질환: {disease_confidence})"
                    }
                
        except Exception as e:
            logger.error(f"통합 질의 분석 실패: {e}")
            return {
                "query_type": "hospital_search",
                "confidence": 0.3,
                "hospital_analysis": {"is_hospital_query": False, "confidence": 0.3},
                "disease_analysis": {"is_disease_query": False, "confidence": 0.3},
                "reasoning": f"분석 오류, 기본 처리: {e}"
            }

    async def analyze_personal_context_query(self, user_query: str, session_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        AI를 사용하여 사용자 질문이 개인 세션 컨텍스트 관련인지 분석
        
        Args:
            user_query: 사용자 질문
            session_context: 세션 컨텍스트
            
        Returns:
            개인 컨텍스트 분석 결과
        """
        try:
            # 세션 컨텍스트가 없으면 개인 질문일 가능성 낮음
            if not session_context:
                return {
                    "is_personal_context": False,
                    "confidence": 0.1,
                    "reasoning": "세션 컨텍스트 없음"
                }
            
            # 세션 컨텍스트 정보 구성
            ctx_parts = []
            diagnosis = str(session_context.get("diagnosis", "")).strip()
            similar_diseases = session_context.get("similar_diseases", [])
            refined_symptoms = str(session_context.get("refined_symptoms", "")).strip()
            doctor_script = str(session_context.get("doctor_script", "")).strip()
            
            if diagnosis:
                ctx_parts.append(f"진단명: {diagnosis}")
            if similar_diseases:
                similar_text = ", ".join([str(s) for s in similar_diseases]) if isinstance(similar_diseases, list) else str(similar_diseases)
                ctx_parts.append(f"유사질환: {similar_text}")
            if refined_symptoms:
                ctx_parts.append(f"정리된 증상: {refined_symptoms}")
            if doctor_script:
                ctx_parts.append(f"의사 전달사항: {doctor_script}")
            
            if not ctx_parts:
                return {
                    "is_personal_context": False,
                    "confidence": 0.1,
                    "reasoning": "세션 컨텍스트 정보 없음"
                }
            
            ctx_text = "\n".join(ctx_parts)
            
            system_prompt = """
당신은 사용자 질문 분석 전문가입니다.
사용자의 질문이 개인 세션 컨텍스트(분석 결과)에 관한 것인지 판단하세요.

개인 컨텍스트 질문의 특징:
1. 내 진단, 내 결과, 내 증상에 대한 질문
2. 분석 결과에서 언급된 유사질환에 대한 질문
3. 의사에게 전달할 문구/내용에 대한 질문
4. 내 증상 정리 내용에 대한 질문
5. "내가", "나의", "이번 분석에서" 등의 개인적 표현

일반적인 의학 정보 질문과 구분:
- 개인 컨텍스트: "내 진단이 뭐야?", "유사질환에 대해 알려줘", "의사에게 뭐라고 말하지?"
- 일반 의학 정보: "이 병이 뭐야?", "치료 방법은?", "원인이 뭐야?"

다음 JSON 형태로만 응답하세요:
{
    "is_personal_context": true/false,
    "confidence": 0.0-1.0,
    "reasoning": "판단 근거"
}
"""
            
            user_prompt = f"""
사용자 질문: {user_query}

세션 컨텍스트:
{ctx_text}

위 정보를 바탕으로 사용자 질문이 개인 세션 컨텍스트에 관한 것인지 분석해주세요.
"""
            
            response = await retry_openai(
                self.openai_client.chat.completions.create,
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
            )
            
            analysis_text = response.choices[0].message.content.strip()
            
            # JSON 파싱
            parsed = parse_json_object(analysis_text)
            if parsed is not None:
                # 신뢰도 검증
                confidence = float(parsed.get("confidence", 0.0))
                confidence = max(0.0, min(1.0, confidence))  # 0-1 범위로 제한
                
                return {
                    "is_personal_context": bool(parsed.get("is_personal_context", False)),
                    "confidence": confidence,
                    "reasoning": str(parsed.get("reasoning", "AI 분석 완료"))
                }
            
            # 파싱 실패 시 기본값
            return {
                "is_personal_context": False,
                "confidence": 0.3,
                "reasoning": "JSON 파싱 실패"
            }
            
        except Exception as e:
            logger.error(f"개인 컨텍스트 분석 실패: {e}")
            return {
                "is_personal_context": False,
                "confidence": 0.0,
                "reasoning": f"분석 오류: {e}"
            }

    async def analyze_query_intent(self, user_query: str, session_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        AI가 사용자 질의를 분석하여 병원 검색 의도 파악
        
        Args:
            user_query: 사용자 질문
            
        Returns:
            질의 분석 결과
        """
        try:
            ctx_text = ""
            if session_context:
                d = session_context.get("diagnosis") or ""
                rs = session_context.get("refined_symptoms") or ""
                sim = session_context.get("similar_diseases") or []
                sim_txt = ", ".join(sim) if isinstance(sim, list) else str(sim)
                ctx_text = (
                    "세션 진단: " + str(d) + "\n"
                    + "세션 증상: " + str(rs) + "\n"
                    + "세션 유사질환: " + str(sim_txt) + "\n"
                )

            system_prompt_base = """
            당신은 병원 검색 의도 분석 전문가입니다.
            사용자의 질문을 분석하여 병원/의원 찾기 요청인지 판단하고 다음 JSON 형태로 응답하세요:

            {
                "is_hospital_query": true/false,
                "confidence": 0.0-1.0,
                "max_hospitals": 1-10,
                "query_type": "hospital_search|hospital_info|general_question",
                "target_condition": "추천의 기본 대상 질환(없으면 빈 문자열)",
                "uses_session_context": true/false,
                "reasoning": "판단 근거"
            }

            병원 검색 질문 명확한 판단 기준:
            1. 병원/의원/클리닉 위치나 찾기 요청: "병원 찾아줘", "어디서 치료받지?", "근처 병원"
            2. 병원 추천 요청: "추천해줘", "좋은 병원", "어느 병원이 나을까?"
            3. 병원 정보 요청: "전화번호", "주소", "진료시간", "예약"
            4. 치료 받을 곳 문의: "어디서 치료", "어느 의원", "병원 가야겠다"

            질환 정보 질문과 명확히 구분:
            - 질환 정보: "이 병의 특징", "증상이 뭐야", "치료는 어떻게", "원인이 뭐야"
            - 병원 검색: "어디서 치료받아야 해", "병원 추천해줘", "근처 병원 알려줘"

            판단 기준 강화:
            1. 명확한 병원 찾기 요청 → is_hospital_query: true, confidence: 0.8-0.95
            2. 치료 장소 관련 질문 → is_hospital_query: true, confidence: 0.7-0.85
            3. 의학적 정보나 질환 설명 요청 → is_hospital_query: false, confidence: 0.1-0.3
            4. 애매한 경우 → 낮은 confidence로 설정

            병원 개수 AI 추출:
            사용자 요청에서 수량 표현을 지능적으로 파악하여 적절한 병원 수를 반환하세요.
            """

            system_prompt = system_prompt_base
            if ctx_text:
                system_prompt += "\n세션 컨텍스트:\n" + ctx_text
            
            user_prompt = f"질문: {user_query}"
            
            response = await retry_openai(
                self.openai_client.chat.completions.create,
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
            )
            
            analysis_text = response.choices[0].message.content.strip()
            
            # JSON 파싱 (공용 유틸)
            parsed = parse_json_object(analysis_text)
            if parsed is not None:
                return parsed
            
            # 파싱 실패 시 기본값
            return {
                "is_hospital_query": False,
                "confidence": 0.3,
                "max_hospitals": 5,
                "query_type": "general_question",
                "target_condition": "",
                "uses_session_context": False,
                "reasoning": "파싱 실패"
            }
            
        except Exception as e:
            logger.error(f"AI 질의 분석 실패: {e}")
            return {
                "is_hospital_query": False,
                "confidence": 0.0,
                "max_hospitals": 5,
                "query_type": "general_question",
                "target_condition": "",
                "uses_session_context": False,
                "reasoning": f"분석 오류: {e}"
            }

    async def search_hospitals_for_query(
        self,
        user_query: str,
        max_hospitals: int = 5,
        session_context: Optional[Dict[str, Any]] = None,
        cached_hospitals: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        사용자 질문을 분석하여 Qdrant DB에서 관련 병원 검색
        
        Args:
            user_query: 사용자 질문 (예: "표피낭종 치료하는 병원 하나만 알려줘")
            max_hospitals: 최대 반환 병원 수
            
        Returns:
            검색된 병원 정보 리스트
        """
        try:
            # 1. 사용자 질문에서 의료 키워드 추출
            medical_keywords = await self._extract_medical_keywords(user_query, session_context)

            # 0-a. 질의가 매우 일반적이면(질환/증상/치료 키워드 없음) 캐시 우선 반환
            is_generic = not any([
                medical_keywords.get("diseases"),
                medical_keywords.get("symptoms"),
                medical_keywords.get("treatments"),
            ])
            if is_generic and cached_hospitals:
                try:
                    # 일반 질의는 세션 컨텍스트 정렬을 우선 사용(LLM 편향 방지)
                    ranked_cached = self._rank_by_session_context(list(cached_hospitals), session_context)
                    return ranked_cached[:max_hospitals]
                except Exception as e:
                    logger.warning(f"일반 질의 캐시 우선 처리 실패: {e}")
            
            # 2. AI 보강: 병원 추천용 질환 키워드 결정(사용자 명시 질환 우선, 없으면 세션 진단 기반)
            medical_keywords = await self._enhance_hospital_query_with_context(
                user_query, medical_keywords, session_context
            )

            # 3. 검색 쿼리 생성 (임베딩에는 질환명만 사용)
            search_query = self._build_search_query(medical_keywords, user_query, session_context)
            
            # 4. 실시간 임베딩 생성
            query_embedding = await self.embedding_generator.generate_embedding(search_query)
            
            # 0. 캐시 후보 우선 리랭크 사용 시도
            if cached_hospitals and RERANK_STRATEGY.lower() == "llm":
                try:
                    reranked_cached = await self._llm_rerank(list(cached_hospitals), user_query)
                    if len(reranked_cached) >= max_hospitals:
                        return reranked_cached[:max_hospitals]
                except Exception as e:
                    logger.warning(f"캐시 리랭크 실패: {e}")

            # 5. medical_data에서 '자식' 검색 → parent_id 추출 → 부모(병원) 레코드 조회
            # 적응형 하이브리드 검색: 높은 임계값으로 시작해서 점진적으로 낮춤
            child_hits = None
            for threshold in [0.6, 0.5, 0.4, 0.3]:  # BM25로 더 낮은 임계값 사용
                child_hits = await self._hybrid_children_search(
                    query=search_query,
                    query_embedding=query_embedding,
                    top_k=max_hospitals * 6,
                    score_threshold=threshold
                )
                if child_hits and len(child_hits) >= 1:  # 최소 1개 이상 찾으면 중단 (BM25가 더 관대함)
                    log_search_result(logger, "하이브리드 병원 검색", len(child_hits))
                    break
            
            # 결과가 없으면 기본 threshold로 재시도
            if not child_hits:
                child_hits = await self._hybrid_children_search(
                    query=search_query,
                    query_embedding=query_embedding,
                    top_k=max_hospitals * 6,
                    score_threshold=0.2  # 더 낮은 최소 임계값
                )
            hospitals: List[Dict[str, Any]] = []

            if child_hits:
                parent_ids = self._extract_unique_parent_ids(child_hits, max_hospitals * 3)
                if parent_ids:
                    parent_records = await self.qdrant_manager.get_medical_parents_by_ids(parent_ids)
                    if parent_records:
                        hospitals = await self._process_and_filter_hospitals(
                            parent_records,
                            medical_keywords,
                            max_hospitals,
                            original_query=user_query,
                            session_context=session_context,
                        )

            # 5-b. 폴백: 부모를 못 찾았으면 medical_data 하이브리드 검색 결과로 시도
            if not hospitals:
                hospital_records = await self._hybrid_medical_search(
                    query=search_query,
                    query_embedding=query_embedding,
                    top_k=max_hospitals * 3
                )
                if not hospital_records:
                    log_search_result(logger, "하이브리드 병원 RAG", 0)
                    return []
                hospitals = await self._process_and_filter_hospitals(
                    hospital_records,
                    medical_keywords,
                    max_hospitals,
                    original_query=user_query,
                    session_context=session_context,
                )

            # 6. 캐시 후보와 병합 리랭크(선택)
            # 사용자 명시 질환이 있고 세션과 정합성이 낮으면 캐시 병합을 생략
            explicit_diseases = [str(x) for x in (medical_keywords.get("diseases") or [])]
            can_merge_cache = True
            if session_context and explicit_diseases:
                sess_dx = str(session_context.get("diagnosis") or "")
                sess_sim = [str(s) for s in (session_context.get("similar_diseases") or [])]
                def _match(a: str, b: str) -> bool:
                    a_l = a.strip().lower(); b_l = b.strip().lower()
                    return a_l == b_l or (a_l and b_l and (a_l in b_l or b_l in a_l))
                aligned = any((sess_dx and _match(ed, sess_dx)) or any(_match(ed, s) for s in sess_sim) for ed in explicit_diseases)
                if not aligned:
                    can_merge_cache = False

            if cached_hospitals and can_merge_cache:
                try:
                    unique: Dict[Any, Dict[str, Any]] = {}
                    for h in list(cached_hospitals) + hospitals:
                        key = h.get("id") or h.get("name")
                        unique[key] = h
                    merged = list(unique.values())
                    # 일반 질의는 세션 정렬을 우선 적용, 그 외에는 LLM 리랭크(옵션)
                    if is_generic:
                        hospitals = self._rank_by_session_context(merged, session_context)[:max_hospitals]
                    elif RERANK_STRATEGY.lower() == "llm":
                        hospitals = (await self._llm_rerank(merged, user_query, session_context=session_context))[:max_hospitals]
                    else:
                        hospitals = merged[:max_hospitals]
                except Exception as e:
                    logger.warning(f"병합 리랭크 실패: {e}")

            if not hospitals:
                log_search_result(logger, "병원 검색", 0)
            return hospitals
            
        except Exception as e:
            logger.error(f"동적 병원 검색 실패: {e}")
            return []

    async def _extract_medical_keywords(self, user_query: str, session_context: Optional[Dict[str, Any]] = None) -> Dict[str, List[str]]:
        """사용자 질문에서 의료 키워드 추출"""
        
        try:
            ctx_text = ""
            if session_context:
                d = session_context.get("diagnosis") or ""
                rs = session_context.get("refined_symptoms") or ""
                sim = session_context.get("similar_diseases") or []
                sim_txt = ", ".join(sim) if isinstance(sim, list) else str(sim)
                ctx_text = (
                    "세션 진단: " + str(d) + "\n"
                    + "세션 증상: " + str(rs) + "\n"
                    + "세션 유사질환: " + str(sim_txt) + "\n"
                )

            system_prompt_base = """
            당신은 의료 키워드 추출 전문가입니다.
            사용자의 질문에서 질병명, 증상, 치료 관련 키워드를 추출하여 JSON으로 반환하세요.
            
            응답 형식:
            {
                "diseases": ["질병명1", "질병명2"],
                "symptoms": ["증상1", "증상2"], 
                "treatments": ["치료법1", "치료법2"],
                "specialties": ["전문과목1", "전문과목2"]
            }
            
            예시:
            - "표피낭종 치료하는 병원" → {"diseases": ["표피낭종"], "treatments": ["수술", "제거"], "specialties": ["피부과"]}
            - "여드름 심한데 좋은 병원" → {"diseases": ["여드름"], "symptoms": ["염증"], "specialties": ["피부과"]}
            """

            system_prompt = system_prompt_base
            if ctx_text:
                system_prompt += (
                    "\n세션 컨텍스트(없으면 무시):\n" + ctx_text +
                    "- 별도 질환 명시가 없으면 세션 진단을 기본 키워드로 포함하세요."
                )
            
            user_prompt = f"질문: {user_query}"
            
            response = await retry_openai(
                self.openai_client.chat.completions.create,
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
            )
            
            keywords_text = response.choices[0].message.content.strip()
            
            # JSON 파싱 (공용 유틸)
            keywords = parse_json_object(keywords_text)
            if keywords is not None:
                # 과도 추론 방지: 사용자 문장에 실제 등장하지 않는 질병/증상/치료 키워드는 제거
                uq = user_query.lower()
                def present_in_query(term: str) -> bool:
                    t = str(term).strip().lower()
                    return bool(t) and (t in uq)
                try:
                    diseases = [t for t in (keywords.get("diseases") or []) if present_in_query(t)]
                    symptoms = [t for t in (keywords.get("symptoms") or []) if present_in_query(t)]
                    treatments = [t for t in (keywords.get("treatments") or []) if present_in_query(t)]
                    # specialties는 기본값(피부과)을 유지
                    specialties = keywords.get("specialties") or ["피부과"]
                    return {
                        "diseases": diseases,
                        "symptoms": symptoms,
                        "treatments": treatments,
                        "specialties": specialties,
                    }
                except Exception:
                    return keywords
            
            # 파싱 실패 시 기본값
            return {"diseases": [], "symptoms": [], "treatments": [], "specialties": ["피부과"]}

        except Exception as e:
            logger.error(f"의료 키워드 추출 실패: {e}")
            return {"diseases": [], "symptoms": [], "treatments": [], "specialties": ["피부과"]}

    async def _enhance_hospital_query_with_context(
        self,
        user_query: str,
        keywords: Dict[str, List[str]],
        session_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[str]]:
        """병원 추천용 질환 키워드 보강 단계

        - 사용자 명시 질환이 있으면 그대로 사용 (최우선)
        - 없으면 세션 진단을 기본으로 사용
        - 옵션: DISEASES_AI_ENHANCE가 활성화되면, 세션 진단/유사질환을 고려해
          LLM이 제안하는 단일 질환 키워드를 채택(임계치 만족 시)
        """
        try:
            diseases = [str(x).strip() for x in (keywords.get("diseases") or []) if str(x).strip()]
            if diseases:
                # 사용자 명시 질환 우선
                return {**keywords, "diseases": diseases}

            # 세션 컨텍스트 기반
            diagnosis = ""
            similar = []
            refined_symptoms = ""
            if session_context:
                diagnosis = str(session_context.get("diagnosis") or "").strip()
                similar = [str(s).strip() for s in (session_context.get("similar_diseases") or []) if str(s).strip()]
                refined_symptoms = str(session_context.get("refined_symptoms") or "").strip()

            # 기본: 세션 진단만 사용
            base_choice = diagnosis

            # LLM 보강 시도 (선택)
            if DISEASES_AI_ENHANCE and (diagnosis or similar):
                try:
                    system_prompt = (
                        "너는 병원 추천 검색을 위한 질환 키워드 보강 도우미야.\n"
                        "규칙:\n"
                        "1) 사용자가 질환을 명시하면 그대로 둔다(여기서는 명시 안 됨).\n"
                        "2) 세션의 진단/유사질환 중 의미가 가장 맞는 하나를 선택하고, 새로 발명하지 않는다.\n"
                        "3) 확신이 낮으면 세션 진단을 그대로 사용한다(빈 문자열 금지).\n"
                        "4) 출력은 JSON만. 스키마: {\"disease\": str, \"confidence\": float, \"reason\": str}"
                    )
                    user_payload = (
                        f"원문 질문: {user_query}\n"
                        f"세션 진단: {diagnosis}\n"
                        f"세션 유사질환: {', '.join(similar)}\n"
                        f"세션 증상: {refined_symptoms}"
                    )
                    resp = await retry_openai(
                        self.openai_client.chat.completions.create,
                        model=MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_payload},
                        ],
                        temperature=0,
                    )
                    text = (resp.choices[0].message.content or "").strip()
                    data = parse_json_object(text)
                    if data:
                        cand = str(data.get("disease", "")).strip()
                        conf = float(data.get("confidence", 0.0))
                        if cand and conf >= DISEASES_AI_CONFIDENCE and len(cand) <= DISEASES_AI_MAX_LEN:
                            log_query_enhancement(logger, "병원 쿼리", base_choice, cand, conf)
                            base_choice = cand
                except Exception as e:
                    logger.debug(f"병원 질환 보강 LLM 실패: {e}")

            if base_choice:
                return {**keywords, "diseases": [base_choice]}
            else:
                return keywords
        except Exception as e:
            logger.warning(f"_enhance_hospital_query_with_context 실패: {e}")
            return keywords

    def _build_search_query(self, keywords: Dict[str, List[str]], original_query: str, session_context: Optional[Dict[str, Any]] = None) -> str:
        """검색 쿼리 생성: 질환명(진단)만 임베딩에 사용.

        - 사용자가 명시적으로 질환명을 언급한 경우: 해당 질환명만 사용
        - 그 외: 세션의 질환명만 사용 (요약/소견은 제외)
        - 폴백: 아무 것도 없으면 원문 사용
        """

        explicit_diseases: List[str] = [str(x).strip() for x in (keywords.get("diseases") or []) if str(x).strip()]
        if explicit_diseases:
            # 사용자 명시 질환으로만 검색
            return " ".join(sorted(set(explicit_diseases)))

        # 세션 기반: 질환명만 사용 (요약/소견 제외)
        parts: List[str] = []
        if session_context:
            sess_dx = str(session_context.get("diagnosis") or "").strip()
            if sess_dx:
                parts.append(sess_dx)

        # 폴백: 아무것도 없으면 원문이나 기본 키워드의 최소 조합
        if not parts:
            parts = explicit_diseases or [original_query]

        # 조합과 정리 (중복 제거)
        unique = []
        seen = set()
        for p in parts:
            if p and p not in seen:
                unique.append(p)
                seen.add(p)
        return " ".join(unique)

    def _extract_unique_parent_ids(self, children_results: List[Dict], max_count: int) -> List[str]:
        """자식 검색 결과에서 고유한 parent_id 추출"""
        
        seen_ids = set()
        parent_ids = []
        
        # 점수가 높은 순서로 정렬되어 있다고 가정
        for result in children_results:
            parent_id = result.get("parent_id")
            if parent_id and parent_id not in seen_ids:
                parent_ids.append(parent_id)
                seen_ids.add(parent_id)
                
                if len(parent_ids) >= max_count:
                    break
        
        return parent_ids

    async def _process_and_filter_hospitals(
        self, 
        hospital_records: List[Dict], 
        keywords: Dict[str, List[str]], 
        max_count: int,
        original_query: Optional[str] = None,
        session_context: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """병원 레코드를 처리하고 관련성에 따라 필터링"""
        
        processed_hospitals = []
        
        for record in hospital_records:
            try:
                hospital_id = record.get("id")
                payload = record.get("payload", {})
                
                # 기본 병원 정보 추출
                hospital_info = {
                    "id": hospital_id,
                    "name": payload.get("name", ""),
                    "phone": self._extract_phone(payload),
                    "address": payload.get("region", ""),
                    "hours": payload.get("operating_hours", "진료시간 문의 바랍니다"),
                    "specialties": payload.get("specialties", []),
                    "description": payload.get("description", ""),
                    "relevance_score": self._calculate_relevance(payload, keywords)
                }
                
                # 필수 정보가 있는 병원만 포함
                if hospital_info["name"]:
                    processed_hospitals.append(hospital_info)
                    
            except Exception as e:
                logger.warning(f"병원 정보 처리 실패: {e}")
                continue
        
        # 품질 필터링: 관련성 점수가 너무 낮은 병원 제거
        quality_threshold = 1.0  # 최소 관련성 점수
        high_quality_hospitals = [h for h in processed_hospitals if h["relevance_score"] >= quality_threshold]
        
        # 고품질 병원이 충분하면 그것만 사용 (정확성 우선)
        if len(high_quality_hospitals) >= 2:
            processed_hospitals = high_quality_hospitals
            log_quality_filtering(logger, "병원 검색", len(high_quality_hospitals), len(processed_hospitals), quality_threshold)
        elif high_quality_hospitals:
            # 고품질과 일반 병원 혼합 (최소 개수 보장)
            remaining_count = max_count - len(high_quality_hospitals)
            lower_quality = [h for h in processed_hospitals if h["relevance_score"] < quality_threshold][:remaining_count]
            processed_hospitals = high_quality_hospitals + lower_quality
            total_before_filter = len(high_quality_hospitals) + len([h for h in processed_hospitals if h["relevance_score"] < quality_threshold])
            log_quality_filtering(logger, "병원 검색", len(processed_hospitals), total_before_filter, quality_threshold)
        
        # 관련성 점수로 정렬 (1차)
        processed_hospitals.sort(key=lambda x: x["relevance_score"], reverse=True)

        # LLM 리랭크 (옵션)
        try:
            if RERANK_STRATEGY.lower() == "llm" and processed_hospitals and original_query:
                # 상위 K개만 리랭크 대상으로 선별
                k = max(max_count, RERANK_TOP_K)
                candidates = processed_hospitals[:k]
                reranked = await self._llm_rerank(candidates, original_query, session_context=session_context)
                # 리랭크 결과에서 상위 max_count만 선택
                return reranked[:max_count]
        except Exception as e:
            logger.warning(f"리랭크 실패, 1차 결과 사용: {e}")

        # 적응형 개수 반환: 품질 기반 (폴백)
        excellent_hospitals = [h for h in processed_hospitals if h["relevance_score"] >= 3.0]  # 매우 높은 점수
        good_hospitals = [h for h in processed_hospitals if 1.5 <= h["relevance_score"] < 3.0]  # 좋은 점수
        
        # 1. 우수한 병원이 있으면 2-3개만 반환 (정확성 우선)
        if excellent_hospitals:
            final_count = min(3, len(excellent_hospitals))
            final_hospitals = excellent_hospitals[:final_count]
            log_adaptive_return(logger, "병원 검색", final_count, "우수", "score≥3.0")
            return final_hospitals
        # 2. 좋은 병원들로 구성
        elif good_hospitals:
            final_count = min(max_count, len(good_hospitals))
            final_hospitals = good_hospitals[:final_count]
            log_adaptive_return(logger, "병원 검색", final_count, "양질", "1.5≤score<3.0")
            return final_hospitals
        # 3. 전체 결과에서 상위 병원들
        else:
            final_hospitals = processed_hospitals[:max_count]
            log_adaptive_return(logger, "병원 검색", len(final_hospitals), "일반", "전체 상위")
            return final_hospitals

    def _extract_phone(self, payload: Dict) -> str:
        """payload에서 전화번호 추출"""
        
        contacts = payload.get("contacts", {})
        if isinstance(contacts, dict):
            return contacts.get("phone", "")
        elif isinstance(contacts, str):
            return contacts
        return ""

    def _calculate_relevance(self, payload: Dict, keywords: Dict[str, List[str]]) -> float:
        """병원과 키워드의 관련성 점수 계산 - 전문성 가중치 적용"""
        
        score = 0.0
        
        # 병원명과 설명 텍스트
        name = payload.get('name', '').lower()
        description = payload.get('description', '').lower()
        
        # 전문 분야
        specialties = payload.get("specialties", [])
        if isinstance(specialties, list):
            specialties_text = " ".join(specialties).lower()
        else:
            specialties_text = str(specialties).lower()
        
        searchable_text = f"{name} {description} {specialties_text}"
        
        # 키워드별 점수 계산 (기본)
        disease_matches = 0
        specialty_matches = 0
        
        for category, terms in keywords.items():
            for term in terms:
                term_lower = term.lower()
                if term_lower in searchable_text:
                    if category == "diseases":
                        score += 3.0  # 질병명 매치 높은 점수
                        disease_matches += 1
                        
                        # 병원명에 질환명이 포함된 경우 추가 가중치
                        if term_lower in name:
                            score += 2.0  # 전문병원 가중치
                    elif category == "specialties":
                        score += 2.0  # 전문과목 매치
                        specialty_matches += 1
                        
                        # 전문과목이 특화된 경우 추가 점수
                        if term_lower in specialties_text:
                            score += 1.5  # 전문성 가중치
                    elif category == "symptoms":
                        score += 1.5  # 증상 매치
                    elif category == "treatments":
                        score += 1.0  # 치료법 매치
        
        # 전문성 보너스 점수
        # 1. 다수의 관련 질환을 다루는 병원
        if disease_matches >= 2:
            score += 1.0  # 종합적 전문성
        
        # 2. 전문과목이 명확한 병원
        if specialty_matches >= 1:
            score += 0.5  # 전문과목 명시
        
        # 3. 피부과 관련 특화 병원 (피부과 키워드)
        skin_keywords = ['피부과', '피부', 'dermatology', '성형외과', '미용']
        for keyword in skin_keywords:
            if keyword in searchable_text:
                score += 1.0  # 피부과 전문성
                break
        
        return score

    # ------------------ Session-context scoring (deterministic) ------------------
    def _rank_by_session_context(
        self,
        hospitals: List[Dict[str, Any]],
        session_context: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """세션 진단/증상/유사질환과의 정합성을 기준으로 결정론적 정렬."""
        if not session_context:
            return hospitals

        def text_of(h: Dict[str, Any]) -> str:
            name = str(h.get("name", ""))
            desc = str(h.get("description", ""))
            specs = h.get("specialties", [])
            if isinstance(specs, list):
                specs_txt = " ".join([str(s) for s in specs])
            else:
                specs_txt = str(specs)
            return (name + " " + specs_txt + " " + desc).lower()

        dx = str(session_context.get("diagnosis", "")).strip().lower()
        sim_list = [str(s).strip().lower() for s in (session_context.get("similar_diseases") or [])]
        rs = str(session_context.get("refined_symptoms", "")).strip().lower()

        def score(h: Dict[str, Any]) -> float:
            t = text_of(h)
            s = 0.0
            if dx and dx in t:
                s += 3.0
            for sim in sim_list:
                if sim and sim in t:
                    s += 1.2
            # 증상 키워드(띄어쓰기 분할) 간단 가산
            if rs:
                for tok in [w for w in rs.split() if len(w) >= 2]:
                    if tok.lower() in t:
                        s += 0.3
            return s

        for h in hospitals:
            h["_session_score"] = score(h)
        hospitals.sort(key=lambda x: x.get("_session_score", 0.0), reverse=True)
        return hospitals

    async def _llm_rerank(
        self,
        hospitals: List[Dict[str, Any]],
        original_query: str,
        session_context: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """LLM을 사용하여 후보 병원을 재점수화/정렬합니다.

        결합 점수 = (1 - w) * base_norm + w * llm_score
        - base_norm: 기존 관련성 점수 min-max 정규화
        - llm_score: 0.0~1.0 범위, 모델이 산출
        """
        try:
            # 요약 텍스트 구성 (토큰 절약을 위해 요약)
            def summarize(h: Dict[str, Any]) -> str:
                name = h.get("name", "")
                specs = h.get("specialties", [])
                if isinstance(specs, list):
                    specs_txt = ", ".join(specs)
                else:
                    specs_txt = str(specs)
                desc = str(h.get("description", ""))[:240]
                addr = str(h.get("address", ""))[:120]
                return f"이름: {name}\n전문분야: {specs_txt}\n주소: {addr}\n설명: {desc}"

            items = [summarize(h) for h in hospitals]

            # 세션 컨텍스트 요약(있을 때만)
            ctx_summary = ""
            if session_context:
                d = session_context.get("diagnosis") or ""
                rs = session_context.get("refined_symptoms") or ""
                sim = session_context.get("similar_diseases") or []
                sim_txt = ", ".join(sim) if isinstance(sim, list) else str(sim)
                ctx_summary = (
                    "세션 진단: " + str(d) + "\n"
                    + "세션 증상: " + str(rs) + "\n"
                    + "세션 유사질환: " + str(sim_txt)
                )

            system_prompt = (
                "당신은 의료 검색 결과 리랭커입니다. 제공된 병원 후보만 평가하세요. "
                "사용자의 질의와 세션 컨텍스트(있으면)를 고려해 각 항목의 관련성을 0.0~1.0 점수로만 반환하세요. "
                "출력은 JSON 숫자 배열 하나로만 합니다."
            )
            user_parts = [f"사용자 질의: {original_query}"]
            if ctx_summary:
                user_parts.append("세션 컨텍스트:\n" + ctx_summary + "\n- 사용자가 별도 질환을 명시하지 않으면 세션 진단을 기본 기준으로 고려하세요.")
            user_parts.append(
                "병원 후보 목록:\n" + "\n\n".join([f"[{i+1}]\n{txt}" for i, txt in enumerate(items)])
            )
            user_parts.append("다음 형식으로만 답하세요(설명 금지):\n[0.83, 0.65, 0.10, ...] (항목 수와 동일)")
            user_prompt = "\n\n".join(user_parts)

            resp = await retry_openai(
                self.openai_client.chat.completions.create,
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=256,
            )

            content = (resp.choices[0].message.content or "").strip()

            # JSON 배열 파싱 (공용 유틸)
            scores_arr = parse_json_array(content)
            scores = []
            if scores_arr is not None:
                try:
                    scores = [float(x) for x in scores_arr][: len(hospitals)]
                except Exception:
                    scores = []

            # 길이 보정/폴백
            if not scores or len(scores) != len(hospitals):
                scores = [0.5] * len(hospitals)

            # 기존 점수 정규화
            base_scores = [float(h.get("relevance_score", 0.0)) for h in hospitals]
            mn, mx = min(base_scores), max(base_scores)
            if mx > mn:
                base_norm = [(s - mn) / (mx - mn) for s in base_scores]
            else:
                base_norm = [0.5] * len(base_scores)

            w = max(0.0, min(1.0, RERANK_WEIGHT))
            combined = [((1.0 - w) * b + w * l) for b, l in zip(base_norm, scores)]

            # 점수 주입 후 정렬
            for h, c, l in zip(hospitals, combined, scores):
                h["_combined_score"] = c
                h["_llm_score"] = l

            hospitals.sort(key=lambda x: x.get("_combined_score", 0.0), reverse=True)

            # 내부 점수 키는 필요 시 유지하되, 외부로는 영향 없음
            return hospitals

        except Exception as e:
            logger.warning(f"LLM 리랭크 중 오류: {e}")
            return hospitals

    async def generate_natural_response(
        self, 
        hospitals: List[Dict[str, Any]], 
        original_query: str
    ) -> str:
        """검색 결과를 자연스러운 응답으로 변환"""
        
        try:
            if not hospitals:
                return "죄송하지만 해당 조건에 맞는 병원을 찾지 못했습니다. 다른 키워드로 다시 검색해보시겠어요?"
            
            # 병원 정보를 텍스트로 구성
            hospital_info_text = ""
            for i, hospital in enumerate(hospitals, 1):
                info_parts = [f"{i}. {hospital['name']}"]
                
                if hospital.get('phone'):
                    info_parts.append(f"   📞 전화: {hospital['phone']}")
                if hospital.get('address'):
                    info_parts.append(f"   📍 주소: {hospital['address']}")
                if hospital.get('hours'):
                    info_parts.append(f"   🕒 진료시간: {hospital['hours']}")
                if hospital.get('specialties'):
                    specialties = hospital['specialties']
                    if isinstance(specialties, list):
                        specialties = ', '.join(specialties)
                    info_parts.append(f"   👨‍⚕️ 전문분야: {specialties}")
                
                hospital_info_text += "\n".join(info_parts) + "\n\n"
            
            # LLM으로 자연스러운 응답 생성
            system_prompt = """
            당신은 친절하고 전문적인 의료 정보 안내 도우미입니다.
            사용자의 질문에 맞는 병원 정보를 가독성 좋은 Markdown으로만 제공합니다.

            출력 형식 지침(엄수):
            - 제목: "추천 병원"
            - 본문: 번호 매긴 목록으로 각 항목은 한 줄로 요약합니다.
              예) 1. 병원이름 — 전문분야 | 📞 전화 | 📍 주소 | 🕒 진료시간
            - 항목 값이 없으면 "문의 바랍니다"로 표기합니다.
            - 제공된 병원 목록만 사용하세요. 새로운 병원명/정보를 만들지 마세요.
            - 불필요한 서론·장황한 설명·과도한 이모지 금지(필요 시 📞, 📍, 🕒 정도만 허용).
            - 마지막에 "다음 단계" 섹션을 추가해 간단한 안내(예: 예약/문의, 증상 악화 시 전문의 상담 권장)를 1~2문장으로 제시합니다.
            """
            
            user_prompt = f"""
            사용자 질문: {original_query}
            
            찾은 병원 정보:
            {hospital_info_text}
            
            위 정보를 바탕으로 사용자 질문에 적합한 자연스러운 응답을 생성해주세요.
            """
            
            response = await retry_openai(
                self.openai_client.chat.completions.create,
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=800,
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"자연어 응답 생성 실패: {e}")
            # 폴백: 간단한 구조화된 응답
            return self._generate_fallback_response(hospitals, original_query)

    def _generate_fallback_response(self, hospitals: List[Dict[str, Any]], query: str) -> str:
        """LLM 응답 실패 시 폴백 응답"""
        
        if len(hospitals) == 1:
            response = f"요청하신 조건에 맞는 병원을 찾았습니다:\n\n"
        else:
            response = f"요청하신 조건에 맞는 병원 {len(hospitals)}곳을 찾았습니다:\n\n"
        
        for i, hospital in enumerate(hospitals, 1):
            response += f"{i}. {hospital['name']}\n"
            if hospital.get('phone'):
                response += f"   📞 전화: {hospital['phone']}\n"
            if hospital.get('address'):
                response += f"   📍 주소: {hospital['address']}\n"
            response += "\n"
        
        response += "더 자세한 정보가 필요하시면 직접 문의해보시기 바랍니다."
        return response

    async def _ensure_bm25_initialized(self):
        """BM25 인덱스 초기화 (병원 데이터용)"""
        if self.bm25_index is not None:
            return

        # 캐시 파일 확인
        if os.path.exists(self.bm25_cache_file):
            try:
                with open(self.bm25_cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    self.bm25_index = cached_data['bm25_index']
                    self.hospital_docs = cached_data['hospital_docs']
                logger.info("병원 BM25 인덱스 캐시 로드 성공")
                return
            except Exception as e:
                logger.warning(f"BM25 캐시 로드 실패: {e}")

        # 캐시가 없으면 새로 구축
        await self._build_bm25_index()

    async def _build_bm25_index(self):
        """병원 데이터로 BM25 인덱스 구축"""
        try:
            logger.info("병원 BM25 인덱스 구축 시작...")
            
            # Qdrant에서 모든 병원 데이터 가져오기
            all_hospitals = await self.qdrant_manager.get_all_medical_data()
            
            if not all_hospitals:
                logger.warning("병원 데이터 없음 - BM25 인덱스 구축 불가")
                return

            # 텍스트 문서 준비 (병원명, 주소, 진료과목 등)
            tokenized_docs = []
            self.hospital_docs = []
            
            for hospital in all_hospitals:
                # 병원 검색에 중요한 텍스트 필드 결합
                text_fields = []
                
                if hospital.get('name'):
                    text_fields.append(hospital['name'])
                if hospital.get('address'):
                    text_fields.append(hospital['address'])
                if hospital.get('specialties'):
                    if isinstance(hospital['specialties'], list):
                        text_fields.extend(hospital['specialties'])
                    else:
                        text_fields.append(str(hospital['specialties']))
                        
                # 텍스트 결합 및 토큰화
                full_text = " ".join(text_fields)
                tokens = full_text.split()  # 간단한 공백 기반 토큰화
                
                tokenized_docs.append(tokens)
                self.hospital_docs.append(hospital)

            # BM25 인덱스 생성
            self.bm25_index = BM25Okapi(tokenized_docs)
            
            # 캐시 저장
            os.makedirs(os.path.dirname(self.bm25_cache_file), exist_ok=True)
            with open(self.bm25_cache_file, 'wb') as f:
                pickle.dump({
                    'bm25_index': self.bm25_index,
                    'hospital_docs': self.hospital_docs
                }, f)
            
            logger.info(f"병원 BM25 인덱스 구축 완료: {len(self.hospital_docs)}개 병원")
            
        except Exception as e:
            logger.error(f"BM25 인덱스 구축 실패: {e}")

    def _bm25_search(self, query: str, top_k: int = 10) -> List[Dict]:
        """BM25 검색 수행"""
        if self.bm25_index is None or not self.hospital_docs:
            return []
            
        query_tokens = query.split()
        scores = self.bm25_index.get_scores(query_tokens)
        
        # 점수와 인덱스를 함께 정렬
        scored_docs = [(score, idx) for idx, score in enumerate(scores)]
        scored_docs.sort(reverse=True, key=lambda x: x[0])
        
        # 상위 결과 반환
        results = []
        for score, idx in scored_docs[:top_k]:
            if score > 0:  # 점수가 0보다 큰 경우만
                hospital = self.hospital_docs[idx].copy()
                hospital['bm25_score'] = score
                results.append(hospital)
        
        return results

    async def _hybrid_children_search(self, query: str, query_embedding: List[float], top_k: int, score_threshold: float) -> List[Dict]:
        """자식 레코드에 대한 하이브리드 검색 (벡터 + BM25)"""
        try:
            # BM25 인덱스 초기화
            await self._ensure_bm25_initialized()
            
            # 1. 벡터 검색 (기존 방식)
            vector_results = await self.qdrant_manager.search_children_in_medical_by_embedding(
                query_vector=query_embedding,
                top_k=top_k,
                score_threshold=score_threshold
            )
            
            # 2. BM25 검색
            bm25_results = self._bm25_search(query, top_k=top_k)
            
            # 3. 결과 융합
            return self._fuse_search_results(vector_results, bm25_results, top_k)
            
        except Exception as e:
            logger.error(f"하이브리드 자식 검색 실패: {e}")
            # 폴백: 기존 벡터 검색만 사용
            return await self.qdrant_manager.search_children_in_medical_by_embedding(
                query_vector=query_embedding,
                top_k=top_k,
                score_threshold=score_threshold
            )
    
    async def _hybrid_medical_search(self, query: str, query_embedding: List[float], top_k: int) -> List[Dict]:
        """의료 데이터에 대한 하이브리드 검색 (벡터 + BM25)"""
        try:
            # BM25 인덱스 초기화  
            await self._ensure_bm25_initialized()
            
            # 1. 벡터 검색 (기존 방식)
            vector_results = await self.qdrant_manager.search_medical_by_embedding(
                query_vector=query_embedding,
                top_k=top_k
            )
            
            # 2. BM25 검색
            bm25_results = self._bm25_search(query, top_k=top_k)
            
            # 3. 결과 융합
            return self._fuse_search_results(vector_results, bm25_results, top_k)
            
        except Exception as e:
            logger.error(f"하이브리드 의료 검색 실패: {e}")
            # 폴백: 기존 벡터 검색만 사용
            return await self.qdrant_manager.search_medical_by_embedding(
                query_vector=query_embedding,
                top_k=top_k
            )
    
    def _fuse_search_results(self, vector_results: List[Dict], bm25_results: List[Dict], top_k: int) -> List[Dict]:
        """벡터 검색과 BM25 검색 결과를 융합"""
        combined_results = {}
        
        # 벡터 결과 추가
        for i, result in enumerate(vector_results):
            result_id = result.get('id', str(i))
            combined_results[result_id] = {
                'data': result,
                'vector_score': result.get('score', 0),
                'bm25_score': 0,
                'vector_rank': i
            }
        
        # BM25 결과 추가/업데이트
        for i, result in enumerate(bm25_results):
            result_id = result.get('id', f"bm25_{i}")
            if result_id in combined_results:
                combined_results[result_id]['bm25_score'] = result.get('bm25_score', 0)
                combined_results[result_id]['bm25_rank'] = i
            else:
                combined_results[result_id] = {
                    'data': result,
                    'vector_score': 0,
                    'bm25_score': result.get('bm25_score', 0),
                    'bm25_rank': i
                }
        
        # 하이브리드 점수 계산 및 정렬
        final_results = []
        for result_id, data in combined_results.items():
            # 점수 정규화
            vector_norm = data['vector_score'] if data['vector_score'] > 0 else 0
            bm25_norm = min(data['bm25_score'] / 10, 1.0) if data['bm25_score'] > 0 else 0
            
            # 하이브리드 점수 (벡터 70% + BM25 30%)
            hybrid_score = (vector_norm * 0.7) + (bm25_norm * 0.3)
            
            result_data = data['data'].copy()
            result_data['hybrid_score'] = hybrid_score
            final_results.append(result_data)
        
        # 하이브리드 점수로 정렬
        final_results.sort(key=lambda x: x.get('hybrid_score', 0), reverse=True)
        
        logger.info(f"결과 융합 완료: 벡터={len(vector_results)}, BM25={len(bm25_results)}, 융합={len(final_results)}")
        
        return final_results[:top_k]

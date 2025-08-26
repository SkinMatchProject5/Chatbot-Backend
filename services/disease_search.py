"""
질환 정보 검색 시스템 - diseases_wiki_v1 컬렉션 사용
노트북 패턴 기반 LangChain RAG 구현
"""

import asyncio
from typing import Dict, List, Optional, Any
import logging
import re
import time
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from openai import OpenAI

from app.core.config import settings
from utils.text import parse_json_object, parse_json_array
from utils.logging import log_search_result, log_query_enhancement
from utils.retry import retry_openai

logger = logging.getLogger(__name__)

# 공용 상수: LLM 응답에서 "DB 없음"을 나타내는 문구
NO_DATA_MARKERS = [
    "해당 정보는 데이터베이스에 없습니다",
    "데이터베이스에 없습니다",
]

class DiseaseSearchService:
    """질환 정보 검색 서비스 - 노트북 패턴 기반"""
    
    def __init__(self):
        # OpenAI 클라이언트 (분석용)
        self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        
        # Qdrant 클라이언트
        self.qdrant_client = QdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY
        )
        self.collection_name = settings.DISEASES_COLLECTION
        
        # LangChain 구성 요소 초기화 (설정 기반)
        self.embeddings = OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY
        )
        
        self.vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
            content_payload_key="page_content",  # 내용 필드
            metadata_payload_key="metadata",    # 메타데이터 필드
        )
        
        # MMR 검색기 설정 (다양성 향상) - 설정 기반 파라미터
        self.retriever = self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": settings.DISEASES_RETRIEVER_K,
                "lambda_mult": settings.DISEASES_MMR_LAMBDA,
            },
        )
        
        # 노트북과 동일한 프롬프트 설정
        self.prompt = PromptTemplate.from_template(
            """너는 보조 의료 정보 챗봇이야. 아래 컨텍스트를 바탕으로 사용자의 질문에 한국어로 답하되:
- 주어진 Context 안에서만 답한다.
- Context에 없는 내용은 절대 추가하지 않는다.
- Context가 비었으면 "해당 정보는 데이터베이스에 없습니다"라고 답한다.
- Context가 일부만 관련되면 관련된 부분만 사용하고, 모르는 부분은 모른다고 명시한다.
- 가능한 한 상세하고 완전한 정보를 제공한다 (요약하지 말 것).
- 답변 마지막에 관련된 출처 정보가 Context에 있으면 반드시 포함한다.
- Context의 [출처: 제목 - URL] 형태 정보를 찾아서 마크다운 링크로 변환한다: [출처: 제목](URL)
- URL이 없는 출처는 [출처: 제목] 형태로 표시한다.
- 과도한 확정 표현은 피한다(예: "~이다" 대신 "~일 수 있습니다").

#Context:
{context}

#Question:
{question}

#Answer:"""
        )
        
        self.llm = ChatOpenAI(
            model=settings.MODEL,
            temperature=0,
            openai_api_key=settings.OPENAI_API_KEY
        )
        
        # RAG 체인 제거 (직접 호출 방식 사용)

    def _has_user_named_disease(self, text: str) -> bool:
        """사용자 쿼리에 질환명이 명시되었는지 보수적으로 판별.

        - 세션과 무관하게, 사용자가 특정 질환 단어를 언급하면 true.
        - 과도한 매칭을 피하기 위해 고빈도 피부과 질환/표현 위주 화이트리스트 + 정규식 사용.
        - 이 신호가 있으면 세션의 진단/유사질환 주입을 중단하고, 추가 질환(동의어) 삽입도 중단한다.
        """
        try:
            q = (text or "").strip()
            if not q:
                return False

            # 외부 설정 기반 명시 질환어 (하드코딩 회피, 콤마 구분)
            cfg_terms = [t.strip() for t in settings.DISEASE_EXPLICIT_TERMS.split(",") if t.strip()]
            if cfg_terms and any(term and term in q for term in cfg_terms):
                return True

            # 일반적 질환형 패턴 (예: ~염, ~암, ~종, ~낭종 등)
            disease_like = re.search(r"[가-힣]{2,}(증후군|질환|피부염|낭종|종양|각화증|염|증|암|종|병)", q)
            if disease_like:
                return True

            return False
        except Exception:
            return False

    async def analyze_disease_query(self, user_query: str, session_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        사용자 질문이 질환 관련 질문인지 분석
        """
        try:
            # 세션 컨텍스트가 있으면 진단 정보를 활용
            session_context_info = ""
            if session_context:
                diagnosis = session_context.get("diagnosis", "")
                similar_diseases = session_context.get("similar_diseases", [])
                refined_symptoms = session_context.get("refined_symptoms", "")
                
                if diagnosis or similar_diseases or refined_symptoms:
                    session_context_info = f"""
                    
                    현재 세션 컨텍스트:
                    - 진단: {diagnosis}
                    - 유사질환: {', '.join(similar_diseases) if similar_diseases else '없음'}
                    - 증상: {refined_symptoms or '없음'}
                    
                    세션 컨텍스트 활용 규칙:
                    1. 사용자가 구체적인 질병명을 언급하지 않고 일반적인 질문(특징, 증상, 치료법, 원인 등)을 할 경우, 세션의 진단 정보와 관련된 질환 정보 질문으로 판단하세요.
                    2. 사용자가 "특징", "증상", "치료법", "원인", "뭐야", "어떻게" 등의 질문을 하면 세션 진단과 연관된 질환 정보 질문일 가능성이 높습니다.
                    3. 병원/의원 찾기나 위치 관련 명시적 요청이 아닌 한, 의학적 정보 요청으로 우선 판단하세요.
                    """

            system_prompt = f"""
            당신은 의료 상담 질의 분석 전문가입니다.
            사용자의 질문을 분석하여 질환/질병 정보 질문인지 판단하고 다음 JSON 형태로 응답하세요:

            {{
                "is_disease_query": true/false,
                "confidence": 0.0-1.0,
                "disease_keywords": ["키워드1", "키워드2"],
                "query_type": "disease_info|symptom_info|treatment_info|general_question",
                "uses_session_context": true/false,
                "reasoning": "판단 근거"
            }}

            질환 정보 질문 우선 판단 기준:
            1. 질병/질환에 대한 설명, 정의, 특징 요청
            2. 증상, 원인, 진행 과정에 대한 궁금증
            3. 치료 방법, 치료 과정, 예후에 대한 정보 요청
            4. 의학적 용어나 현상에 대한 설명 요구
            5. 세션에 진단 정보가 있고 일반적인 의학적 질문을 하는 경우

            병원 검색과 구분하는 핵심:
            - 질환 정보: "이 병의 특징은?", "치료는 어떻게 하나요?", "증상이 뭐예요?"
            - 병원 검색: "어느 병원에 가야 해요?", "근처 병원 찾아주세요", "추천 병원 알려주세요"

            판단 우선순위:
            1. 명확한 의학 정보 요청 → is_disease_query: true, confidence: 0.8-0.95
            2. 세션 컨텍스트 활용 가능한 일반 질문 → is_disease_query: true, confidence: 0.7-0.85
            3. 애매한 경우 → 세션 컨텍스트가 있으면 질환 정보로 우선 판단
            {session_context_info}
            """
            
            user_prompt = f"질문: {user_query}"
            
            # 재시도 래퍼를 사용한 OpenAI API 호출
            response = await retry_openai(
                self.openai_client.chat.completions.create,
                model=settings.MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
            )
            
            analysis_text = response.choices[0].message.content.strip()
            
            # JSON 파싱 (공용 유틸 사용)
            parsed = parse_json_object(analysis_text)
            if parsed is not None:
                return parsed
            
            # 파싱 실패 시 기본값
            return {
                "is_disease_query": False,
                "confidence": 0.3,
                "disease_keywords": [],
                "query_type": "general_question",
                "reasoning": "파싱 실패"
            }
            
        except Exception as e:
            logger.error(f"질환 질의 분석 실패: {e}")
            return {
                "is_disease_query": False,
                "confidence": 0.0,
                "disease_keywords": [],
                "query_type": "general_question",
                "reasoning": f"분석 오류: {e}"
            }

    async def search_disease_info(
        self, 
        user_query: str,
        max_results: int = 6,
        session_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        질병 정보 RAG 검색 - 노트북 패턴 사용
        """
        try:
            start_ts = time.monotonic()
            # 세션 컨텍스트 활용한 검색 쿼리 개선
            enhanced_query = await self._enhance_query_with_context(user_query, session_context)
            # 어색한 어순(예: "특징 악성흑색종")을 안정적으로 정정
            normalized_query = self._normalize_query_order(enhanced_query)
            if normalized_query != enhanced_query:
                logger.info(f"쿼리 어순 보정: '{enhanced_query}' → '{normalized_query}'")
            enhanced_query = normalized_query
            
            # 동의어/일상어 간단 보강 적용(안전)
            enhanced_query = self._apply_query_synonyms(enhanced_query)

            # 한 번만 검색 수행 (중복 제거로 50% 성능 향상)
            retrieved_docs = await asyncio.to_thread(self.retriever.invoke, enhanced_query)

            # 리랭크(옵션): 설정에서 RERANK_STRATEGY=llm 인 경우 상위 K개를 LLM으로 재정렬
            try:
                if settings.RERANK_STRATEGY.lower() == "llm" and retrieved_docs:
                    top_k = max_results if settings.RERANK_TOP_K <= 0 else min(len(retrieved_docs), settings.RERANK_TOP_K)
                    candidates = list(retrieved_docs[:top_k])
                    reranked = await self._llm_rerank_docs(candidates, enhanced_query, session_context=session_context)
                    # 리랭크 결과 + 나머지를 이어붙여 최종 순서 구성
                    if reranked:
                        tail = [d for d in retrieved_docs if d not in candidates]
                        retrieved_docs = reranked + tail
            except Exception as rerr:
                logger.warning(f"질환 RAG 리랭크 실패, 원 순서 사용: {rerr}")
            
            # doc_url 메타데이터 배치 조회 (성능 최적화: 6번 호출 → 1번 호출)
            doc_ids = [doc.metadata.get('_id') for doc in retrieved_docs if doc.metadata.get('_id')]
            if doc_ids:
                try:
                    # 모든 문서 ID를 한 번에 배치 조회
                    points = self.qdrant_client.retrieve(
                        collection_name=self.collection_name,
                        ids=doc_ids,
                        with_payload=True
                    )
                    
                    # ID별로 doc_url 매핑 생성
                    doc_url_map = {}
                    for point in points:
                        if point and point.payload:
                            doc_url = point.payload.get('metadata.doc_url', '')
                            if doc_url:
                                doc_url_map[point.id] = doc_url
                    
                    # 각 문서에 doc_url 추가
                    for doc in retrieved_docs:
                        doc_id = doc.metadata.get('_id')
                        if doc_id in doc_url_map:
                            doc.metadata['doc_url'] = doc_url_map[doc_id]
                            
                except Exception as e:
                    logger.warning(f"Failed to batch fetch doc_urls: {e}")
            
            
            # Context 구성 (내용 + 메타데이터)
            context_parts = []
            for i, doc in enumerate(retrieved_docs):
                doc_title = doc.metadata.get("doc_title", "")
                doc_url = doc.metadata.get("doc_url", "")
                
                # 디버깅: 메타데이터 로깅
                logger.info(f"Doc {i}: title='{doc_title}', url='{doc_url}'")
                
                # 출처 정보 생성 (최적화된 방식)
                if doc_title:
                    source_info = f"[출처: {doc_title}"
                    if doc_url:
                        source_info += f" - {doc_url}"
                    source_info += "]"
                    context_parts.append(f"{doc.page_content}\n{source_info}")
                else:
                    context_parts.append(doc.page_content)
            
            context = "\n\n".join(context_parts)
            
            # LLM 답변 생성 (검색된 문서 직접 활용)
            formatted_prompt = self.prompt.format(context=context, question=enhanced_query)
            # 컨텍스트가 비어있지 않으면 'DB없음' 문구 금지 규칙을 명시적으로 추가
            if retrieved_docs:
                formatted_prompt = (
                    formatted_prompt
                    + "\n\n[규칙 강화] 위 Context가 비어있지 않으므로 '데이터베이스에 없습니다' 또는 유사 표현을 사용하지 마세요."
                )
            response_text = await asyncio.to_thread(
                lambda: self.llm.invoke(formatted_prompt).content
            )

            # 가드: 문서가 존재하는데도 모델이 "DB없음" 문구를 출력하는 경우 재생성
            if any(marker in (response_text or "") for marker in NO_DATA_MARKERS) and retrieved_docs:
                try:
                    logger.info("질환 RAG: 문서 존재 + 'DB없음' 문구 감지 → 답변 재생성 시도")
                    repair_prompt = (
                        "아래 컨텍스트를 바탕으로 질문에 한국어로 답하세요.\n"
                        "- 반드시 컨텍스트 안의 정보로만 답합니다.\n"
                        "- '데이터베이스에 없습니다'와 같은 문구는 사용하지 않습니다.\n"
                        "- 관련 정보가 일부만 있어도, 가능한 범위에서 간결하고 정확하게 정리합니다.\n"
                        "- 답변 마지막에 [출처: 제목](URL) 형식으로 출처를 포함합니다.\n\n"
                        f"#Context:\n{context}\n\n"
                        f"#Question:\n{enhanced_query}\n\n"
                        "#Answer:"
                    )
                    response_text = await asyncio.to_thread(
                        lambda: self.llm.invoke(repair_prompt).content
                    )
                except Exception as regen_err:
                    logger.warning(f"질환 RAG: 재생성 실패, 원문 유지: {regen_err}")
            
            # 결과 생성 최적화 (list comprehension 사용)
            results = [
                {
                    "content": doc.page_content,
                    "metadata": {
                        "doc_id": doc.metadata.get("doc_id", ""),
                        "doc_title": doc.metadata.get("doc_title", ""),
                        "page": doc.metadata.get("page", ""),
                        "source_path": doc.metadata.get("source_path", ""),
                        "chunk_index": doc.metadata.get("chunk_index", 0),
                        "doc_url": doc.metadata.get("doc_url", "")
                    }
                }
                for doc in retrieved_docs
            ]

            # DB 미존재 체크 및 결과 카운트
            if any(marker in (response_text or "") for marker in NO_DATA_MARKERS):
                # 컨텍스트가 비어 있을 때만 0건 처리. 문서가 있으면 결과는 유지하고 로그만 남김.
                if not retrieved_docs:
                    results = []
                    logger.info("질환 RAG: LLM이 DB없음 표시, retrieved_docs=0 → 결과 0건 유지")
                else:
                    logger.info("질환 RAG: LLM이 DB없음 표시했으나 문서 존재 → 결과 유지")
            
            total_found = len(results)

            result_payload = {
                "success": True,
                "query": user_query,
                "enhanced_query": enhanced_query,
                "results": results,
                "response": response_text,
                "total_found": total_found,
            }

            elapsed_ms = int((time.monotonic() - start_ts) * 1000)

            # 표준화된 로깅
            log_search_result(logger, "질환 RAG", total_found, elapsed_ms, enhanced_query)

            return result_payload
            
        except Exception as e:
            logger.error(f"질병 정보 검색 실패: {e}")
            return {
                "success": False,
                "query": user_query,
                "results": [],
                "response": f"질병 정보 검색 중 오류가 발생했습니다: {str(e)}",
                "total_found": 0
            }

    async def _llm_rerank_docs(self, docs: List[Any], query: str, session_context: Optional[Dict[str, Any]] = None) -> List[Any]:
        """LLM 기반 문서 리랭크. 입력 docs는 LangChain Document 객체 리스트.

        - 출력: 관련도 높은 순서로 재정렬된 docs 리스트(동일 객체 참조)
        - 실패 시 원본 candidates를 그대로 반환
        """
        try:
            # 후보 요약을 간단히 구성 (제목 + 앞 부분 발췌)
            items = []
            for idx, d in enumerate(docs):
                title = (d.metadata.get("doc_title") or "").strip()
                snippet = (d.page_content or "").strip().replace("\n", " ")[:280]
                items.append({"index": idx, "title": title, "snippet": snippet})

            sess_txt = ""
            if session_context:
                dx = session_context.get("diagnosis") or ""
                sim = ", ".join(session_context.get("similar_diseases") or [])
                sess_txt = f"(세션 진단: {dx}; 유사질환: {sim})"

            system_prompt = (
                "너는 문서 관련도 평가자야. 사용자의 질문과 세션 컨텍스트를 고려해 후보 문서들을 관련도 높은 순서로 정렬해.\n"
                "JSON 배열로 후보의 index만 나열해. 예: [2,0,1]"
            )
            user_payload = (
                f"질문: {query} {sess_txt}\n\n"
                f"후보 목록:\n"
                + "\n".join([f"[{it['index']}] {it['title']} :: {it['snippet']}" for it in items])
            )

            resp = await retry_openai(
                self.openai_client.chat.completions.create,
                model=settings.MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                temperature=0,
            )
            text = (resp.choices[0].message.content or "").strip()
            order = parse_json_array(text) or []
            order = [i for i in order if isinstance(i, int) and 0 <= i < len(docs)]
            if not order:
                return docs
            # 중복 제거 + 누락 후보는 뒤에 유지
            seen = set()
            ranked = [docs[i] for i in order if i not in seen and not seen.add(i)]
            for i in range(len(docs)):
                if i not in seen:
                    ranked.append(docs[i])
            return ranked
        except Exception as e:
            logger.debug(f"_llm_rerank_docs 실패: {e}")
            return docs

    async def _enhance_query_with_context(self, user_query: str, session_context: Optional[Dict[str, Any]] = None) -> str:
        """AI 기반 쿼리 개선(가드레일 적용) + 보수적 폴백"""
        try:
            if not session_context:
                return user_query

            diagnosis = session_context.get("diagnosis", "")
            similar_diseases = session_context.get("similar_diseases", [])
            refined_symptoms = session_context.get("refined_symptoms", "")

            # 세션 컨텍스트 정보가 없으면 원문 반환
            if not (diagnosis or similar_diseases or refined_symptoms):
                return user_query

            # 게이팅 1: 사용자가 질환명을 언급하면 세션 주입/AI 보강 중단
            # (사용자 의도를 우선하여 다른 질환명을 추가하지 않음)
            if self._has_user_named_disease(user_query):
                logger.info("쿼리 개선 게이트: 사용자 질환명 감지 → 보강 중단")
                return user_query

            # 게이팅 2: 세션 용어가 이미 포함된 경우에도 보강 불필요
            disease_terms = [t.strip() for t in ([diagnosis] + (similar_diseases or [])) if str(t).strip()]
            if any(term and term in user_query for term in disease_terms):
                return user_query

            # AI 보강 허용 시도
            if settings.DISEASES_AI_ENHANCE:
                system_prompt = (
                    '너는 질환 정보 검색용 쿼리 보강 도우미야.\n'
                    '규칙:\n'
                    '1) 사용자가 이미 특정 질환을 언급하면 보강하지 않는다.\n'
                    '2) 세션 진단/유사질환을 새로 발명하거나 단정 추가하지 않는다.\n'
                    '3) 일반형 질문(특징/증상/치료/원인/정의/정보 등)일 때만, 세션 진단과 의미가 일치한다고 확신할 때 해당 질환 키워드를 1회만 덧붙인다.\n'
                    '4) 확신이 낮으면 보강하지 말고 원문을 그대로 둔다.\n'
                    '5) 출력은 JSON만, 다른 텍스트 금지.\n'
                    '스키마: {"enhanced_query": str, "confidence": float, "reason": str}'
                )

                user_payload = (
                    f"원문 질문: {user_query}\n"
                    f"세션 진단: {diagnosis}\n"
                    f"세션 유사질환: {', '.join(similar_diseases) if similar_diseases else ''}\n"
                    f"세션 증상: {refined_symptoms}"
                )

                resp = await retry_openai(
                    self.openai_client.chat.completions.create,
                    model=settings.MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_payload},
                    ],
                    temperature=0,
                )

                text = (resp.choices[0].message.content or "").strip()
                data = parse_json_object(text)
                if data is not None:
                    try:
                        enhanced = str(data.get("enhanced_query", "")).strip()
                        conf = float(data.get("confidence", 0.0))
                        if (
                            enhanced
                            and enhanced.strip() != user_query.strip()
                            and conf >= settings.DISEASES_AI_CONFIDENCE
                            and len(enhanced) <= settings.DISEASES_AI_MAX_LEN
                        ):
                            enhanced = enhanced.replace("\n", " ").strip()
                            logger.info(
                                f"쿼리 개선(AI): '{user_query}' → '{enhanced}' (conf={conf:.2f})"
                            )
                            return enhanced
                    except Exception as parse_err:
                        logger.debug(f"AI 보강 응답 파싱 실패: {parse_err}")

            # 폴백: 보수적 하드코딩 규칙
            if diagnosis:
                general_keywords = ["특징", "증상", "치료", "원인", "뭐야", "어떻게", "정의", "정보"]
                if any(keyword in user_query for keyword in general_keywords):
                    enhanced_query = f"{diagnosis} {user_query}"
                    logger.info(f"쿼리 개선(폴백): '{user_query}' → '{enhanced_query}'")
                    return enhanced_query

            return user_query
        except Exception as e:
            logger.warning(f"AI 쿼리 개선 실패: {e}, 원본 쿼리 사용")
            return user_query

    def _apply_query_synonyms(self, text: str) -> str:
        """안전한 범위에서의 간단한 동의어/일상어 보강.

        - 리스크를 최소화하기 위해 소수의 고빈도 표현만 매핑한다.
        - 기존 텍스트에 이미 포함된 경우 중복 추가하지 않는다.
        """
        try:
            # 사용자가 질환명을 직접 언급하면 추가 질환 삽입은 하지 않는다.
            if self._has_user_named_disease(text):
                return text

            # 설정 기반 동의어 맵(JSON 문자열). 비어있으면 보강하지 않음.
            import json
            synonyms_json = (settings.DISEASE_SYNONYMS_JSON or "").strip()
            if not synonyms_json:
                return text

            try:
                synonyms_map = json.loads(synonyms_json)
            except Exception:
                return text

            lower = text
            additions: list[str] = []
            for key, syns in (synonyms_map or {}).items():
                try:
                    if key and key in lower:
                        for s in syns or []:
                            if s and s not in lower:
                                additions.append(str(s))
                except Exception:
                    continue
            if additions:
                return f"{text} {' '.join(additions)}"
            return text
        except Exception:
            return text

    def _normalize_query_order(self, text: str) -> str:
        """간단한 어순 보정: "특징 악성흑색종" → "악성흑색종 특징" 등.

        - 선행 키워드: 특징/증상/치료/원인/정의/정보
        - 해당 키워드로 시작하면 나머지 구와 순서를 교체
        - 과도한 변형을 피하기 위해 한글/영문/숫자 2자 이상 나머지가 있을 때만 적용
        """
        try:
            s = (text or "").strip()
            if not s:
                return s
            m = re.match(r"^(특징|증상|치료|원인|정의|정보)\s+(.+)$", s)
            if not m:
                return s
            keyword, rest = m.group(1), m.group(2).strip()
            if not rest or not re.search(r"[\w가-힣]{2,}", rest):
                return s
            return f"{rest} {keyword}"
        except Exception:
            return text

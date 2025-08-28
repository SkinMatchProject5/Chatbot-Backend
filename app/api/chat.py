from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any
import logging

from app.models.schemas import (
    InitSessionRequest, InitSessionResponse,
    ChatRequest, ChatResponse,
    SessionSnapshot, ResetRequest, AnalysisContext,
)
from app.services.memory import memory_store
from app.services.openai_client import (
    build_system_prompt,
    build_context_message,
    chat_completion,
    build_default_messages,
)
from app.services.context_mapper import map_to_context
from services.context_manager import ContextManager
from services.dynamic_hospital_search import DynamicHospitalSearch

logger = logging.getLogger(__name__)

# RAG 시스템 인스턴스
context_manager = ContextManager()
dynamic_search = DynamicHospitalSearch()


async def _enhance_reply_with_rag_if_disease_mentioned(
    llm_reply: str, 
    user_message: str, 
    session_context: Dict[str, Any], 
    search_service: DynamicHospitalSearch
) -> str:
    """
    LLM 답변에서 질환명을 감지하고 RAG 정보로 보완
    
    Args:
        llm_reply: 기본 LLM 응답
        user_message: 사용자 질문
        session_context: 세션 컨텍스트
        search_service: 동적 검색 서비스
        
    Returns:
        RAG 정보로 보완된 답변
    """
    try:
        # 1단계: LLM 답변에서 질환명 추출
        system_prompt = """
당신은 의료 텍스트에서 질환명을 추출하는 전문가입니다.
텍스트에서 언급된 모든 질환명을 추출해주세요.

다음 JSON 형태로만 응답하세요:
{
    "diseases": ["질환명1", "질환명2", ...],
    "has_diseases": true/false,
    "reasoning": "추출 근거"
}

예시:
- "사마귀는 바이러스에 의한 질환입니다" → {"diseases": ["사마귀"], "has_diseases": true}
- "피부염이나 습진의 경우" → {"diseases": ["피부염", "습진"], "has_diseases": true}
- "일반적인 피부 관리 방법은" → {"diseases": [], "has_diseases": false}
"""
        
        user_prompt = f"""
다음 텍스트에서 질환명을 추출해주세요:

{llm_reply}
"""
        
        response = await search_service.openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
        )
        
        from utils.text import parse_json_object
        analysis_text = response.choices[0].message.content.strip()
        disease_analysis = parse_json_object(analysis_text)
        
        if not disease_analysis or not disease_analysis.get("has_diseases", False):
            logger.info("LLM 답변에서 질환명 미감지 - 원본 답변 반환")
            return llm_reply
            
        detected_diseases = disease_analysis.get("diseases", [])
        if not detected_diseases:
            return llm_reply
            
        logger.info(f"LLM 답변에서 질환명 감지: {detected_diseases} - RAG 보완 시도")
        
        # 2단계: 감지된 질환에 대한 RAG 검색
        rag_info_parts = []
        for disease in detected_diseases[:2]:  # 최대 2개 질환만 처리
            disease_query = f"{disease} 특징 치료법"
            disease_results = await search_service.disease_search.search_disease_info(
                disease_query, 
                max_results=3,
                session_context=session_context
            )
            
            if disease_results.get("success", False):
                rag_content = disease_results.get("response", "")
                if rag_content and len(rag_content.strip()) > 50:
                    rag_info_parts.append(f"**{disease} 전문 정보:**\n{rag_content}")
                    logger.info(f"RAG 보완 성공: {disease}")
        
        # 3단계: 기존 답변과 RAG 정보 결합
        if rag_info_parts:
            enhanced_reply = f"{llm_reply}\n\n---\n\n" + "\n\n".join(rag_info_parts)
            enhanced_reply += "\n\n*위 정보는 의료 데이터베이스에서 가져온 검증된 내용입니다.*"
            logger.info("RAG 정보로 답변 보완 완료")
            return enhanced_reply
        else:
            logger.info("RAG 정보 획득 실패 - 원본 답변 반환")
            return llm_reply
            
    except Exception as e:
        logger.error(f"답변 RAG 보완 실패: {e}")
        return llm_reply


router = APIRouter()


@router.post("/session/init", response_model=InitSessionResponse)
def init_session(req: InitSessionRequest):
    try:
        ctx = AnalysisContext(
            diagnosis=req.diagnosis,
            summary=req.summary,
            similar_diseases=req.similar_diseases or [],
            refined_symptoms=req.refined_symptoms,
        )
        sess = memory_store.create(ctx)
        return InitSessionResponse(session_id=sess.id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/session/init-from-analysis", response_model=InitSessionResponse)
async def init_from_analysis(payload: Dict[str, Any]):
    """Initialize session by passing raw analysis payload from AI-Analysis-Backend or frontend.

    Accepts flexible keys (diagnosis, recommendations/summary, similar_* variants, refined_text...)
    Does NOT prefetch hospitals by default; DB access happens on hospital queries.
    """
    try:
        # 기존 세션 생성
        ctx = map_to_context(payload)
        sess = memory_store.create(ctx)
        
        # RAG 시스템 초기화 (선제적 병원 검색: 설정에 따라)
        from app.core.config import settings
        if settings.HOSPITAL_PREFETCH:
            try:
                await context_manager.initialize_from_analysis(sess.id, payload)
                logger.info(f"RAG 시스템 초기화 완료(프리패치): {sess.id}")
            except Exception as rag_error:
                logger.warning(f"RAG 시스템 초기화 실패(프리패치): {rag_error}")
                # 프리패치 실패해도 기본 세션은 생성
        
        return InitSessionResponse(session_id=sess.id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid analysis payload: {e}")


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    sess = memory_store.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="session not found")

    # 1단계: AI가 개인 정보 질문인지 판단
    sess_ctx = sess.context.model_dump()
    
    # 기본적으로 모든 질문을 통합 의도 분석으로 보내기
    # (개인 정보 vs 외부 정보를 AI가 더 정확하게 구분할 수 있도록)
    
    # 2단계: 질환/병원 정보 → 무조건 RAG 검색
    try:
        rag_ctx = context_manager.get_context(req.session_id)
        cached_list = list((rag_ctx.recommended_hospitals or {}).values()) if rag_ctx else None
        
        # 통합 질의 분석 (개인 정보 포함)
        unified_analysis = await dynamic_search.analyze_unified_query_intent(req.message, session_context=sess_ctx)
        query_type = unified_analysis.get("query_type", "disease_info")
        confidence = unified_analysis.get("confidence", 0.0)
        
        # 개인 컨텍스트 정보 질문인지 확인
        if query_type == "personal_context":
            logger.info(f"개인 컨텍스트 질문 감지: '{req.message}' - LLM 응답 후 질환명 검사")
            messages: List[dict] = build_default_messages(sess_ctx, sess.messages, req.message)
            reply = chat_completion(messages)
            
            # LLM 답변에서 질환명 추출 후 RAG 보완
            enhanced_reply = await _enhance_reply_with_rag_if_disease_mentioned(
                reply, req.message, sess_ctx, dynamic_search
            )
            
            memory_store.add_message(req.session_id, "user", req.message)
            memory_store.add_message(req.session_id, "assistant", enhanced_reply)
            return ChatResponse(session_id=req.session_id, reply=enhanced_reply)
        
        # 질환 정보 질문 처리 (무조건 RAG 시도)
        elif query_type == "disease_info":
            logger.info("질환 정보 RAG 경로 선택: disease_search 실행")
            disease_results = await dynamic_search.disease_search.search_disease_info(
                req.message, 
                max_results=6,
                session_context=sess_ctx
            )
            if disease_results.get("success", False):
                logger.info(
                    f"질환 RAG 응답: total_found={disease_results.get('total_found')}, "
                    f"enhanced='{disease_results.get('enhanced_query')}'"
                )
                reply = disease_results.get("response", "질병 정보를 찾을 수 없습니다.")
                memory_store.add_message(req.session_id, "user", req.message)
                memory_store.add_message(req.session_id, "assistant", reply)
                return ChatResponse(session_id=req.session_id, reply=reply)
            else:
                # RAG에서 찾지 못한 경우 - LLM 생성 + 신뢰성 경고
                logger.warning(f"질환 정보 RAG 실패: '{req.message}' - LLM 생성 답변 + 경고")
                messages: List[dict] = build_default_messages(sess_ctx, sess.messages, req.message)
                
                # 경고 문구 추가를 위한 시스템 메시지 삽입
                warning_message = {
                    "role": "system", 
                    "content": (
                        "⚠️ 주의: 다음 답변은 데이터베이스에서 찾을 수 없어 AI가 생성한 내용입니다. "
                        "정확성을 보장할 수 없으므로 반드시 전문의와 상담하시기 바랍니다. "
                        "답변 끝에 이 경고를 포함해 주세요."
                    )
                }
                messages.append(warning_message)
                
                reply = chat_completion(messages)
                memory_store.add_message(req.session_id, "user", req.message)
                memory_store.add_message(req.session_id, "assistant", reply)
                return ChatResponse(session_id=req.session_id, reply=reply)
        
        # 병원 검색 처리 (무조건 RAG 시도)
        elif query_type == "hospital_search":
            hospital_analysis = unified_analysis.get("hospital_analysis", {})
            max_hospitals = hospital_analysis.get("max_hospitals", 5)
            hospitals = await dynamic_search.search_hospitals_for_query(
                req.message,
                max_hospitals,
                session_context=sess_ctx,
                cached_hospitals=cached_list,
            )
            
            if hospitals:
                reply = await dynamic_search.generate_natural_response(hospitals, req.message)
                memory_store.add_message(req.session_id, "user", req.message)
                memory_store.add_message(req.session_id, "assistant", reply)
                return ChatResponse(session_id=req.session_id, reply=reply)
            else:
                # RAG에서 병원을 찾지 못한 경우 - LLM 생성 + 신뢰성 경고
                logger.warning(f"병원 검색 RAG 실패: '{req.message}' - LLM 생성 답변 + 경고")
                messages: List[dict] = build_default_messages(sess_ctx, sess.messages, req.message)
                
                # 경고 문구 추가를 위한 시스템 메시지 삽입
                warning_message = {
                    "role": "system", 
                    "content": (
                        "⚠️ 주의: 다음 답변은 병원 데이터베이스에서 찾을 수 없어 AI가 생성한 내용입니다. "
                        "정확성을 보장할 수 없으므로 직접 검색하거나 전문 의료진과 상담하시기 바랍니다. "
                        "답변 끝에 이 경고를 포함해 주세요."
                    )
                }
                messages.append(warning_message)
                
                reply = chat_completion(messages)
                memory_store.add_message(req.session_id, "user", req.message)
                memory_store.add_message(req.session_id, "assistant", reply)
                return ChatResponse(session_id=req.session_id, reply=reply)
        
    except Exception as e:
        logger.error(f"동적 검색 실패: {e}")
    
    # 기본 LLM 응답 (폴백) - 신뢰성 경고 포함
    logger.warning("RAG 미적용: 기본 LLM 폴백 응답 생성 + 경고")
    messages: List[dict] = build_default_messages(
        sess.context.model_dump(), sess.messages, req.message
    )
    
    # 경고 문구 추가를 위한 시스템 메시지 삽입
    warning_message = {
        "role": "system", 
        "content": (
            "⚠️ 주의: 다음 답변은 신뢰할 수 있는 의료 데이터베이스에서 검증되지 않은 AI 생성 내용입니다. "
            "의료 관련 정보는 반드시 전문의와 상담하시기 바랍니다. "
            "답변 끝에 이 경고를 포함해 주세요."
        )
    }
    messages.append(warning_message)
    
    reply = chat_completion(messages)
    
    # LLM 답변에서 질환명 추출 후 RAG 보완 (폴백에서도 적용)
    enhanced_reply = await _enhance_reply_with_rag_if_disease_mentioned(
        reply, req.message, sess.context.model_dump(), dynamic_search
    )

    # persist turn
    memory_store.add_message(req.session_id, "user", req.message)
    memory_store.add_message(req.session_id, "assistant", enhanced_reply)

    return ChatResponse(session_id=req.session_id, reply=enhanced_reply)


@router.get("/session/{session_id}", response_model=SessionSnapshot)
def get_session(session_id: str):
    sess = memory_store.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="session not found")
    return SessionSnapshot(session_id=sess.id, context=sess.context, messages=sess.messages)


@router.post("/session/reset")
def reset_session(req: ResetRequest):
    if req.mode == "all":
        memory_store.delete(req.session_id)
        return {"deleted": True}
    memory_store.reset_history(req.session_id)
    return {"history_cleared": True}


@router.post("/session/append-context")
def append_context(session_id: str, patch: Dict[str, Any]):
    """Append/merge additional context fields (e.g., add refined_symptoms later).

    - Only updates known fields; history untouched.
    """
    sess = memory_store.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="session not found")
    try:
        if "diagnosis" in patch and str(patch["diagnosis"]).strip():
            sess.context.diagnosis = str(patch["diagnosis"]).strip()
        if "summary" in patch and patch["summary"] is not None:
            sess.context.summary = str(patch["summary"]) if patch["summary"] != "" else None
        if "refined_symptoms" in patch and patch["refined_symptoms"] is not None:
            sess.context.refined_symptoms = str(patch["refined_symptoms"]) if patch["refined_symptoms"] != "" else None
        # Merge similar diseases if provided
        sim = patch.get("similar_diseases")
        if isinstance(sim, list):
            merged = list(dict.fromkeys([*sess.context.similar_diseases, *[str(s).strip() for s in sim if str(s).strip()]]))
            sess.context.similar_diseases = merged
        return {"updated": True}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid patch: {e}")


@router.post("/consult/start")
async def consult_start(payload: Dict[str, Any]):
    """Convenience endpoint: create session from analysis and optionally answer first question.

    Body example:
    {
      "analysis": { ... SkinDiagnosisResponse-like ... },
      "message": "첫 질문 내용"  # optional
    }
    """
    try:
        analysis = payload.get("analysis") or {}
        message = payload.get("message")
        # init session from analysis
        ctx = map_to_context(analysis)
        sess = memory_store.create(ctx)
        
        # RAG 시스템 초기화 (선제적 병원 검색: 설정에 따라)
        from app.core.config import settings
        if settings.HOSPITAL_PREFETCH:
            try:
                await context_manager.initialize_from_analysis(sess.id, analysis)
                logger.info(f"RAG 시스템 초기화 완료(프리패치): {sess.id}")
            except Exception as rag_error:
                logger.warning(f"RAG 시스템 초기화 실패(프리패치): {rag_error}")

        if not message:
            # Return a friendly greeting that summarizes the context
            greeting = (
                f"분석 결과는 '{ctx.diagnosis}'로 보이며, 궁금한 점을 물어보세요. "
                f"유사질환: {', '.join(ctx.similar_diseases) if ctx.similar_diseases else '없음'}."
            )
            memory_store.add_message(sess.id, "assistant", greeting)
            return {"session_id": sess.id, "reply": greeting}

        # AI 기반 통합 질의 분석
        try:
            sess_ctx = sess.context.model_dump()
            rag_ctx = context_manager.get_context(sess.id)
            cached_list = list((rag_ctx.recommended_hospitals or {}).values()) if rag_ctx else None
            
            unified_analysis = await dynamic_search.analyze_unified_query_intent(message, session_context=sess_ctx)
            query_type = unified_analysis.get("query_type", "hospital_search")
            
            # 질환 정보 질문 처리 (AI가 질환 관련이라고 판단하면 무조건 RAG 참고)
            if query_type == "disease_info":
                disease_results = await dynamic_search.disease_search.search_disease_info(
                    message, 
                    max_results=6,
                    session_context=sess_ctx
                )
                if disease_results.get("success", False):
                    reply = disease_results.get("response", "질병 정보를 찾을 수 없습니다.")
                    memory_store.add_message(sess.id, "user", message)
                    memory_store.add_message(sess.id, "assistant", reply)
                    return {"session_id": sess.id, "reply": reply}
            
            # 병원 검색 처리 (AI가 병원 관련이라고 판단하면 무조건 RAG 참고)
            elif query_type == "hospital_search":
                hospital_analysis = unified_analysis.get("hospital_analysis", {})
                max_hospitals = hospital_analysis.get("max_hospitals", 5)
                hospitals = await dynamic_search.search_hospitals_for_query(
                    message,
                    max_hospitals,
                    session_context=sess_ctx,
                    cached_hospitals=cached_list,
                )
                if hospitals:
                    reply = await dynamic_search.generate_natural_response(hospitals, message)
                    memory_store.add_message(sess.id, "user", message)
                    memory_store.add_message(sess.id, "assistant", reply)
                    return {"session_id": sess.id, "reply": reply}
                    
        except Exception as e:
            logger.error(f"동적 검색 실패: {e}")
        
        # 기본 LLM 응답
        messages: List[dict] = build_default_messages(
            sess.context.model_dump(), [], message
        )
        reply = chat_completion(messages)
        memory_store.add_message(sess.id, "user", message)
        memory_store.add_message(sess.id, "assistant", reply)
        return {"session_id": sess.id, "reply": reply}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/consult/message")
async def consult_message(payload: Dict[str, Any]):
    """Convenience endpoint: send a message in an existing session.

    Body: { session_id, message }
    """
    sid = payload.get("session_id")
    msg = payload.get("message")
    if not sid or not msg:
        raise HTTPException(status_code=400, detail="session_id and message are required")

    sess = memory_store.get(sid)
    if not sess:
        raise HTTPException(status_code=404, detail="session not found")

    # AI 기반 통합 질의 분석
    try:
        sess_ctx = sess.context.model_dump()
        rag_ctx = context_manager.get_context(sid)
        cached_list = list((rag_ctx.recommended_hospitals or {}).values()) if rag_ctx else None
        
        unified_analysis = await dynamic_search.analyze_unified_query_intent(msg, session_context=sess_ctx)
        query_type = unified_analysis.get("query_type", "hospital_search")
        
        # 질환 정보 질문 처리 (AI가 질환 관련이라고 판단하면 무조건 RAG 참고)
        if query_type == "disease_info":
            disease_results = await dynamic_search.disease_search.search_disease_info(
                msg, 
                max_results=6,
                session_context=sess_ctx
            )
            if disease_results.get("success", False):
                reply = disease_results.get("response", "질병 정보를 찾을 수 없습니다.")
                memory_store.add_message(sid, "user", msg)
                memory_store.add_message(sid, "assistant", reply)
                return {"session_id": sid, "reply": reply}
        
        # 병원 검색 처리 (AI가 병원 관련이라고 판단하면 무조건 RAG 참고)
        elif query_type == "hospital_search":
            hospital_analysis = unified_analysis.get("hospital_analysis", {})
            max_hospitals = hospital_analysis.get("max_hospitals", 5)
            hospitals = await dynamic_search.search_hospitals_for_query(
                msg,
                max_hospitals,
                session_context=sess_ctx,
                cached_hospitals=cached_list,
            )
            if hospitals:
                reply = await dynamic_search.generate_natural_response(hospitals, msg)
                memory_store.add_message(sid, "user", msg)
                memory_store.add_message(sid, "assistant", reply)
                return {"session_id": sid, "reply": reply}
                
    except Exception as e:
        logger.error(f"동적 검색 실패: {e}")

    # 기본 LLM 응답
    messages: List[dict] = build_default_messages(
        sess.context.model_dump(), sess.messages, msg
    )
    reply = chat_completion(messages)
    memory_store.add_message(sid, "user", msg)
    memory_store.add_message(sid, "assistant", reply)
    return {"session_id": sid, "reply": reply}

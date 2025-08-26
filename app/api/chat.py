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

    # AI 기반 통합 질의 분석 (병원 검색 vs 질환 정보)
    try:
        sess_ctx = sess.context.model_dump()
        rag_ctx = context_manager.get_context(req.session_id)
        cached_list = list((rag_ctx.recommended_hospitals or {}).values()) if rag_ctx else None
        
        # 통합 질의 분석
        unified_analysis = await dynamic_search.analyze_unified_query_intent(req.message, session_context=sess_ctx)
        query_type = unified_analysis.get("query_type", "hospital_search")
        
        # 질환 정보 질문 처리
        if query_type == "disease_info" and unified_analysis.get("confidence", 0) > 0.5:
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
        
        # 병원 검색 처리
        elif query_type == "hospital_search" and unified_analysis.get("confidence", 0) > 0.5:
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
        
    except Exception as e:
        logger.error(f"동적 검색 실패: {e}")
    
    # 기본 LLM 응답 (폴백)
    logger.info("RAG 미적용: 기본 LLM 폴백 응답 생성")
    messages: List[dict] = build_default_messages(
        sess.context.model_dump(), sess.messages, req.message
    )
    reply = chat_completion(messages)

    # persist turn
    memory_store.add_message(req.session_id, "user", req.message)
    memory_store.add_message(req.session_id, "assistant", reply)

    return ChatResponse(session_id=req.session_id, reply=reply)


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
            
            # 질환 정보 질문 처리
            if query_type == "disease_info" and unified_analysis.get("confidence", 0) > 0.5:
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
            
            # 병원 검색 처리
            elif query_type == "hospital_search" and unified_analysis.get("confidence", 0) > 0.5:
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
        
        # 질환 정보 질문 처리
        if query_type == "disease_info" and unified_analysis.get("confidence", 0) > 0.5:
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
        
        # 병원 검색 처리
        elif query_type == "hospital_search" and unified_analysis.get("confidence", 0) > 0.5:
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

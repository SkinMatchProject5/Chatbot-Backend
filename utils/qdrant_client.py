"""
Qdrant 벡터 데이터베이스 연결 및 검색 유틸리티
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, SearchRequest
import uuid
from typing import List, Dict, Any, Optional
import logging
from config.settings import (
    QDRANT_URL,
    QDRANT_API_KEY,
    CHILDREN_COLLECTION,
    PARENTS_COLLECTION,
    MEDICAL_COLLECTION,
)
from app.core.config import settings
from utils.parent_registry import ParentRegistry

logger = logging.getLogger(__name__)

class QdrantManager:
    """Qdrant 데이터베이스 관리 클래스"""
    
    def __init__(self):
        """Qdrant 클라이언트 초기화"""
        try:
            self.client = QdrantClient(
                url=QDRANT_URL,
                api_key=QDRANT_API_KEY
            )
            logger.info("Qdrant 클라이언트 연결 성공")
        except Exception as e:
            logger.error(f"Qdrant 연결 실패: {e}")
            raise
    
    async def search_children_by_embedding(
        self, 
        query_vector: List[float], 
        top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        자식 데이터셋(derm_children)에서 임베딩 기반 검색
        
        Args:
            query_vector: 검색 쿼리의 임베딩 벡터
            top_k: 반환할 결과 수
            
        Returns:
            검색 결과 리스트 (parent_id 포함)
        """
        try:
            search_result = self.client.search(
                collection_name=CHILDREN_COLLECTION,
                query_vector=query_vector,
                limit=top_k
            )
            
            results = []
            for hit in search_result:
                result = {
                    "id": hit.id,
                    "score": hit.score,
                    "payload": hit.payload,
                    "parent_id": hit.payload.get("parent_id")
                }
                results.append(result)
                
            logger.info(f"자식 데이터셋에서 {len(results)}개 결과 검색됨")
            return results
            
        except Exception as e:
            logger.error(f"자식 데이터셋 검색 실패: {e}")
            raise
    
    async def get_parents_by_ids(self, parent_ids: List[str]) -> List[Dict[str, Any]]:
        """
        부모 데이터셋(parents_metadata)에서 특정 parent_id들의 병원 정보 조회
        
        Args:
            parent_ids: 조회할 부모 레코드 ID 리스트 (payload의 id 필드 값)
            
        Returns:
            병원 정보 리스트
        """
        try:
            # 0) 로컬 레지스트리 우선 조회 (인덱스 없이 사용하기 위한 경량 경로)
            if settings.PARENTS_JSONL_PATH:
                try:
                    registry = ParentRegistry.get_instance(settings.PARENTS_JSONL_PATH)
                    local = registry.get_by_ids(parent_ids)
                    if local:
                        logger.info(f"부모 데이터셋 로컬 조회: {len(local)}개(파일)")
                        return local
                except Exception as reg_err:
                    logger.info(f"로컬 부모 레지스트리 조회 실패, Qdrant로 폴백: {reg_err}")
            # 유효한 Qdrant 포인트 ID(UUID 또는 정수)만 선별
            valid_point_ids: List[Any] = []
            for pid in parent_ids:
                try:
                    # UUID 체크
                    _ = uuid.UUID(str(pid))
                    valid_point_ids.append(str(pid))
                    continue
                except Exception:
                    pass
                # 정수 체크
                if str(pid).isdigit():
                    valid_point_ids.append(int(pid))

            results: List[Dict[str, Any]] = []

            # 1) 포인트 ID로 직접 조회 (유효 ID가 있을 때만)
            if valid_point_ids:
                try:
                    retrieved = self.client.retrieve(
                        collection_name=PARENTS_COLLECTION,
                        ids=valid_point_ids,
                        with_vectors=False,
                        with_payload=True,
                    )
                    for record in retrieved:
                        if record is None:
                            continue
                        payload = getattr(record, "payload", {}) or {}
                        rid = getattr(record, "id", None)
                        out_id = payload.get("id") or rid
                        results.append({"id": out_id, "payload": payload})
                    if results:
                        logger.info(f"부모 데이터셋에서 {len(results)}개 병원 정보 조회됨 (ID direct)")
                except Exception as e_direct:
                    logger.info(f"포인트 ID 직접 조회 실패, 필터/스캔으로 폴백: {e_direct}")

            # 이미 충분히 찾았으면 반환
            if results and len(results) >= len(parent_ids):
                return results

            # 2) payload.id 필터 스크롤 (인덱스 없으면 실패 가능)
            # 문자열 기반 parent_id만 있는 경우에는 400이 예상되므로 필터 단계를 건너뛰고 전체 스캔으로 진행
            if valid_point_ids:
                try:
                    filter_condition = Filter(
                        should=[FieldCondition(key="id", match=MatchValue(value=pid)) for pid in parent_ids]
                    )
                    search_result = self.client.scroll(
                        collection_name=PARENTS_COLLECTION,
                        scroll_filter=filter_condition,
                        limit=len(parent_ids),
                    )
                    for record in search_result[0]:
                        rid = getattr(record, "id", None)
                        payload = getattr(record, "payload", {}) or {}
                        out_id = payload.get("id", rid)
                        results.append({"id": out_id, "payload": payload})
                    if results:
                        logger.info(f"부모 데이터셋에서 {len(results)}개 병원 정보 조회됨 (payload.id filter)")
                        return results
                except Exception as e_filter:
                    logger.info(f"payload.id 필터 실패, 전체 스캔으로 폴백: {e_filter}")
            else:
                logger.debug("문자열 기반 parent_id만 감지됨 → payload.id 필터 단계 생략, 전체 스캔으로 진행")

            # 3) 최종 폴백: 전체 스캔 후 양쪽 ID로 매칭
            all_results = self.client.scroll(
                collection_name=PARENTS_COLLECTION,
                limit=2000,
            )
            pid_set = set(str(x) for x in parent_ids)
            for record in all_results[0]:
                rid = str(getattr(record, "id", ""))
                payload = getattr(record, "payload", {}) or {}
                payload_id = str(payload.get("id", "")) if isinstance(payload, dict) else ""
                if (rid and rid in pid_set) or (payload_id and payload_id in pid_set):
                    results.append({"id": payload_id or rid, "payload": payload})

            logger.info(f"전체 스캔으로 {len(results)}개 병원 정보 조회됨")
            return results

        except Exception as e:
            logger.error(f"부모 데이터셋 조회 실패: {e}")
            raise

    async def search_medical_by_embedding(
        self,
        query_vector: List[float],
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """단일 medical_data 컬렉션에서 임베딩 기반 검색.

        Returns list of {id, payload, score}
        """
        try:
            search_result = self.client.search(
                collection_name=MEDICAL_COLLECTION,
                query_vector=query_vector,
                limit=top_k,
            )

            results: List[Dict[str, Any]] = []
            for hit in search_result:
                results.append(
                    {
                        "id": hit.id,
                        "score": hit.score,
                        "payload": hit.payload or {},
                    }
                )
            logger.info(f"medical_data 컬렉션에서 {len(results)}개 결과 검색됨")
            return results
        except Exception as e:
            logger.error(f"medical_data 검색 실패: {e}")
            raise

    async def search_children_in_medical_by_embedding(
        self,
        query_vector: List[float],
        top_k: int = 50,
        score_threshold: float = 0.7,  # 유사도 임계값 추가
    ) -> List[Dict[str, Any]]:
        """medical_data 컬렉션에서 '자식(child)' 문서를 임베딩 기반으로 검색합니다.

        child 문서는 payload에 parent_id가 존재한다고 가정하고, 검색 결과 중
        parent_id가 있는 항목만 선별해 반환합니다.

        Args:
            query_vector: 검색 쿼리 벡터
            top_k: 최대 결과 수
            score_threshold: 유사도 임계값 (이 값 이상만 반환)

        Returns list of {id, payload, score, parent_id}
        """
        try:
            search_result = self.client.search(
                collection_name=MEDICAL_COLLECTION,
                query_vector=query_vector,
                limit=max(20, top_k * 3),
                score_threshold=score_threshold,  # score threshold 적용
            )

            results: List[Dict[str, Any]] = []
            high_quality_results = []  # 고품질 결과 별도 관리
            
            for hit in search_result:
                payload = hit.payload or {}
                parent_id = None
                # 일반적으로 child 문서에는 parent_id가 포함되어 있음
                if isinstance(payload, dict):
                    parent_id = payload.get("parent_id") or payload.get("parentId")
                
                if parent_id and hit.score >= score_threshold:
                    result_item = {
                        "id": hit.id,
                        "score": hit.score,
                        "payload": payload,
                        "parent_id": parent_id,
                    }
                    
                    # 고품질 결과 분류 (score >= 0.85)
                    if hit.score >= 0.85:
                        high_quality_results.append(result_item)
                    
                    results.append(result_item)
            
            # 고품질 결과가 충분하면 그것만 반환 (정확성 우선)
            if len(high_quality_results) >= 2:
                logger.info(f"medical_data(자식): 고품질 {len(high_quality_results)}개 결과 선별됨 (score≥0.85, parent_id 존재)")
                return high_quality_results[:min(len(high_quality_results), top_k)]
            
            logger.info(f"medical_data(자식)에서 {len(results)}개 결과 선별됨 (score≥{score_threshold}, parent_id 존재)")
            return results
        except Exception as e:
            logger.error(f"medical_data 자식 검색 실패: {e}")
            raise

    async def get_medical_parents_by_ids(self, parent_ids: List[str]) -> List[Dict[str, Any]]:
        """medical_data 컬렉션에서 parent_ids(부모 식별자)로 부모 문서를 조회합니다.

        parent_ids는 보통 payload.id를 가리킨다고 가정하고, 다음 방식으로 조회합니다:
        1) 가능한 경우 포인트 ID로 직접 retrieve
        2) 폴백: 컬렉션 스크롤 후 record.id 또는 payload.id가 parent_ids에 포함되는 항목 수집
        """
        try:
            # 유효한 Qdrant 포인트 ID 형태만 선별
            valid_point_ids: List[Any] = []
            for pid in parent_ids:
                try:
                    _ = uuid.UUID(str(pid))
                    valid_point_ids.append(str(pid))
                    continue
                except Exception:
                    pass
                if str(pid).isdigit():
                    valid_point_ids.append(int(pid))

            results: List[Dict[str, Any]] = []

            # 1) 포인트 ID로 직접 조회
            if valid_point_ids:
                try:
                    retrieved = self.client.retrieve(
                        collection_name=MEDICAL_COLLECTION,
                        ids=valid_point_ids,
                        with_vectors=False,
                        with_payload=True,
                    )
                    for record in retrieved:
                        if record is None:
                            continue
                        payload = getattr(record, "payload", {}) or {}
                        rid = getattr(record, "id", None)
                        out_id = payload.get("id") or rid
                        results.append({"id": out_id, "payload": payload})
                    if results and len(results) >= len(parent_ids):
                        logger.info(f"medical_data 부모 조회(ID direct): {len(results)}개")
                        return results
                except Exception as e_direct:
                    logger.info(f"medical_data 포인트 ID 직접 조회 실패, 스캔으로 폴백: {e_direct}")

            # 2) 폴백: 전체 스크롤 후 record.id 또는 payload.id로 매칭
            pid_set = set(str(x) for x in parent_ids)
            scanned = 0
            next_offset = None
            limit = 2000
            while True:
                batch, next_offset = self.client.scroll(
                    collection_name=MEDICAL_COLLECTION,
                    limit=limit,
                    offset=next_offset,
                )
                if not batch:
                    break
                for rec in batch:
                    rid = str(getattr(rec, "id", ""))
                    payload = getattr(rec, "payload", {}) or {}
                    payload_id = str(payload.get("id", "")) if isinstance(payload, dict) else ""
                    if (rid and rid in pid_set) or (payload_id and payload_id in pid_set):
                        results.append({"id": payload_id or rid, "payload": payload})
                scanned += len(batch)
                if not next_offset:
                    break

            logger.info(f"medical_data 부모 조회(스크롤): {len(results)}개, 스캔={scanned}")
            return results
        except Exception as e:
            logger.error(f"medical_data 부모 조회 실패: {e}")
            raise
    
    async def test_connection(self) -> bool:
        """
        Qdrant 연결 및 컬렉션 존재 여부 테스트
        
        Returns:
            연결 성공 여부
        """
        try:
            # 컬렉션 정보 조회
            children_info = self.client.get_collection(CHILDREN_COLLECTION)
            parents_info = self.client.get_collection(PARENTS_COLLECTION)
            
            logger.info(f"자식 컬렉션 '{CHILDREN_COLLECTION}' 확인됨")
            logger.info(f"부모 컬렉션 '{PARENTS_COLLECTION}' 확인됨")
            
            return True
            
        except Exception as e:
            logger.error(f"연결 테스트 실패: {e}")
            return False

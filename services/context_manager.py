"""
챗봇 컨텍스트 관리 서비스
분석 결과 기반 선제적 병원 검색 및 캐싱
"""

from typing import Dict, List, Any, Optional
import logging
from datetime import datetime
from utils.qdrant_client import QdrantManager
from utils.embeddings import EmbeddingGenerator

logger = logging.getLogger(__name__)

class ChatbotContext:
    """개별 세션의 챗봇 컨텍스트"""
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.analysis_result: Optional[Dict] = None
        self.recommended_hospitals: Dict[str, Dict] = {}
        self.parent_ids: List[str] = []
        self.created_at = datetime.now()
        self.last_updated = datetime.now()
    
    def update_timestamp(self):
        """마지막 업데이트 시간 갱신"""
        self.last_updated = datetime.now()

class ContextManager:
    """전체 컨텍스트 관리 클래스"""
    
    def __init__(self):
        self.contexts: Dict[str, ChatbotContext] = {}
        self.qdrant_manager = QdrantManager()
        self.embedding_generator = EmbeddingGenerator()
    
    def create_context(self, session_id: str) -> ChatbotContext:
        """새로운 컨텍스트 생성"""
        context = ChatbotContext(session_id)
        self.contexts[session_id] = context
        logger.info(f"새 컨텍스트 생성: {session_id}")
        return context
    
    def get_context(self, session_id: str) -> Optional[ChatbotContext]:
        """기존 컨텍스트 조회"""
        return self.contexts.get(session_id)
    
    def remove_context(self, session_id: str):
        """컨텍스트 삭제"""
        if session_id in self.contexts:
            del self.contexts[session_id]
            logger.info(f"컨텍스트 삭제: {session_id}")
    
    async def initialize_from_analysis(
        self, 
        session_id: str, 
        analysis_result: Dict[str, Any]
    ) -> ChatbotContext:
        """
        분석 결과로부터 컨텍스트 초기화 및 선제적 병원 검색
        
        Args:
            session_id: 세션 ID
            analysis_result: 프론트엔드에서 받은 분석 결과
            
        Returns:
            초기화된 컨텍스트
        """
        try:
            # 컨텍스트 생성 또는 기존 컨텍스트 가져오기
            context = self.get_context(session_id) or self.create_context(session_id)
            context.analysis_result = analysis_result
            
            # 1. 분석 결과에서 질환명과 증상 추출
            diseases, symptoms = self._extract_medical_terms(analysis_result)
            logger.info(f"추출된 질환: {diseases}, 증상: {symptoms}")
            
            # 2. 검색 쿼리 생성 (질환명과 증상을 자연스럽게 결합)
            search_query = self._build_search_query(diseases, symptoms)
            logger.info(f"임베딩 검색 쿼리: {search_query}")
            
            # 3. 실시간 임베딩 생성
            query_embedding = await self.embedding_generator.generate_embedding(search_query)
            logger.info(f"임베딩 벡터 생성 완료: {len(query_embedding)}차원")
            
            # 4. 단일 medical_data 컬렉션에서 직접 검색
            medical_results = await self.qdrant_manager.search_medical_by_embedding(
                query_vector=query_embedding,
                top_k=50,
            )
            logger.info(f"medical_data 검색 완료: {len(medical_results)}개 결과")

            # 5. 병원 정보 처리
            if medical_results:
                context.recommended_hospitals = self._process_hospital_records(medical_results)
                logger.info(f"병원 정보 처리 완료: {len(context.recommended_hospitals)}개")
            else:
                logger.warning("medical_data에서 검색 결과가 없습니다")
            
            context.update_timestamp()
            
            logger.info(f"✅ 컨텍스트 초기화 완료: {len(context.recommended_hospitals)}개 병원")
            return context
            
        except Exception as e:
            logger.error(f"컨텍스트 초기화 실패: {e}")
            raise
    
    def _extract_medical_terms(self, analysis_result: Dict) -> tuple[List[str], List[str]]:
        """
        분석 결과에서 질환명과 증상 추출
        
        Args:
            analysis_result: 분석 결과 딕셔너리
            
        Returns:
            (질환명 리스트, 증상 리스트)
        """
        diseases = []
        symptoms = []
        
        # 진단 관련 키워드 추출
        if "diagnosis" in analysis_result:
            diagnosis = analysis_result["diagnosis"]
            if isinstance(diagnosis, str):
                diseases.append(diagnosis)
            elif isinstance(diagnosis, list):
                diseases.extend(diagnosis)
        
        # 질환명 직접 추출
        if "disease_name" in analysis_result:
            disease_name = analysis_result["disease_name"]
            if isinstance(disease_name, str):
                diseases.append(disease_name)
            elif isinstance(disease_name, list):
                diseases.extend(disease_name)
        
        # 증상 추출
        if "symptoms" in analysis_result:
            symptom_data = analysis_result["symptoms"]
            if isinstance(symptom_data, str):
                symptoms.append(symptom_data)
            elif isinstance(symptom_data, list):
                symptoms.extend(symptom_data)
        
        # 소견 추출
        if "findings" in analysis_result:
            findings = analysis_result["findings"]
            if isinstance(findings, str):
                symptoms.append(findings)
            elif isinstance(findings, list):
                symptoms.extend(findings)
        
        return diseases, symptoms
    
    def _build_search_query(self, diseases: List[str], symptoms: List[str]) -> str:
        """검색 쿼리 생성: 분석 결과의 질환명만 사용(소견/증상 제외)."""
        if diseases:
            # 질환명만 공백으로 결합
            return " ".join([d for d in diseases if isinstance(d, str) and d.strip()])
        # 질환명이 없으면 증상은 사용하지 않고 빈 문자열 반환(상위 로직에서 처리)
        return ""
    
    def _extract_parent_ids(self, children_results: List[Dict]) -> List[str]:
        """
        자식 데이터셋 검색 결과에서 parent_id 추출
        
        Args:
            children_results: 자식 데이터셋 검색 결과
            
        Returns:
            parent_id 리스트 (중복 제거됨)
        """
        parent_ids = []
        
        for result in children_results:
            parent_id = result.get("parent_id")
            if parent_id and parent_id not in parent_ids:
                parent_ids.append(parent_id)
        
        return parent_ids
    
    def _process_hospital_records(self, hospital_records: List[Dict]) -> Dict[str, Dict]:
        """
        병원 레코드를 처리하여 구조화된 형태로 변환
        
        Args:
            hospital_records: 부모 데이터셋에서 조회한 병원 레코드
            
        Returns:
            병원 정보 딕셔너리
        """
        hospitals = {}
        
        for record in hospital_records:
            hospital_id = record["id"]
            payload = record["payload"]
            
            # contacts에서 전화번호 추출
            phone = ""
            if "contacts" in payload and isinstance(payload["contacts"], dict):
                phone = payload["contacts"].get("phone", "")
            elif "contacts" in payload and isinstance(payload["contacts"], str):
                phone = payload["contacts"]
            
            hospital_info = {
                "id": hospital_id,
                "name": payload.get("name", ""),
                "phone": phone,
                "address": payload.get("region", ""),  # region을 주소로 사용
                "hours": payload.get("operating_hours", "진료시간 문의 바랍니다."),
                "specialties": payload.get("specialties", []),
                "description": payload.get("description", ""),
                "raw_data": payload  # 전체 데이터 보존
            }
            
            hospitals[hospital_id] = hospital_info
        
        return hospitals
    
    def get_filtered_hospital_info(
        self, 
        session_id: str, 
        info_types: List[str]
    ) -> Dict[str, Any]:
        """
        캐시된 병원 정보에서 필요한 정보만 필터링하여 반환
        
        Args:
            session_id: 세션 ID
            info_types: 필요한 정보 타입 리스트 ["phone", "address", "hours", "all"]
            
        Returns:
            필터링된 병원 정보
        """
        context = self.get_context(session_id)
        if not context or not context.recommended_hospitals:
            return {"error": "추천 병원 정보가 없습니다."}
        
        filtered_hospitals = []
        
        for hospital_id, hospital_info in context.recommended_hospitals.items():
            filtered_info = {"name": hospital_info["name"]}
            
            # 요청된 정보 타입에 따라 필터링
            if "all" in info_types:
                filtered_info.update({
                    "phone": hospital_info["phone"],
                    "address": hospital_info["address"],
                    "hours": hospital_info["hours"],
                    "specialties": hospital_info["specialties"]
                })
            else:
                if "phone" in info_types:
                    filtered_info["phone"] = hospital_info["phone"]
                if "address" in info_types:
                    filtered_info["address"] = hospital_info["address"]
                if "hours" in info_types:
                    filtered_info["hours"] = hospital_info["hours"]
                if "specialties" in info_types:
                    filtered_info["specialties"] = hospital_info["specialties"]
            
            filtered_hospitals.append(filtered_info)
        
        return {
            "hospitals": filtered_hospitals,
            "count": len(filtered_hospitals)
        }

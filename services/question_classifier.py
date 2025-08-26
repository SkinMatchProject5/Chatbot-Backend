"""
사용자 질문 분류 및 의도 파악 서비스
"""

import re
from typing import List, Dict, Any, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class QuestionType(Enum):
    """질문 유형 열거형"""
    PHONE = "phone"
    ADDRESS = "address"
    HOURS = "hours"
    SPECIALTIES = "specialties"
    ALL = "all"
    APPOINTMENT = "appointment"
    COST = "cost"
    UNKNOWN = "unknown"

class QuestionClassifier:
    """사용자 질문 분류 클래스"""
    
    def __init__(self):
        # 병원 식별 패턴 (순서/번호/이름 기반)
        self.hospital_identification_patterns = {
            'number': [
                r'(\d+)번\s*병원', r'(\d+)번째\s*병원', r'(\d+)\s*번\s*병원',
                r'첫\s*번째\s*병원', r'두\s*번째\s*병원', r'세\s*번째\s*병원',
                r'마지막\s*병원', r'처음\s*병원'
            ],
            'name': [
                r'([가-힣a-zA-Z0-9\s]+)\s*병원', r'([가-힣a-zA-Z0-9\s]+)\s*의원',
                r'([가-힣a-zA-Z0-9\s]+)\s*클리닉', r'([가-힣a-zA-Z0-9\s]+)\s*센터'
            ]
        }
        
        # 각 정보 타입별 키워드 패턴
        self.patterns = {
            QuestionType.PHONE: [
                r'전화.*?번호', r'연락처', r'번호', r'전화', r'연락',
                r'콜', r'call', r'phone', r'tel', r'문의.*?번호'
            ],
            QuestionType.ADDRESS: [
                r'위치', r'주소', r'어디', r'찾아가', r'가는.*?길',
                r'있는.*?곳', r'location', r'address', r'어느.*?곳',
                r'지역', r'근처'
            ],
            QuestionType.HOURS: [
                r'시간', r'언제', r'몇시', r'운영', r'진료.*?시간',
                r'영업', r'열린', r'문.*?여는', r'시작', r'마감',
                r'hours', r'time', r'open', r'close'
            ],
            QuestionType.SPECIALTIES: [
                r'전문', r'잘.*?하는', r'전문의', r'특화',
                r'specialty', r'전문.*?분야', r'진료.*?과목',
                r'잘.*?보는', r'전문.*?병원'
            ],
            QuestionType.APPOINTMENT: [
                r'예약', r'진료.*?신청', r'접수', r'예약.*?방법',
                r'appointment', r'booking', r'reserve',
                r'진료.*?받', r'상담.*?신청'
            ],
            QuestionType.COST: [
                r'비용', r'가격', r'요금', r'얼마', r'cost', r'price',
                r'보험', r'급여', r'본인.*?부담', r'치료.*?비'
            ]
        }
        
        # 병원 관련 일반 키워드
        self.hospital_keywords = [
            r'병원', r'의원', r'클리닉', r'센터', r'hospital',
            r'clinic', r'피부과', r'dermatology'
        ]
        
        # 추천 관련 키워드 (분석 결과 기반 질문)
        self.recommendation_keywords = [
            r'추천.*?받은', r'추천.*?해.*?준', r'분석.*?결과',
            r'진단.*?결과', r'검사.*?결과', r'결과.*?나온',
            r'위에.*?나온', r'앞서.*?말한'
        ]
    
    def classify_question(self, question: str) -> Dict[str, Any]:
        """
        사용자 질문을 분류하여 의도와 정보 타입 파악
        
        Args:
            question: 사용자 질문 문자열
            
        Returns:
            분류 결과 딕셔너리
        """
        try:
            question_lower = question.lower().strip()
            
            # 기본 결과 구조
            result = {
                "original_question": question,
                "question_types": [],
                "is_hospital_related": False,
                "is_recommendation_based": False,
                "confidence": 0.0,
                "suggested_response_format": "text",
                "hospital_identifier": None,
                "hospital_number": None,
                "hospital_name": None
            }
            
            # 1. 병원 관련 질문인지 확인
            result["is_hospital_related"] = self._check_hospital_related(question_lower)
            
            # 2. 추천 기반 질문인지 확인 (분석 결과 기반)
            result["is_recommendation_based"] = self._check_recommendation_based(question_lower)
            
            # 3. 병원 식별 정보 추출
            hospital_info = self._extract_hospital_identifier(question)
            result.update(hospital_info)
            
            # 4. 질문 타입 분류
            question_types = self._classify_question_types(question_lower)
            result["question_types"] = question_types
            
            # 5. 신뢰도 계산
            result["confidence"] = self._calculate_confidence(
                result["is_hospital_related"],
                result["is_recommendation_based"], 
                len(question_types),
                result["hospital_identifier"] is not None
            )
            
            # 6. 응답 형식 제안
            result["suggested_response_format"] = self._suggest_response_format(question_types)
            
            logger.info(f"질문 분류 완료: {question_types}, 신뢰도: {result['confidence']}")
            return result
            
        except Exception as e:
            logger.error(f"질문 분류 실패: {e}")
            return {
                "original_question": question,
                "question_types": [QuestionType.UNKNOWN.value],
                "is_hospital_related": False,
                "is_recommendation_based": False,
                "confidence": 0.0,
                "suggested_response_format": "text"
            }
    
    def _check_hospital_related(self, question: str) -> bool:
        """병원 관련 질문인지 확인"""
        for pattern in self.hospital_keywords:
            if re.search(pattern, question):
                return True
        return False
    
    def _check_recommendation_based(self, question: str) -> bool:
        """추천/분석 결과 기반 질문인지 확인"""
        for pattern in self.recommendation_keywords:
            if re.search(pattern, question):
                return True
        return False
    
    def _classify_question_types(self, question: str) -> List[str]:
        """질문에서 요청하는 정보 타입들 분류"""
        question_types = []
        
        for question_type, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, question):
                    question_types.append(question_type.value)
                    break
        
        # 특정 키워드가 없으면 전체 정보 요청으로 간주
        if not question_types:
            question_types.append(QuestionType.ALL.value)
        
        # 중복 제거
        return list(set(question_types))
    
    def _calculate_confidence(
        self, 
        is_hospital_related: bool, 
        is_recommendation_based: bool, 
        num_question_types: int
    ) -> float:
        """분류 신뢰도 계산"""
        confidence = 0.0
        
        # 병원 관련 키워드 존재
        if is_hospital_related:
            confidence += 0.4
        
        # 추천 기반 키워드 존재
        if is_recommendation_based:
            confidence += 0.3
        
        # 명확한 정보 타입 요청
        if num_question_types > 0:
            confidence += 0.3
        
        return min(confidence, 1.0)
    
    def _suggest_response_format(self, question_types: List[str]) -> str:
        """질문 타입에 따른 응답 형식 제안"""
        if len(question_types) == 1:
            question_type = question_types[0]
            
            if question_type == QuestionType.PHONE.value:
                return "phone_list"
            elif question_type == QuestionType.ADDRESS.value:
                return "address_list"
            elif question_type == QuestionType.HOURS.value:
                return "hours_info"
            elif question_type == QuestionType.SPECIALTIES.value:
                return "specialty_info"
            
        elif len(question_types) > 1:
            return "mixed_info"
        
        return "full_info"

class ResponseFormatter:
    """응답 형식화 클래스"""
    
    def format_hospital_response(
        self, 
        hospital_data: Dict[str, Any], 
        question_types: List[str],
        response_format: str
    ) -> Dict[str, Any]:
        """
        병원 정보를 질문 타입에 맞게 형식화
        
        Args:
            hospital_data: 병원 정보 데이터
            question_types: 요청된 정보 타입들
            response_format: 응답 형식
            
        Returns:
            형식화된 응답 데이터
        """
        try:
            hospitals = hospital_data.get("hospitals", [])
            if not hospitals:
                return {
                    "message": "추천 가능한 병원 정보가 없습니다.",
                    "hospitals": [],
                    "response_type": "error"
                }
            
            formatted_response = {
                "message": self._generate_response_message(question_types, len(hospitals)),
                "hospitals": [],
                "response_type": response_format
            }
            
            # 각 병원 정보 형식화
            for hospital in hospitals:
                formatted_hospital = self._format_single_hospital(hospital, question_types)
                formatted_response["hospitals"].append(formatted_hospital)
            
            return formatted_response
            
        except Exception as e:
            logger.error(f"응답 형식화 실패: {e}")
            return {
                "message": "응답 생성 중 오류가 발생했습니다.",
                "hospitals": [],
                "response_type": "error"
            }
    
    def _generate_response_message(self, question_types: List[str], hospital_count: int) -> str:
        """응답 메시지 생성"""
        if not question_types or QuestionType.ALL.value in question_types:
            return f"추천 병원 정보입니다. ({hospital_count}개 병원)"
        
        type_messages = {
            QuestionType.PHONE.value: "전화번호",
            QuestionType.ADDRESS.value: "위치 정보",
            QuestionType.HOURS.value: "진료시간",
            QuestionType.SPECIALTIES.value: "전문 분야"
        }
        
        requested_info = [type_messages.get(qt, qt) for qt in question_types if qt in type_messages]
        
        if len(requested_info) == 1:
            return f"추천 병원 {requested_info[0]}입니다."
        else:
            return f"추천 병원 {', '.join(requested_info)} 정보입니다."
    
    def _format_single_hospital(self, hospital: Dict[str, Any], question_types: List[str]) -> Dict[str, Any]:
        """개별 병원 정보 형식화"""
        formatted = {"name": hospital.get("name", "")}
        
        if QuestionType.ALL.value in question_types:
            # 전체 정보
            formatted.update({
                "phone": hospital.get("phone", ""),
                "address": hospital.get("address", ""),
                "hours": hospital.get("hours", ""),
                "specialties": hospital.get("specialties", [])
            })
        else:
            # 요청된 정보만
            if QuestionType.PHONE.value in question_types:
                formatted["phone"] = hospital.get("phone", "")
            if QuestionType.ADDRESS.value in question_types:
                formatted["address"] = hospital.get("address", "")
            if QuestionType.HOURS.value in question_types:
                formatted["hours"] = hospital.get("hours", "")
            if QuestionType.SPECIALTIES.value in question_types:
                formatted["specialties"] = hospital.get("specialties", [])
        
        return formatted
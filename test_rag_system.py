"""
RAG 시스템 테스트 스크립트
"""

import asyncio
import logging
from services.context_manager import ContextManager
from services.question_classifier import QuestionClassifier, ResponseFormatter
from utils.qdrant_client import QdrantManager

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_qdrant_connection():
    """Qdrant 연결 테스트"""
    logger.info("=== Qdrant 연결 테스트 ===")
    
    try:
        qdrant_manager = QdrantManager()
        success = await qdrant_manager.test_connection()
        
        if success:
            logger.info("✅ Qdrant 연결 성공!")
        else:
            logger.error("❌ Qdrant 연결 실패")
            
    except Exception as e:
        logger.error(f"❌ Qdrant 연결 중 오류: {e}")

async def test_context_manager():
    """컨텍스트 매니저 테스트"""
    logger.info("=== 컨텍스트 매니저 테스트 ===")
    
    try:
        context_manager = ContextManager()
        
        # 테스트용 분석 결과
        analysis_result = {
            "diagnosis": "아토피성 피부염 의심",
            "symptoms": ["소양감", "발적", "인설"],
            "summary": "중등도 아토피성 피부염으로 보이며 전문의 진료가 필요합니다.",
            "severity": "중등도"
        }
        
        # 컨텍스트 초기화
        context = await context_manager.initialize_from_analysis("test_session", analysis_result)
        logger.info(f"✅ 컨텍스트 초기화 성공: {len(context.recommended_hospitals)}개 병원")
        
        # 병원 정보 조회 테스트
        hospital_data = context_manager.get_filtered_hospital_info("test_session", ["phone"])
        logger.info(f"✅ 병원 전화번호 조회: {len(hospital_data.get('hospitals', []))}개")
        
    except Exception as e:
        logger.error(f"❌ 컨텍스트 매니저 테스트 실패: {e}")

def test_question_classifier():
    """질문 분류기 테스트"""
    logger.info("=== 질문 분류기 테스트 ===")
    
    try:
        classifier = QuestionClassifier()
        
        test_questions = [
            "추천받은 병원 전화번호 알려줘",
            "분석 결과에 나온 병원 위치가 궁금해",
            "아토피 치료 잘하는 병원 진료시간은?",
            "오늘 날씨는 어때?",  # 병원 무관한 질문
        ]
        
        for question in test_questions:
            result = classifier.classify_question(question)
            logger.info(f"질문: {question}")
            logger.info(f"  병원 관련: {result['is_hospital_related']}")
            logger.info(f"  추천 기반: {result['is_recommendation_based']}")
            logger.info(f"  질문 타입: {result['question_types']}")
            logger.info(f"  신뢰도: {result['confidence']}")
            logger.info("---")
            
        logger.info("✅ 질문 분류기 테스트 완료")
        
    except Exception as e:
        logger.error(f"❌ 질문 분류기 테스트 실패: {e}")

def test_response_formatter():
    """응답 포매터 테스트"""
    logger.info("=== 응답 포매터 테스트 ===")
    
    try:
        formatter = ResponseFormatter()
        
        # 테스트용 병원 데이터
        hospital_data = {
            "hospitals": [
                {
                    "name": "서울대학교병원 피부과",
                    "phone": "02-2072-2412",
                    "address": "서울 종로구 대학로 101",
                    "hours": "평일 09:00-17:00",
                    "specialties": ["아토피", "알레르기"]
                },
                {
                    "name": "연세세브란스병원 피부과", 
                    "phone": "02-2228-5114",
                    "address": "서울 서대문구 연세로 50-1",
                    "hours": "평일 09:00-18:00",
                    "specialties": ["아토피", "소아피부"]
                }
            ],
            "count": 2
        }
        
        # 전화번호만 요청
        phone_response = formatter.format_hospital_response(
            hospital_data, ["phone"], "phone_list"
        )
        logger.info("전화번호 응답:")
        logger.info(f"  메시지: {phone_response['message']}")
        logger.info(f"  병원 수: {len(phone_response['hospitals'])}")
        
        # 전체 정보 요청
        full_response = formatter.format_hospital_response(
            hospital_data, ["all"], "full_info"
        )
        logger.info("전체 정보 응답:")
        logger.info(f"  메시지: {full_response['message']}")
        
        logger.info("✅ 응답 포매터 테스트 완료")
        
    except Exception as e:
        logger.error(f"❌ 응답 포매터 테스트 실패: {e}")

async def main():
    """전체 테스트 실행"""
    logger.info("🚀 RAG 시스템 테스트 시작")
    
    # 1. Qdrant 연결 테스트
    await test_qdrant_connection()
    
    # 2. 질문 분류기 테스트 (동기)
    test_question_classifier()
    
    # 3. 응답 포매터 테스트 (동기)
    test_response_formatter()
    
    # 4. 컨텍스트 매니저 테스트 (비동기)
    await test_context_manager()
    
    logger.info("🎉 RAG 시스템 테스트 완료")

if __name__ == "__main__":
    asyncio.run(main())
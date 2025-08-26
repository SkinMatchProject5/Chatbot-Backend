"""
로깅 표준화 유틸리티
"""
import logging
from typing import Optional, Dict, Any

def log_search_start(logger: logging.Logger, service: str, query: str, context: Optional[Dict] = None) -> None:
    """검색 시작 로그 표준화"""
    ctx_info = ""
    if context:
        diagnosis = context.get("diagnosis", "")
        if diagnosis:
            ctx_info = f" (context: {diagnosis})"
    
    logger.info(f"{service} 검색 시작: '{query}'{ctx_info}")

def log_search_result(logger: logging.Logger, service: str, total_found: int, 
                     latency_ms: Optional[int] = None, enhanced_query: Optional[str] = None) -> None:
    """검색 결과 로그 표준화"""
    latency_info = f", latency_ms={latency_ms}" if latency_ms else ""
    enhanced_info = f", enhanced='{enhanced_query}'" if enhanced_query else ""
    
    if total_found == 0:
        logger.info(f"{service} 데이터 없음: 결과 0건{latency_info}{enhanced_info}")
    else:
        logger.info(f"{service} 검색 완료: total_found={total_found}{latency_info}{enhanced_info}")

def log_query_enhancement(logger: logging.Logger, service: str, original: str, enhanced: str, confidence: float = 0.0) -> None:
    """쿼리 개선 로그 표준화"""
    conf_info = f" (conf={confidence:.2f})" if confidence > 0 else ""
    logger.info(f"{service} 쿼리 개선: '{original}' → '{enhanced}'{conf_info}")

def log_quality_filtering(logger: logging.Logger, service: str, high_quality: int, total: int, threshold: float) -> None:
    """품질 필터링 로그 표준화"""
    logger.info(f"{service} 품질 필터링: 고품질 {high_quality}개 선별됨 (총 {total}개, threshold≥{threshold})")

def log_adaptive_return(logger: logging.Logger, service: str, count: int, quality_level: str, score_range: str) -> None:
    """적응형 반환 로그 표준화"""
    logger.info(f"{service} {quality_level} {count}개 반환 ({score_range})")
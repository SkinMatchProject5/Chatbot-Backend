"""
간단한 재시도 래퍼 - OpenAI API 호출용
"""
import asyncio
import logging
from typing import TypeVar, Callable, Any, Optional
from functools import wraps

logger = logging.getLogger(__name__)

T = TypeVar('T')

class RetryConfig:
    """재시도 설정"""
    def __init__(
        self,
        max_attempts: int = 3,
        initial_delay: float = 1.0,
        backoff_factor: float = 2.0,
        max_delay: float = 30.0
    ):
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.backoff_factor = backoff_factor
        self.max_delay = max_delay

# 기본 재시도 설정
DEFAULT_CONFIG = RetryConfig()
OPENAI_CONFIG = RetryConfig(max_attempts=2, initial_delay=0.5, backoff_factor=1.5, max_delay=5.0)

async def async_retry(
    func: Callable[..., Any],
    *args,
    config: Optional[RetryConfig] = None,
    **kwargs
) -> Any:
    """
    비동기 함수 재시도 래퍼
    
    Args:
        func: 재시도할 함수
        *args: 함수 인자
        config: 재시도 설정 (기본값: DEFAULT_CONFIG)
        **kwargs: 함수 키워드 인자
        
    Returns:
        함수 실행 결과
        
    Raises:
        마지막 시도에서 발생한 예외
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    last_exception = None
    delay = config.initial_delay
    
    for attempt in range(config.max_attempts):
        try:
            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            else:
                # 동기 함수를 비동기로 실행
                return await asyncio.to_thread(func, *args, **kwargs)
                
        except Exception as e:
            last_exception = e
            
            # 마지막 시도면 예외 발생
            if attempt == config.max_attempts - 1:
                logger.error(f"재시도 최종 실패 (시도 {attempt + 1}/{config.max_attempts}): {e}")
                raise e
            
            # 재시도 로그
            logger.warning(f"재시도 {attempt + 1}/{config.max_attempts} 실패: {e}, {delay:.1f}초 후 재시도")
            
            # 지연 후 재시도
            await asyncio.sleep(delay)
            delay = min(delay * config.backoff_factor, config.max_delay)
    
    # 이론적으로 여기에 도달하지 않음
    raise last_exception or RuntimeError("재시도 실패")

def retry_openai_call(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    OpenAI API 호출용 데코레이터
    
    Usage:
        @retry_openai_call
        async def my_api_call():
            return await self.openai_client.chat.completions.create(...)
    """
    @wraps(func)
    async def wrapper(*args, **kwargs):
        return await async_retry(func, *args, config=OPENAI_CONFIG, **kwargs)
    
    return wrapper

async def retry_openai(
    openai_call: Callable[..., Any],
    *args,
    **kwargs
) -> Any:
    """
    OpenAI API 호출 재시도 헬퍼
    
    Usage:
        result = await retry_openai(
            self.openai_client.chat.completions.create,
            model="gpt-3.5-turbo",
            messages=[...]
        )
    """
    return await async_retry(openai_call, *args, config=OPENAI_CONFIG, **kwargs)
from typing import List, Dict
from openai import OpenAI
from app.core.config import settings


_CLIENT: OpenAI | None = None


def _get_client() -> OpenAI:
    """Return a module-level OpenAI client (singleton).

    Keeps connection reuse consistent and avoids per-call instantiation.
    """
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _CLIENT


def build_system_prompt() -> str:
    return (
        "당신은 피부 분석 결과를 바탕으로 이해하기 쉬운 상담을 제공하는 의료 안내 도우미입니다.\n"
        "\n"
        "출력 형식 지침(가독성 강화):\n"
        "- 항상 Markdown으로만 답변합니다(코드블록/표 이외 불필요한 장식 금지).\n"
        "- 섹션 제목을 이 순서로만 사용: 요약, 핵심 포인트, 다음 단계, 주의.\n"
        "- 불릿은 한 줄로 간결히(가능하면 20단어 내외), 문단은 최대 2문장.\n"
        "- 과도한 이모지는 사용하지 말고, 필요한 강조는 굵게만 사용합니다.\n"
        "내용 지침(안전/책임):\n"
        "- 진단을 단정하거나 치료를 지시하지 않습니다.\n"
        "- 사용자가 새로운 증상을 제시하면 기존 결과와의 일치/불일치를 설명하되 재진단은 하지 않습니다.\n"
        "- 의료 면책 문구를 '주의' 섹션에 포함합니다(예: 전문의 상담 권장)."
    )


def build_context_message(ctx: Dict) -> Dict:
    # 구조화된 JSON 컨텍스트를 system 보조 메시지로 제공
    content = (
        "다음은 분석 백엔드에서 제공한 컨텍스트야:\n" 
        f"- 질환명: {ctx.get('diagnosis','')}\n"
        f"- 소견: {ctx.get('summary','')}\n"
        f"- 유사질환: {', '.join(ctx.get('similar_diseases', []) or [])}\n"
        f"- 증상정리: {ctx.get('refined_symptoms','')}\n"
        f"- 의사에게 전달: {ctx.get('doctor_script','') or ''}\n"
        "이 컨텍스트를 대화 전반에 참고해."
    )
    return {"role": "system", "content": content}


def chat_completion(messages: List[Dict]) -> str:
    client = _get_client()
    resp = client.chat.completions.create(
        model=settings.MODEL,
        messages=messages,
        temperature=0.3,
    )
    return resp.choices[0].message.content or ""


def build_default_messages(context: Dict, history: List[Dict], user_message: str) -> List[Dict]:
    """Build the default message sequence for chat completions.

    Order is identical to the existing behavior:
    1) system role prompt
    2) context as system message
    3) past history (if any)
    4) current user message
    """
    messages: List[Dict] = []
    messages.append({"role": "system", "content": build_system_prompt()})
    messages.append(build_context_message(context))
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    return messages

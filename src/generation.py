import os
import re
from typing import List, Optional

import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
load_dotenv() 


# Глобальная переменная для ленивой инициализации LLM
_llm: Optional[ChatGoogleGenerativeAI] = None


def _build_prompt(examples: List[str], segment: str, product: str, n: int) -> str:
    """
    Формирует промпт для генерации новых текстовок на основе примеров.
    """
    header = (
        f"Ты — копирайтер перформанс-рекламы. "
        f"Тебе нужно создать {n} новых коротких рекламных текстовок "
        f"для продукта «{product}» и сегмента аудитории «{segment}».\n\n"
        f"Вот примеры успешно сработавших текстовок:\n"
    )
    examples_block = "\n".join(f"- {ex}" for ex in examples)
    footer = (
        f"\n\nСгенерируй {n} новых текстовок на русском языке. "
        f"Каждая текстовка должна быть до 80 символов. "
        f"Они должны быть похожи по стилю на примеры, но не копировать их дословно. "
        f"Выдай только текстовки, по одной в строке, без нумерации и дополнительных пояснений."
    )
    return header + examples_block + footer


def _get_llm() -> ChatGoogleGenerativeAI:
    """
    Создаёт и возвращает настроенный LLM-клиент для Gemini.
    Использует переменные окружения:
      - GEMINI_API_KEY (обязательно)
      - GEMINI_MODEL_NAME (опционально, по умолчанию "gemini-1.5-pro")
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment variables")

    model_name = os.getenv("GEMINI_MODEL_NAME")

    llm = ChatGoogleGenerativeAI(
        google_api_key=api_key,
        model=model_name,
        temperature=0.7,
        # можно добавить другие параметры, например top_p
    )
    return llm


def _get_or_create_llm() -> ChatGoogleGenerativeAI:
    """Возвращает существующий экземпляр LLM или создаёт новый."""
    global _llm
    if _llm is None:
        _llm = _get_llm()
    return _llm


def _call_llm(prompt: str) -> str:
    """
    Вызывает LLM (Gemini через LangChain) и возвращает текстовый ответ.
    В случае ошибки бросает RuntimeError.
    """
    llm = _get_or_create_llm()
    try:
        response = llm.invoke(prompt)
        # response — объект AIMessage, текст лежит в response.content
        return response.content
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}") from e


def generate_texts_for_segment_product(
    top_df: pd.DataFrame,
    segment: str,
    product: str,
    n: int = 5,
    max_examples: int = 5,
) -> List[str]:
    """
    Генерирует новые рекламные текстовки для заданного сегмента и продукта
    на основе лучших примеров из top_df.

    Параметры:
        top_df: DataFrame с колонками 'ad_text', 'segment', 'product' и опционально 'score'.
        segment: целевой сегмент аудитории.
        product: целевой продукт.
        n: желаемое количество генерируемых текстовок.
        max_examples: максимальное количество примеров для включения в промпт.

    Возвращает:
        Список сгенерированных текстовок (не более n, без дубликатов).

    Исключения:
        RuntimeError: если отсутствует API‑ключ или не удаётся вызвать LLM.
    """
    # Фильтрация по сегменту и продукту
    mask = (top_df['segment'] == segment) & (top_df['product'] == product)
    filtered = top_df[mask]

    if filtered.empty:
        return []

    # Сортировка по score, если колонка присутствует
    if 'score' in filtered.columns:
        filtered = filtered.sort_values('score', ascending=False)

    # Извлечение текстов примеров
    examples = filtered.head(max_examples)['ad_text'].tolist()

    if not examples:
        return []

    # Построение промпта и вызов LLM
    prompt = _build_prompt(examples, segment, product, n)
    raw_output = _call_llm(prompt)

    # Обработка ответа
    lines = raw_output.split('\n')
    cleaned = []
    seen = set()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Удаление возможных маркеров списка (нумерация, дефисы, звёздочки и т.п.)
        match = re.match(r'^(\d+[\.\)]?\s*|[-*•]\s*)(.*)', line)
        if match:
            line = match.group(2).strip()

        if line and line not in seen:
            seen.add(line)
            cleaned.append(line)

    # Ограничение до n вариантов и возврат
    return cleaned[:n]

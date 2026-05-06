#!/usr/bin/env python3
"""
scripts/fetch_wordstat.py

Скрипт для получения данных из Wordstat API (MVP-версия).
Обходит предопределённые продуктовые запросы, для каждого базового ключевого слова
запрашивает связанные фразы и их частотность через JSON‑RPC 2.0, сохраняет результат в CSV.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

import pandas as pd
import requests

# ------------------------------------------------------------------------------
# Конфигурация продуктов и базовых запросов
# ------------------------------------------------------------------------------
PRODUCT_QUERIES: Dict[Tuple[str, str], List[str]] = {
    ("all", "deposit"): [
        "вклад",
        "банковский вклад",
        "вклад под высокий процент",
    ],
    ("all", "credit_card"): [
        "кредитная карта",
        "кредитка с кешбэком",
    ],
    # При необходимости можно добавить другие пары (segment, product)
}

# ------------------------------------------------------------------------------
# Конфигурация Wordstat API (JSON‑RPC)
# ------------------------------------------------------------------------------
WORDSTAT_API_URL = "https://api.wordstat.yandex.net/v1/json"  # пример URL, заменить на актуальный
WORDSTAT_METHOD = "GetWordstatReport"  # метод для получения статистики по фразе
DEFAULT_REGION_ID = 225  # Россия

# ------------------------------------------------------------------------------
# Функции работы с конфигурацией Wordstat API
# ------------------------------------------------------------------------------
def load_wordstat_config() -> Dict[str, str]:
    """
    Читает параметры доступа к Wordstat API из переменных окружения.

    Ожидаемые переменные:
        WORDSTAT_TOKEN  — токен для авторизации (OAuth-токен)
        WORDSTAT_LOGIN  — логин пользователя (Client-Login), опционально, если требуется API

    Returns:
        dict: словарь с ключами 'token' и, возможно, 'login'.

    Raises:
        RuntimeError: если отсутствует обязательная переменная WORDSTAT_TOKEN.
    """
    token = os.getenv("WORDSTAT_TOKEN")
    if not token:
        raise RuntimeError(
            "Не задана переменная окружения WORDSTAT_TOKEN. "
            "Пожалуйста, установите её перед запуском скрипта."
        )
    # Логин может использоваться в параметрах запроса, если требуется
    login = os.getenv("WORDSTAT_LOGIN", "")
    return {"token": token, "login": login}


# ------------------------------------------------------------------------------
# Функция вызова Wordstat API для одного базового ключевого слова (JSON‑RPC 2.0)
# ------------------------------------------------------------------------------
def fetch_wordstat_for_keyword(base_keyword: str, config: Dict[str, str]) -> List[Tuple[str, int]]:
    """
    Выполняет JSON‑RPC запрос к Wordstat API для получения списка связанных фраз и их показов.

    Формат запроса (JSON‑RPC 2.0):
        {
            "jsonrpc": "2.0",
            "method": "GetWordstatReport",
            "params": {
                "Seeds": [base_keyword],
                "RegionID": 225
            },
            "id": 1
        }

    Ожидаемый успешный ответ (пример, основанный на документации):
        {
            "jsonrpc": "2.0",
            "result": {
                "Data": [
                    {
                        "Phrase": "связанная фраза 1",
                        "Shows": 123
                    },
                    ...
                ]
            },
            "id": 1
        }

    Args:
        base_keyword: строка с базовым ключевым словом.
        config: словарь с ключами 'token' и, возможно, 'login'.

    Returns:
        Список кортежей (keyword, impressions).

    Raises:
        RuntimeError: при ошибках сети, неверном статусе ответа, ошибке в JSON‑RPC или некорректном формате.
    """
    headers = {
        "Authorization": f"Bearer {config['token']}",
        "Content-Type": "application/json",
    }

    # Формируем параметры метода в соответствии с документацией Wordstat API
    params: Dict[str, Any] = {
        "Seeds": [base_keyword],
        "RegionID": DEFAULT_REGION_ID,
    }
    # Если логин требуется, добавляем его (например, поле "Login")
    if config.get("login"):
        params["Login"] = config["login"]

    payload = {
        "jsonrpc": "2.0",
        "method": WORDSTAT_METHOD,
        "params": params,
        "id": 1,
    }

    try:
        response = requests.post(WORDSTAT_API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()  # выбросит исключение при HTTP-ошибке (4xx, 5xx)
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Ошибка при запросе к Wordstat API для фразы '{base_keyword}': {e}")

    # Парсим JSON-ответ
    try:
        data = response.json()
    except ValueError as e:
        raise RuntimeError(f"Ответ API не является валидным JSON: {e}")

    # Проверяем наличие ошибки JSON‑RPC
    if "error" in data:
        error_info = data["error"]
        code = error_info.get("code", "unknown")
        message = error_info.get("message", "No error message")
        raise RuntimeError(f"Wordstat API вернул ошибку (код {code}): {message}")

    # Проверяем наличие result
    if "result" not in data:
        raise RuntimeError("Ответ API не содержит поля 'result'")

    result = data["result"]

    # Извлекаем список фраз — ожидаем, что это массив в поле "Data"
    # В реальной документации имя поля может отличаться, например "Phrases", "SearchedWith" и т.п.
    # Здесь используется "Data" как пример, разработчик должен заменить на актуальное.
    phrases_data = result.get("Data")
    if not isinstance(phrases_data, list):
        raise RuntimeError("Поле 'Data' отсутствует или не является списком")

    wordstat_list = []
    for item in phrases_data:
        # Ожидаем, что каждый элемент содержит поля "Phrase" и "Shows" (пример)
        phrase = item.get("Phrase")
        shows = item.get("Shows")
        if phrase is None or shows is None:
            raise RuntimeError(
                "Элемент списка не содержит обязательных полей 'Phrase' и/или 'Shows'"
            )
        try:
            shows_int = int(shows)
        except (ValueError, TypeError):
            raise RuntimeError(f"Не удалось преобразовать Shows в число: {shows}")
        wordstat_list.append((phrase, shows_int))

    return wordstat_list


# ------------------------------------------------------------------------------
# Функция сбора всех данных
# ------------------------------------------------------------------------------
def collect_wordstat_keywords() -> pd.DataFrame:
    """
    Обходит PRODUCT_QUERIES, для каждой пары (segment, product) и базового ключевого слова
    вызывает Wordstat API, агрегирует результаты и возвращает DataFrame.

    Returns:
        pandas.DataFrame с колонками: keyword, impressions, segment, product.
    """
    config = load_wordstat_config()
    rows = []

    for (segment, product), base_keywords in PRODUCT_QUERIES.items():
        for base_keyword in base_keywords:
            try:
                wordstat_data = fetch_wordstat_for_keyword(base_keyword, config)
            except RuntimeError as e:
                # В MVP просто выводим предупреждение и продолжаем со следующим словом
                print(f"Предупреждение: {e}", file=sys.stderr)
                continue

            for keyword, impressions in wordstat_data:
                rows.append({
                    "keyword": keyword,
                    "impressions": impressions,
                    "segment": segment,
                    "product": product,
                })

    if not rows:
        raise RuntimeError("Не получено ни одного ключевого слова из Wordstat API.")

    df = pd.DataFrame(rows)

    # Удаляем дубликаты по (keyword, segment, product), суммируя impressions
    df = df.groupby(["keyword", "segment", "product"], as_index=False)["impressions"].sum()

    return df


# ------------------------------------------------------------------------------
# Функция сохранения данных
# ------------------------------------------------------------------------------
def save_wordstat_keywords(df: pd.DataFrame, path: Path) -> None:
    """
    Сохраняет DataFrame в CSV по указанному пути с колонками keyword, impressions, segment, product.

    Args:
        df: DataFrame с данными.
        path: объект Path или строка с путём к выходному файлу.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Убедимся, что колонки идут в правильном порядке
    column_order = ["keyword", "impressions", "segment", "product"]
    df[column_order].to_csv(path, index=False, encoding="utf-8")


# ------------------------------------------------------------------------------
# Точка входа
# ------------------------------------------------------------------------------
def main() -> None:
    try:
        df = collect_wordstat_keywords()
        save_wordstat_keywords(df, "data/wordstat_keywords.csv")
        print(f"Данные успешно сохранены в data/wordstat_keywords.csv")
    except RuntimeError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
    
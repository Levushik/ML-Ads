from __future__ import annotations

from typing import Optional
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.embedding_model import compute_relevance_score

# Константы
DEFAULT_MAX_DAYS = 180

# Российские праздники (месяц, день)
HOLIDAYS = [
    (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8),  # Новый год
    (2, 23),  # День защитника Отечества
    (3, 8),   # Международный женский день
    (5, 1), (5, 9),  # Праздник весны и труда, День Победы
    (6, 12),  # День России
    (11, 4),  # День народного единства
]

BASE_CTR_MIN = 0.01   # 1%
BASE_CTR_MAX = 0.03   # 3%
CTR_MIN = 0.001       # 0.1%
CTR_MAX = 0.15        # 15%


def generate_ad_data(
    ad_text: str,
    segment: str,
    product: str,
    max_days: Optional[int] = None,
) -> pd.DataFrame:
    """
    Генерирует синтетический временной ряд показов, кликов и CTR для одного объявления.

    Детерминизм обеспечивается через seed на основе текста объявления.
    Средний уровень CTR корректируется семантической релевантностью текста аудитории.

    Parameters
    ----------
    ad_text : str
        Текст объявления.
    segment : str
        Сегмент аудитории (например, "new_users").
    product : str
        Продукт (например, "credit_card").
    max_days : int, optional
        Максимальное количество дней в ряду. Если None, используется DEFAULT_MAX_DAYS.
        Фактическая длина не превышает число дней до конца текущего года.

    Returns
    -------
    pd.DataFrame
        Колонки: Date (datetime64[ns]), Impressions (int), Clicks (int), CTR (float, %).
    """
    # Фиксируем seed для воспроизводимости по тексту
    seed = hash(ad_text) % (2**32)
    np.random.seed(seed)

    # Определяем временной отрезок в пределах текущего года
    current_year = datetime.now().year
    first_day = date(current_year, 1, 1)
    last_day = date(current_year, 12, 31)

    days_in_year = (last_day - first_day).days
    start_offset = np.random.randint(0, days_in_year + 1)  # включительно, чтобы можно было начать с 31 декабря
    start_date = first_day + timedelta(days=start_offset)

    days_until_end = (last_day - start_date).days + 1
    if max_days is None:
        max_days = DEFAULT_MAX_DAYS
    actual_days = min(max_days, days_until_end)

    date_list = [start_date + timedelta(days=i) for i in range(actual_days)]

    # Генерация показов
    mean_impressions = np.random.uniform(3000, 40000)
    impressions = np.random.poisson(lam=mean_impressions, size=actual_days).astype(float)

    # Праздничный буст
    holiday_indices = [i for i, d in enumerate(date_list) if (d.month, d.day) in HOLIDAYS]
    if holiday_indices:
        boost = np.random.uniform(1.5, 2.5, size=len(holiday_indices))
        impressions[holiday_indices] *= boost

    # Случайный шум и округление
    noise = np.random.normal(1.0, 0.1, size=actual_days)
    impressions *= noise
    impressions = np.maximum(impressions, 10).astype(int)

    # Расчёт целевого CTR на основе семантической релевантности
    base_ctr = np.random.uniform(BASE_CTR_MIN, BASE_CTR_MAX)
    similarity = compute_relevance_score(ad_text, segment, product)  # от -1 до 1

    similarity_factor = 1.0 + similarity
    if similarity < 0:
        similarity_factor *= 0.5  # дополнительный штраф для негативной релевантности

    target_ctr = base_ctr * similarity_factor
    target_ctr = float(np.clip(target_ctr, CTR_MIN, CTR_MAX))

    # Генерация дневных вероятностей клика (бета-распределение)
    phi = np.random.uniform(50, 150)
    alpha = target_ctr * phi
    beta_val = (1 - target_ctr) * phi
    daily_ctr_probs = np.random.beta(alpha, beta_val, size=actual_days)

    # Клики и итоговый CTR
    clicks = np.random.binomial(impressions, daily_ctr_probs)
    ctr_percent = clicks / impressions * 100

    # Сборка DataFrame
    df = pd.DataFrame({
        'Date': date_list,
        'Impressions': impressions,
        'Clicks': clicks,
        'CTR': ctr_percent
    })
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def generate_dataset_for_ads(
    ads_df: pd.DataFrame,
    max_days: Optional[int] = None,
) -> pd.DataFrame:
    """
    Генерирует синтетические временные ряды для всех объявлений из входного DataFrame.

    Для каждой строки ads_df вызывается generate_ad_data, после чего к результату
    добавляются столбцы ad_id, segment, product, source из исходной строки.

    Parameters
    ----------
    ads_df : pd.DataFrame
        Должен содержать колонки: ad_id, ad_text, segment, product, source.
    max_days : int, optional
        Пробрасывается в generate_ad_data.

    Returns
    -------
    pd.DataFrame
        Объединённый набор данных с колонками:
        Date, Impressions, Clicks, CTR, ad_id, segment, product, source.

    Raises
    ------
    ValueError
        Если в ads_df отсутствуют обязательные колонки.
    """
    required_columns = {'ad_id', 'ad_text', 'segment', 'product', 'source'}
    if not required_columns.issubset(ads_df.columns):
        missing = required_columns - set(ads_df.columns)
        raise ValueError(f"Входной DataFrame не содержит обязательные колонки: {missing}")

    all_dfs = []
    for _, row in ads_df.iterrows():
        ad_df = generate_ad_data(
            ad_text=row['ad_text'],
            segment=row['segment'],
            product=row['product'],
            max_days=max_days,
        )
        # Добавляем мета‑информацию об объявлении
        ad_df['ad_id'] = row['ad_id']
        ad_df['segment'] = row['segment']
        ad_df['product'] = row['product']
        ad_df['source'] = row['source']
        all_dfs.append(ad_df)

    if not all_dfs:
        return pd.DataFrame(columns=[
            'Date', 'Impressions', 'Clicks', 'CTR',
            'ad_id', 'segment', 'product', 'source'
        ])

    return pd.concat(all_dfs, ignore_index=True)

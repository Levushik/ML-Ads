# ML-Ads: Генерация и оценка рекламных креативов

ML-Ads — помогает генерировать и оценивать рекламные тексты для банковских продуктов:

- синтетически моделирует показы, клики и CTR;
- через эмбеддинги (BGE) меряет релевантность текста к спросу из Wordstat;
- использует LLM (Gemini) для генерации новых креативов;
- выдаёт отчёты (CSV, графики) и краткий консольный summary.

***

## 1. Идея и пайплайн

Цель проекта — показать, как можно собрать «ассистента маркетолога» без реальных логов:

1. **Базовые креативы** берутся из `data/ads_seed.csv`.  
2. **Синтетический генератор** создаёт временные ряды показов/кликов/CTR.  
3. **Эмбеддинги BGE** вычисляют `relevance_score` — насколько текст объявления похож на популярные запросы по продукту (из Wordstat).  
4. **Analytics** строит фичи и интегральный `score` для каждого креатива.  
5. **LLM (Gemini)** по топ‑креативам и ключевым словам из Wordstat генерирует новые тексты.  
6. Второй проход синтетики и аналитики сравнивает **manual vs generated**.

Результат: рейтинги объявлений, новые LLM‑креативы и визуализации зависимости CTR/score от релевантности.

***

## 2. Структура проекта

```text
ML-Ads/
├── data/
│   ├── ads_seed.csv              # базовые объявления
│   └── wordstat_keywords.csv     # фразы и частотности из Wordstat
├── models/
│   └── bge-m3/                   # локально сохранённая модель эмбеддингов
├── reports/
│   ├── ads_scored.csv            # все объявления с фичами и score
│   ├── ads_top.csv               # топы по продуктам
│   ├── ctr_distribution.png
│   ├── score_vs_len.png
│   ├── score_vs_relevance.png
│   └── ctr_vs_relevance.png
├── src/
│   ├── config.py                 # пути и базовые настройки
│   ├── io_utils.py               # загрузка ads_seed и др.
│   ├── synthetic_generator.py    # синтетические временные ряды
│   ├── embedding_model.py        # BGE + relevance_score по Wordstat
│   ├── analytics.py              # агрегаты, фичи, финальный score
│   ├── reporting.py              # сохранение таблиц и графиков
│   └── llm_pipeline.py           # генерация креативов LLM + second pass
├── scripts/
│   └── fetch_wordstat.py         # (опционально) выгрузка Wordstat
├── mvp_pipeline.py               # основной сценарий, запускает весь пайплайн
└── README.md
```

***

## 3. Установка и подготовка

### Зависимости

```bash
pip install -r requirements.txt
```

Минимально нужны:

- `pandas`, `numpy`, `matplotlib`
- `sentence-transformers`
- клиент Gemini (`google-generativeai` или аналог)
- `python-dotenv` (если читаются ключи из `.env`)

### Модель эмбеддингов (BGE)

Один раз скачайте и сохраните модель локально:

```python
from sentence_transformers import SentenceTransformer
import os

os.makedirs("models/bge-m3", exist_ok=True)

model = SentenceTransformer("deepvk/USER-bge-m3")
model.save("models/bge-m3")
```

В `src/embedding_model.py`:

```python
_MODEL_NAME = "models/bge-m3"
```

### Данные

`data/ads_seed.csv` — базовые объявления:

```csv
ad_id,ad_text,segment,product,source
1,"Кредитная карта с кешбэком до 10%",all,credit_card,manual
2,"Верните до 15% с каждой покупки",all,credit_card,manual
3,"Низкая ставка по кредиту без скрытых платежей",all,credit,manual
4,"Откройте вклад под высокий процент уже сегодня",all,deposit,manual
5,"Надёжный вклад для сохранения ваших сбережений",all,deposit,manual
```

`data/wordstat_keywords.csv` — фразы из Wordstat:

```csv
keyword,impressions,segment,product
вклады,4419798,all,deposit
банки вклады,1008404,all,deposit
вклады на сегодня,824761,all,deposit
проценты по вкладам,586511,all,deposit
кредит,6108508,all,credit
взять кредит,656128,all,credit
кредит в банке,507651,all,credit
кредит онлайн,260079,all,credit
кредитные карты,1097624,all,credit_card
кредитные карты банков,222453,all,credit_card
кредитная карта банки,222451,all,credit_card
кредитная карта сбербанк,154446,all,credit_card
```

Здесь `segment` и `product` совпадают с колонками в `ads_seed.csv`, чтобы релевантность считалась корректно.

### Ключи LLM (Gemini)

В `.env` или переменные окружения:

```env
GEMINI_API_KEY=your_key_here
```

`llm_pipeline.py` должен читать этот ключ и инициализировать клиента.

***

## 4. Запуск пайплайна

Из корня проекта:

```bash
python mvp_pipeline.py
```

Параметры по умолчанию внутри `run_pipeline`:

- `top_n=5` — количество топ‑креативов по продукту/сегменту;
- `use_llm=True` — включает второй проход с LLM.

Высокоуровневые шаги:

1. Загрузка `ads_seed.csv`.  
2. Генерация синтетических временных рядов (`generate_dataset_for_ads`).  
3. Агрегация и фичи (`aggregate_metrics`, `add_text_features`), включая:
   - суммарные показы/клики;
   - средний CTR;
   - длину текста и простые текстовые признаки;
   - `relevance_score` — косинусное сходство к топ‑фразам Wordstat для `(segment, product)`.  
4. Финальный `score` (`compute_score`) и выбор топов (`select_top_by_segment_product`).  
5. Генерация LLM‑кандидатов (`build_generated_ads`) и второй проход (`run_second_pass`).  
6. Сохранение отчётов и графиков (`reporting.py`).  
7. Краткий вывод по LLM‑креативам в консоль (`print_llm_summary`).

***

## 5. Выходные артефакты

### Консоль

После успешного запуска вы увидите блок:

```text
=== LLM-generated creatives (top by product) ===

Product: credit_card
- ...текст объявления...  | score=3.10, relevance=0.75, mean CTR=2.80%
...
```

Это топ‑N новых креативов (`source=generated`) по каждому продукту.

### CSV

В директории `reports/`:

- `ads_scored.csv` — все объявления (manual + generated) с фичами:

  - `ad_id, ad_text, segment, product, source`
  - `impressions_total, clicks_total, ctr_mean`
  - `text_len_chars, relevance_score, score`
  - и другие служебные поля.

- `ads_top.csv` — топ‑креативы по `(segment, product)`.

### Графики

В `reports/`:

- `ctr_distribution.png` — распределение synthetic CTR.  
- `score_vs_len.png` — зависимость score от длины текста.  
- `score_vs_relevance.png` — зависимость score от релевантности к Wordstat.  
- `ctr_vs_relevance.png` — зависимость среднего CTR от релевантности.

***

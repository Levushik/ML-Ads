from __future__ import annotations

import pandas as pd

from src.synthetic_generator import generate_dataset_for_ads
from src.analytics import (
    aggregate_metrics,
    add_text_features,
    compute_score,
    select_top_by_segment_product,
)
from src.generation import generate_texts_for_segment_product


def build_generated_ads(
    ads_df: pd.DataFrame,
    top_df: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Generate new ad texts for each unique (segment, product) pair present in top_df.

    For each pair, calls generate_texts_for_segment_product to obtain up to `top_n`
    new texts. Creates a new DataFrame with unique ad_ids, the generated texts,
    the corresponding segment and product, and source='generated'.

    Parameters
    ----------
    ads_df : pd.DataFrame
        Original advertisements DataFrame. Must contain at least columns:
        ad_id, ad_text, segment, product, source.
    top_df : pd.DataFrame
        Top-performing ads from the first pass. Must contain columns:
        ad_text, segment, product (score is optional).
    top_n : int, default=5
        Number of new texts to generate per (segment, product) pair.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        ad_id, ad_text, segment, product, source.
        If no generation is possible, returns an empty DataFrame with the same columns.
    """
    # Define the required output columns
    columns = ["ad_id", "ad_text", "segment", "product", "source"]

    # If top_df is empty, return empty DataFrame
    if top_df.empty:
        return pd.DataFrame(columns=columns)

    # Collect unique (segment, product) pairs
    unique_pairs = top_df[["segment", "product"]].drop_duplicates()

    # Determine the starting ad_id
    if "ad_id" in ads_df.columns and not ads_df["ad_id"].isnull().all():
        # If ads_df contains ad_id, take max + 1, handle potential missing values
        max_id = ads_df["ad_id"].max()
        if pd.isna(max_id):
            next_ad_id = 1
        else:
            next_ad_id = int(max_id) + 1
    else:
        next_ad_id = 1

    records = []

    for _, row in unique_pairs.iterrows():
        segment = row["segment"]
        product = row["product"]

        # Generate texts for this pair
        new_texts = generate_texts_for_segment_product(
            top_df=top_df,
            segment=segment,
            product=product,
            n=top_n,
            max_examples=top_n,
        )

        # If generation returned nothing (e.g., empty list or None), skip
        if not new_texts:
            continue

        for text in new_texts:
            records.append(
                {
                    "ad_id": next_ad_id,
                    "ad_text": text,
                    "segment": segment,
                    "product": product,
                    "source": "generated",
                }
            )
            next_ad_id += 1

    # If no records were created, return empty DataFrame
    if not records:
        return pd.DataFrame(columns=columns)

    # Build the final DataFrame
    generated_df = pd.DataFrame(records)
    # Ensure column order
    generated_df = generated_df[columns]

    return generated_df


def run_second_pass(
    ads_df_extended: pd.DataFrame,
    top_n: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute the second pass of the MVP pipeline on an extended set of ads.

    The function:
        - Generates synthetic time series for all ads in ads_df_extended.
        - Aggregates metrics, adds text features, computes scores.
        - Selects the top-N ads per (segment, product).

    Parameters
    ----------
    ads_df_extended : pd.DataFrame
        DataFrame containing both original and generated ads.
        Must have at least columns: ad_id, ad_text, segment, product, source.
    top_n : int, default=5
        Number of top ads to select per (segment, product).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        A tuple containing:
            - ad_ts_ext: synthetic time series for the extended ads.
            - scored_ext: scored DataFrame with all features and scores.
            - top_ext: top-N ads per (segment, product) from the extended set.
    """
    # Generate synthetic time series
    ad_ts_ext = generate_dataset_for_ads(ads_df_extended)

    # Aggregate metrics per ad
    agg_ext = aggregate_metrics(ad_ts_ext)

    # Add text‑based features
    features_ext = add_text_features(agg_ext, ads_df_extended)

    # Compute final score
    scored_ext = compute_score(features_ext)

    # Select top ads per segment/product
    top_ext = select_top_by_segment_product(scored_ext, top_n=top_n)

    return ad_ts_ext, scored_ext, top_ext


def print_llm_summary(
    scored_df: pd.DataFrame,
    top_n: int = 3,
) -> None:
    """
    Печатает в консоль короткий отчёт по LLM‑креативам:
    топ-N объявлений с source == 'generated' по каждому продукту.

    Ожидается, что в scored_df есть колонки:
    - ad_text: текст объявления;
    - product: идентификатор продукта;
    - segment: сегмент аудитории (необязательно использовать в выводе);
    - source: тип источника ('manual', 'generated', ...);
    - score: итоговый скор;
    - relevance_score: семантическая релевантность (опционально);
    - ctr_mean: средний CTR в процентах (опционально).
    """
    # Отфильтровать только сгенерированные объявления
    mask = scored_df["source"] == "generated"
    generated = scored_df[mask]

    # Если нет сгенерированных
    if generated.empty:
        print("No LLM-generated creatives to show.")
        return

    # Отсортировать по product и score (по убыванию)
    generated = generated.sort_values(
        ["product", "score"], ascending=[True, False]
    )

    print("\n=== LLM-generated creatives (top by product) ===")

    # Для каждого продукта вывести top_n записей
    for product, group in generated.groupby("product"):
        print(f"\nProduct: {product}")
        group_top = group.head(top_n)

        for _, row in group_top.iterrows():
            text = row["ad_text"]
            score = row["score"]
            rel = row.get("relevance_score", None)
            ctr = row.get("ctr_mean", None)

            line = f"- {text}  | score={score:.2f}"
            if rel is not None:
                line += f", relevance={rel:.2f}"
            if ctr is not None:
                line += f", mean CTR={ctr:.2f}%"
            print(line)
            
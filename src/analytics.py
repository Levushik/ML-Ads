from __future__ import annotations

import numpy as np
import pandas as pd

from src.embedding_model import compute_relevance_score


# Constants for scoring (can be adjusted)
_CTR_WEIGHT = 0.5
_REL_WEIGHT = 0.3
_LEN_WEIGHT = 0.2

_PERCENT_BONUS = 0.02
_DIGIT_BONUS = 0.01
_EXCLAM_BONUS_PER_EXCLAM = 0.01
_MAX_EXCLAM_BONUS = 0.1

# Length preferences (characters)
_IDEAL_LEN_LOW = 25
_IDEAL_LEN_HIGH = 45
_LEN_PENALTY_RATE = 0.005          # penalty per character outside ideal range
_MAX_LEN_PENALTY = 0.3              # clip length quality at 1 - max_penalty


def aggregate_metrics(ad_ts: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate time‑series data per ad.

    Parameters
    ----------
    ad_ts : pd.DataFrame
        Must contain columns: Impressions, Clicks, CTR, ad_id, segment, product, source.

    Returns
    -------
    pd.DataFrame
        One row per ad with columns:
        ad_id, segment, product, source,
        impressions_sum, clicks_sum, ctr_mean, ctr_median.
    """
    grouped = ad_ts.groupby(['ad_id', 'segment', 'product', 'source'], as_index=False)
    agg_df = grouped.agg(
        impressions_sum=('Impressions', 'sum'),
        clicks_sum=('Clicks', 'sum'),
        ctr_mean=('CTR', 'mean'),
        ctr_median=('CTR', 'median')
    )
    # Ensure column order as expected downstream
    return agg_df[['ad_id', 'segment', 'product', 'source',
                   'impressions_sum', 'clicks_sum', 'ctr_mean', 'ctr_median']]


def add_text_features(agg: pd.DataFrame, ads_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge aggregated metrics with ad texts and compute text‑based features.

    Parameters
    ----------
    agg : pd.DataFrame
        Result of aggregate_metrics (one row per ad).
    ads_df : pd.DataFrame
        Original ads data; must contain at least ad_id and ad_text.

    Returns
    -------
    pd.DataFrame
        Augmented DataFrame with columns:
        - all columns from agg
        - ad_text
        - text_len_chars (int)
        - has_percent_sign (int: 1 if '%' in text)
        - has_digit (int: 1 if any digit)
        - num_exclamation_marks (int)
        - relevance_score (float)
    """
    # Keep only necessary columns from ads_df to avoid duplication
    ads_subset = ads_df[['ad_id', 'ad_text']].copy()

    # Inner join on ad_id – each ad in agg must exist in ads_df
    merged = pd.merge(agg, ads_subset, on='ad_id', how='inner')

    # Fill missing text with empty string for safe processing
    text_series = merged['ad_text'].fillna('')

    # Basic text features
    merged['text_len_chars'] = text_series.str.len()
    merged['has_percent_sign'] = text_series.str.contains('%', na=False).astype(int)
    merged['has_digit'] = text_series.str.contains(r'\d', na=False).astype(int)
    merged['num_exclamation_marks'] = text_series.str.count('!')

    # Compute semantic relevance for each row
    merged['relevance_score'] = merged.apply(
        lambda row: compute_relevance_score(
            row['ad_text'] if pd.notna(row['ad_text']) else '',
            row['segment'],
            row['product']
        ),
        axis=1
    )

    return merged


def compute_score(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a composite score based on CTR, relevance, length, and simple text bonuses.

    The score is higher for ads with:
    - higher CTR
    - higher relevance to segment/product
    - text length close to the ideal range [25, 45] characters
    - presence of '%', digits, or exclamation marks (small bonuses)

    Parameters
    ----------
    features_df : pd.DataFrame
        Output of add_text_features; must contain:
        ctr_mean, relevance_score, text_len_chars, has_percent_sign, has_digit,
        num_exclamation_marks.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with an additional column 'score' (float).
    """
    df = features_df.copy()

    # Component 1: CTR (assumed to be in [0,1] range)
    ctr_comp = df['ctr_mean']

    # Component 2: relevance mapped from [-1,1] to [0,1]
    rel_comp = (df['relevance_score'] + 1.0) / 2.0

    # Component 3: length quality – penalty for deviation from ideal range
    len_deviation_low = (df['text_len_chars'] - _IDEAL_LEN_LOW).clip(lower=0)
    len_deviation_high = (_IDEAL_LEN_HIGH - df['text_len_chars']).clip(lower=0)
    # total deviation in characters
    total_deviation = len_deviation_low + len_deviation_high
    # linear penalty, clipped to avoid negative quality
    len_quality = 1.0 - _LEN_PENALTY_RATE * total_deviation
    len_quality = len_quality.clip(lower=1.0 - _MAX_LEN_PENALTY, upper=1.0)

    # Small bonuses for useful text patterns
    bonus = (_PERCENT_BONUS * df['has_percent_sign'] +
             _DIGIT_BONUS * df['has_digit'] +
             np.minimum(df['num_exclamation_marks'] * _EXCLAM_BONUS_PER_EXCLAM,
                        _MAX_EXCLAM_BONUS))

    # Weighted sum of main components + bonus
    df['score'] = (_CTR_WEIGHT * ctr_comp +
                   _REL_WEIGHT * rel_comp +
                   _LEN_WEIGHT * len_quality +
                   bonus)

    return df


def select_top_by_segment_product(scored_df: pd.DataFrame,
                                   top_n: int = 5) -> pd.DataFrame:
    """
    For each (segment, product) pair keep at most top_n rows with highest score.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Must contain columns: segment, product, score.
    top_n : int, default 5
        Number of top records to keep per segment‑product pair.

    Returns
    -------
    pd.DataFrame
        Subset of scored_df with at most top_n rows per group,
        sorted by segment, product, and descending score.
    """
    # Sort globally to ensure consistent order within groups
    sorted_df = scored_df.sort_values(
        ['segment', 'product', 'score'],
        ascending=[True, True, False]
    )

    # Take first top_n rows per group
    top_df = sorted_df.groupby(['segment', 'product']).head(top_n).reset_index(drop=True)

    return top_df

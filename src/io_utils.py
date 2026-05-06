import pandas as pd
from src.config import paths

def load_ads_seed(path: str | None = None) -> pd.DataFrame:
    """
    Load ads seed data from a CSV file.

    Reads the CSV file located at `path` (or at `paths.ads_seed` if `path` is None)
    and validates that it contains the required columns: ad_id, ad_text, segment, product.
    If the 'source' column is missing, it is added with the default value "manual".

    Args:
        path: Path to the CSV file. If None, `paths.ads_seed` from config is used.

    Returns:
        pd.DataFrame: DataFrame containing the ads seed data with columns:
            ad_id (int), ad_text (str), segment (str), product (str), source (str).

    Raises:
        ValueError: If any of the required columns are missing from the CSV.
        FileNotFoundError: If the file does not exist (propagated from pandas).
    """
    if path is None:
        path = paths.ads_seed

    df = pd.read_csv(path)

    required_columns = ['ad_id', 'ad_text', 'segment', 'product']
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if 'source' not in df.columns:
        df['source'] = 'manual'

    return df

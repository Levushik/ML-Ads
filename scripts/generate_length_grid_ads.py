import pandas as pd
from pathlib import Path

def generate_length_grid_ads() -> pd.DataFrame:
    """
    Генерирует DataFrame с рекламными текстовками разной длины.
    Длины: 15, 20, 25, 30, 35, 40, 45. По 3 варианта на каждую длину.
    """
    lengths = range(15, 46, 5)          # 15, 20, 25, 30, 35, 40, 45
    variants_per_length = 3
    rows = []
    ad_id = 1

    segment = "new_users"
    product = "length_test"
    source = "auto_length_grid"

    for length in lengths:
        for i in range(variants_per_length):
            ad_text = f"Текст длиной ~{length} символов, вариант #{i+1}"
            rows.append({
                "ad_id": ad_id,
                "ad_text": ad_text,
                "segment": segment,
                "product": product,
                "source": source
            })
            ad_id += 1

    return pd.DataFrame(rows)

if __name__ == "__main__":

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df = generate_length_grid_ads()
    target_path = data_dir / "ads_seed.csv"
    df.to_csv(target_path, index=False)
    print(f"Saved {len(df)} ads to {target_path}")

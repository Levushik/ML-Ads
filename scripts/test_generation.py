import pandas as pd
from src.generation import generate_texts_for_segment_product

def main() -> None:
    data = [
        {
            "ad_id": 1,
            "ad_text": "Кредитная карта с кешбэком до 10%",
            "segment": "new_users",
            "product": "credit_card",
            "source": "manual",
            "score": 7.0,
        },
        {
            "ad_id": 2,
            "ad_text": "Верните до 15% с каждой покупки",
            "segment": "new_users",
            "product": "credit_card",
            "source": "manual",
            "score": 8.0,
        },
    ]
    top_df = pd.DataFrame(data)

    texts = generate_texts_for_segment_product(
        top_df=top_df,
        segment="new_users",
        product="credit_card",
        n=5,
        max_examples=2,
    )

    print("Generated texts:")
    for i, t in enumerate(texts, start=1):
        print(f"{i}. {t}")

if __name__ == "__main__":
    main()

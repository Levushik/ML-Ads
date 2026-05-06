import pandas as pd

from src.config import paths
from src.io_utils import load_ads_seed
from src.synthetic_generator import generate_dataset_for_ads
from src.analytics import (
    aggregate_metrics,
    add_text_features,
    compute_score,
    select_top_by_segment_product,
)

from src.reporting import (
    save_tables,
    plot_ctr_distribution,
    plot_score_vs_len,
    plot_score_vs_relevance,
    plot_ctr_vs_relevance,
)


from src.llm_pipeline import build_generated_ads, run_second_pass, print_llm_summary


def run_pipeline(top_n: int = 5, use_llm: bool = True) -> None:
    # 1. Базовые объявления
    ads_df = load_ads_seed(paths.ads_seed)

    # 2. Базовая синтетика
    ad_ts = generate_dataset_for_ads(ads_df)

    # 3. Фичи
    agg = aggregate_metrics(ad_ts)
    features_df = add_text_features(agg, ads_df)

    # 4. Скоринг
    scored_df = compute_score(features_df)

    # 5. Топы по базе
    top_df = select_top_by_segment_product(scored_df, top_n=top_n)

    # 6. Базовые отчёты (как раньше)
    save_tables(scored_df, top_df, paths.reports_dir)
    plot_ctr_distribution(ad_ts, paths.reports_dir)
    plot_score_vs_len(scored_df, paths.reports_dir)
    plot_score_vs_relevance(scored_df, paths.reports_dir)
    plot_ctr_vs_relevance(scored_df, paths.reports_dir)


    # 7. Опциональный LLM‑второй проход
    if use_llm:
        generated_ads_df = build_generated_ads(ads_df=ads_df, top_df=top_df, top_n=top_n)

        if not generated_ads_df.empty:
            ads_df_extended = pd.concat([ads_df, generated_ads_df], ignore_index=True)

            ad_ts_ext, scored_ext, top_ext = run_second_pass(
                ads_df_extended=ads_df_extended,
                top_n=top_n,
            )

            save_tables(scored_ext, top_ext, paths.reports_dir)
            plot_ctr_distribution(ad_ts_ext, paths.reports_dir)
            plot_score_vs_len(scored_ext, paths.reports_dir)
            plot_score_vs_relevance(scored_ext, paths.reports_dir)
            plot_ctr_vs_relevance(scored_ext, paths.reports_dir)
            
            print_llm_summary(scored_ext, top_n=3)



    print("Pipeline finished. Check reports/ directory.")


if __name__ == "__main__":
    run_pipeline()

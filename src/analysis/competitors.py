from __future__ import annotations

import pandas as pd


def map_provider(provider: str) -> str:
    match provider:
        case "serp_api_chatgpt":
            return "chatgpt"
        case "deepseek_api":
            return "deepseek"
        case "trend_scraper_gemini":
            return "gemini"
        case "serp_api_gaio":
            return "gaio"
        case "serp_api_perplexity":
            return "perplexity"
        case _:
            return "unknown"


def normalize_brand_names(df: pd.DataFrame, brand_col: str = "brand") -> pd.Series:
    local_df = df.copy()
    brands = local_df[brand_col].dropna().unique().tolist()

    def is_word_subset(shorter: str, longer: str) -> bool:
        shorter_words = set(shorter.lower().split())
        longer_words = set(longer.lower().split())
        return shorter_words.issubset(longer_words)

    parent_map: dict[str, str] = {}
    for brand in sorted(brands, key=len):
        matched = False
        for existing in list(parent_map.keys()):
            if is_word_subset(existing, brand) or is_word_subset(brand, existing):
                current_root = parent_map[existing]
                new_root = min(current_root, brand, key=len)
                parent_map[existing] = new_root
                parent_map[brand] = new_root
                matched = True
                break
        if not matched:
            parent_map[brand] = brand

    return local_df[brand_col].map(lambda x: parent_map.get(x, x))


def find_competitors(absa_df: pd.DataFrame, target_brand: str, top_n: int = 10) -> pd.DataFrame:
    target_runs = set(absa_df[absa_df["brand_normalized"] == target_brand]["run_id"].unique())

    co_occurrence = (
        absa_df[absa_df["run_id"].isin(target_runs) & (absa_df["brand_normalized"] != target_brand)]
        .groupby("brand_normalized")["run_id"]
        .nunique()
        .rename("co_occurrence")
    )

    target_groups = set(absa_df[absa_df["brand_normalized"] == target_brand]["product_group"].unique())

    product_overlap = (
        absa_df[absa_df["product_group"].isin(target_groups) & (absa_df["brand_normalized"] != target_brand)]
        .groupby("brand_normalized")["product_group"]
        .nunique()
        .rename("product_group_overlap")
    )

    result = pd.concat([co_occurrence, product_overlap], axis=1).fillna(0)

    for col in result.columns:
        max_val = result[col].max()
        if max_val > 0:
            result[col] = result[col] / max_val

    result["competitor_score"] = result["co_occurrence"] * 0.5 + result["product_group_overlap"] * 0.5

    return result.sort_values("competitor_score", ascending=False).head(top_n)

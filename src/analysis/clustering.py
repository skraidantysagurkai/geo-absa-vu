from __future__ import annotations

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


def cluster_aspects(
    aspects: list[str],
    n_clusters: int,
    model: SentenceTransformer,
    random_state: int = 42,
) -> dict[str, int]:
    embeddings = model.encode(aspects, show_progress_bar=True)
    embeddings = normalize(embeddings)
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = kmeans.fit_predict(embeddings)
    return dict(zip(aspects, labels.tolist(), strict=False))


def name_clusters(df: pd.DataFrame, cluster_col: str, aspect_col: str) -> dict[int, str]:
    return df.groupby(cluster_col)[aspect_col].agg(lambda x: x.value_counts().index[0]).to_dict()


def find_optimal_clusters(
    aspects: list[str],
    model: SentenceTransformer,
    k_range: range = range(2, 15),
    random_state: int = 42,
) -> tuple[list[float], list[float]]:
    embeddings = model.encode(aspects, show_progress_bar=False)
    embeddings = normalize(embeddings)

    inertias: list[float] = []
    silhouettes: list[float] = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = km.fit_predict(embeddings)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(embeddings, labels))

    return inertias, silhouettes

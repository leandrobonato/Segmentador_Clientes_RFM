"""Pré-processamento e clusterização (K-Means e DBSCAN) das features RFM."""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.config import (
    FINAL_K,
    K_RANGE,
    KMEANS_MODEL_PATH,
    MODELS_DIR,
    OUTLIER_CAP_PERCENTILE,
    PCA_COMPONENTS_CLUSTERING,
    RANDOM_STATE,
    RFM_FEATURE_COLUMNS,
    RFM_PATH,
    RFM_SEGMENTED_PATH,
    SCALER_PATH,
)

# Features com distribuição fortemente assimétrica (skew > 2): compressão
# log1p antes da padronização evita que outliers de gasto dominem a distância
# euclidiana usada por K-Means/DBSCAN.
LOG_TRANSFORM_COLUMNS = ["Frequency", "Monetary", "Avg_Ticket", "Std_Interval"]

PCA_MODEL_PATH = MODELS_DIR / "pca_model.joblib"

# Amostra usada no cálculo do silhouette score. Evita materializar a matriz
# de distâncias completa (~4300 x 4300), que causou MemoryError nesta
# máquina (RAM livre instável, entre ~0.6GB e ~12GB observados). Mantém o
# resultado estatisticamente estável (erro padrão pequeno) a um custo de
# memória previsível.
SILHOUETTE_SAMPLE_SIZE = 1000


def safe_silhouette_score(X: np.ndarray, labels, sample_size: int, random_state: int) -> float:
    """silhouette_score com retry: a RAM livre desta máquina oscila (já
    observado entre ~0.6GB e ~12GB dentro da mesma sessão), causando
    MemoryError transiente mesmo para amostras pequenas. Tenta de novo com
    uma pequena espera e, se persistir, reduz a amostra progressivamente."""
    sizes_to_try = [s for s in (sample_size, 500, 200, 50) if s <= min(sample_size, X.shape[0])] or [min(50, X.shape[0])]
    last_error = None
    for size in dict.fromkeys(sizes_to_try):
        for attempt in range(3):
            try:
                return silhouette_score(X, labels, sample_size=size, random_state=random_state)
            except MemoryError as exc:
                last_error = exc
                time.sleep(2)
    raise last_error


def cap_outliers(X: pd.DataFrame, columns: list[str], percentile: float) -> pd.DataFrame:
    X = X.copy()
    for col in columns:
        cap = X[col].quantile(percentile)
        X[col] = X[col].clip(upper=cap)
    return X


def preprocess_features(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler, PCA]:
    """Winsoriza outliers, aplica log1p nas features assimétricas, padroniza
    e projeta em componentes principais. Retorna o espaço PCA usado tanto
    para clusterização quanto para visualização 2D/3D."""
    X = rfm[RFM_FEATURE_COLUMNS].copy()
    X = cap_outliers(X, LOG_TRANSFORM_COLUMNS, OUTLIER_CAP_PERCENTILE)
    for col in LOG_TRANSFORM_COLUMNS:
        X[col] = np.log1p(X[col])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=PCA_COMPONENTS_CLUSTERING, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    return X_pca, scaler, pca


def evaluate_k_range(X: np.ndarray, k_range=K_RANGE) -> pd.DataFrame:
    """Calcula inércia (cotovelo) e silhouette score para cada K."""
    sample_size = min(SILHOUETTE_SAMPLE_SIZE, X.shape[0])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        sil = safe_silhouette_score(X, labels, sample_size=sample_size, random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


def fit_kmeans(X: np.ndarray, k: int) -> KMeans:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km.fit(X)
    return km


def estimate_dbscan_eps(X: np.ndarray, min_samples: int) -> np.ndarray:
    """Retorna as distâncias ao k-ésimo vizinho mais próximo (ordenadas),
    usadas no gráfico de k-distância para escolher eps."""
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors.fit(X)
    distances, _ = neighbors.kneighbors(X)
    k_distances = np.sort(distances[:, -1])
    return k_distances


def fit_dbscan(X: np.ndarray, eps: float, min_samples: int) -> DBSCAN:
    db = DBSCAN(eps=eps, min_samples=min_samples)
    db.fit(X)
    return db


def run(k: int = FINAL_K, save: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    rfm = pd.read_csv(RFM_PATH)
    X_pca, scaler, pca = preprocess_features(rfm)

    kmeans = fit_kmeans(X_pca, k)
    rfm["Cluster_KMeans"] = kmeans.labels_

    min_samples = 2 * PCA_COMPONENTS_CLUSTERING
    k_distances = estimate_dbscan_eps(X_pca, min_samples)
    eps = float(np.percentile(k_distances, 90))
    dbscan = fit_dbscan(X_pca, eps=eps, min_samples=min_samples)
    rfm["Cluster_DBSCAN"] = dbscan.labels_

    for i in range(X_pca.shape[1]):
        rfm[f"PC{i + 1}"] = X_pca[:, i]

    from src.segment_profiles import assign_personas
    rfm = assign_personas(rfm)

    if save:
        RFM_SEGMENTED_PATH.parent.mkdir(parents=True, exist_ok=True)
        rfm.to_csv(RFM_SEGMENTED_PATH, index=False)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(kmeans, KMEANS_MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
        joblib.dump(pca, PCA_MODEL_PATH)

    return rfm, X_pca


if __name__ == "__main__":
    rfm = pd.read_csv(RFM_PATH)
    X_pca, _, pca = preprocess_features(rfm)
    print(f"Variância explicada pelos {PCA_COMPONENTS_CLUSTERING} componentes: "
          f"{pca.explained_variance_ratio_.sum():.1%}")

    eval_df = evaluate_k_range(X_pca)
    print(eval_df)

    segmented, _ = run(k=FINAL_K)
    final_sil = safe_silhouette_score(
        X_pca, segmented["Cluster_KMeans"],
        sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(X_pca)), random_state=RANDOM_STATE,
    )
    print(f"\nK final = {FINAL_K} | Silhouette = {final_sil:.3f}")
    print(f"\nDistribuição K-Means (k={FINAL_K}):")
    print(segmented["Cluster_KMeans"].value_counts().sort_index())
    print("\nDistribuição DBSCAN:")
    print(segmented["Cluster_DBSCAN"].value_counts().sort_index())

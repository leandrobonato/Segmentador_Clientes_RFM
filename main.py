"""Orquestra o pipeline completo: limpeza -> RFM -> clusterização -> perfis -> gráficos."""
import json

import numpy as np

from src import clustering, data_prep, rfm_features, visualization
from src.config import FIGURES_DIR, K_RANGE, RANDOM_STATE, REPORTS_DIR
from src.segment_profiles import PERSONAS, segment_summary


def main():
    print("1/5 — Limpando transações...")
    transactions = data_prep.run()
    print(f"    {len(transactions):,} transações | {transactions['CustomerID'].nunique():,} clientes")

    print("2/5 — Construindo features RFM...")
    rfm = rfm_features.run()
    print(f"    {len(rfm):,} clientes com RFM calculado")

    print("3/5 — Avaliando K (cotovelo + silhouette) e clusterizando...")
    X_pca, scaler, pca = clustering.preprocess_features(rfm)
    eval_df = clustering.evaluate_k_range(X_pca, K_RANGE)

    segmented, X_pca = clustering.run(k=clustering.FINAL_K)
    final_sil = clustering.safe_silhouette_score(
        X_pca, segmented["Cluster_KMeans"],
        sample_size=min(clustering.SILHOUETTE_SAMPLE_SIZE, len(X_pca)),
        random_state=RANDOM_STATE,
    )
    print(f"    K={clustering.FINAL_K} | Silhouette={final_sil:.3f} | "
          f"Variância explicada (PCA)={pca.explained_variance_ratio_.sum():.1%}")

    min_samples = 2 * clustering.PCA_COMPONENTS_CLUSTERING
    k_distances = clustering.estimate_dbscan_eps(X_pca, min_samples)
    eps = float(np.percentile(k_distances, 90))
    n_dbscan_clusters = segmented["Cluster_DBSCAN"].nunique() - (1 if -1 in segmented["Cluster_DBSCAN"].values else 0)
    n_noise = int((segmented["Cluster_DBSCAN"] == -1).sum())
    print(f"    DBSCAN: {n_dbscan_clusters} clusters | {n_noise} pontos de ruído (eps={eps:.2f})")

    print("4/5 — Gerando gráficos...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = segment_summary(segmented)

    visualization.plot_elbow_silhouette(eval_df, chosen_k=clustering.FINAL_K)
    visualization.plot_pca_scatter(segmented)
    visualization.plot_radar_charts(summary)
    visualization.plot_dbscan_kdistance(k_distances, eps)
    visualization.plot_revenue_by_segment(summary)
    print(f"    Figuras salvas em {FIGURES_DIR}")

    print("5/5 — Salvando métricas e resumo de segmentos...")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "n_customers": int(len(rfm)),
        "n_transactions": int(len(transactions)),
        "k_final": clustering.FINAL_K,
        "silhouette_kmeans": round(float(final_sil), 4),
        "pca_variance_explained": round(float(pca.explained_variance_ratio_.sum()), 4),
        "dbscan_eps": round(eps, 4),
        "dbscan_min_samples": min_samples,
        "dbscan_n_clusters": int(n_dbscan_clusters),
        "dbscan_n_noise": n_noise,
        "elbow_silhouette_by_k": eval_df.round(4).to_dict(orient="records"),
    }
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    summary.to_csv(REPORTS_DIR / "segment_summary.csv")

    print("\nResumo por segmento:")
    print(summary[["Clientes", "% da Base", "% da Receita"]])

    print("\nPipeline concluído.")
    return segmented, summary, metrics


if __name__ == "__main__":
    main()

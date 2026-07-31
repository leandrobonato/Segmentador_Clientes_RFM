"""Gráficos do projeto: elbow/silhouette, PCA 2D, radar charts, k-distância
(DBSCAN) e receita por segmento. Todas as figuras são salvas em
reports/figures/ como PNG para uso no README e nos relatórios."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR

# Paleta categórica fixa — uma cor por persona, nunca reciclada, para que a
# mesma persona tenha sempre a mesma cor em todos os gráficos do projeto.
PERSONA_COLORS = {
    "VIP": "#2a78d6",
    "Frequentes": "#1baf7a",
    "Grandes Compradores": "#4a3aa7",
    "Novos": "#008300",
    "Dormentes": "#e34948",
}
PERSONA_ORDER = ["VIP", "Frequentes", "Grandes Compradores", "Novos", "Dormentes"]

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e3e2dd"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_PRIMARY,
    "text.color": TEXT_PRIMARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def plot_elbow_silhouette(eval_df: pd.DataFrame, chosen_k: int, save: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    ax.plot(eval_df["k"], eval_df["inertia"], marker="o", color=PERSONA_COLORS["VIP"], linewidth=2)
    ax.axvline(chosen_k, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.set_xlabel("Número de clusters (K)")
    ax.set_ylabel("Inércia")
    ax.set_title("Método do Cotovelo")
    clean_axes(ax)

    ax = axes[1]
    ax.plot(eval_df["k"], eval_df["silhouette"], marker="o", color=PERSONA_COLORS["Grandes Compradores"], linewidth=2)
    ax.axvline(chosen_k, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label=f"K escolhido = {chosen_k}")
    ax.set_xlabel("Número de clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Score por K")
    ax.legend(frameon=False)
    clean_axes(ax)

    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "elbow_silhouette.png", dpi=150)
    return fig


def plot_pca_scatter(rfm: pd.DataFrame, save: bool = True):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for persona in PERSONA_ORDER:
        subset = rfm[rfm["Segmento"] == persona]
        ax.scatter(
            subset["PC1"], subset["PC2"],
            s=18, alpha=0.6, linewidths=0,
            color=PERSONA_COLORS[persona], label=f"{persona} (n={len(subset)})",
        )
    ax.set_xlabel("Componente Principal 1")
    ax.set_ylabel("Componente Principal 2")
    ax.set_title("Segmentos de Clientes — Projeção PCA (2D)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    clean_axes(ax)
    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "pca_clusters.png", dpi=150)
    return fig


def plot_radar_charts(summary: pd.DataFrame, save: bool = True):
    """Radar chart com as 5 features RFM normalizadas (0-1 dentro do
    próprio conjunto de segmentos), uma linha por persona."""
    features = ["Recency", "Frequency", "Monetary", "Avg_Ticket", "Std_Interval"]
    labels_pt = ["Recência", "Frequência", "Monetário", "Ticket Médio", "Regularidade"]

    norm = summary[features].copy()
    # Recência: menor é "melhor"/mais ativo — inverte para que o radar maior
    # sempre signifique "mais engajado", consistente com as demais features.
    norm["Recency"] = norm["Recency"].max() - norm["Recency"]
    norm = (norm - norm.min()) / (norm.max() - norm.min())

    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    for persona in PERSONA_ORDER:
        if persona not in norm.index:
            continue
        values = norm.loc[persona, features].tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, color=PERSONA_COLORS[persona], label=persona)
        ax.fill(angles, values, color=PERSONA_COLORS[persona], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_pt)
    ax.set_yticklabels([])
    ax.set_title("Perfil dos Segmentos (RFM normalizado)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), frameon=False, fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "radar_segments.png", dpi=150, bbox_inches="tight")
    return fig


def plot_dbscan_kdistance(k_distances: np.ndarray, eps: float, save: bool = True):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(k_distances, color=PERSONA_COLORS["VIP"], linewidth=2)
    ax.axhline(eps, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label=f"eps escolhido = {eps:.2f}")
    ax.set_xlabel("Pontos ordenados por distância")
    ax.set_ylabel("Distância ao k-ésimo vizinho")
    ax.set_title("Gráfico de k-distância (escolha do eps do DBSCAN)")
    ax.legend(frameon=False)
    clean_axes(ax)
    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "dbscan_kdistance.png", dpi=150)
    return fig


def plot_revenue_by_segment(summary: pd.DataFrame, save: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    order = [p for p in PERSONA_ORDER if p in summary.index]
    colors = [PERSONA_COLORS[p] for p in order]

    ax = axes[0]
    ax.bar(order, summary.loc[order, "% da Base"], color=colors, zorder=3)
    ax.set_ylabel("% dos clientes")
    ax.set_title("Distribuição de Clientes por Segmento")
    ax.tick_params(axis="x", rotation=25)
    clean_axes(ax)

    ax = axes[1]
    ax.bar(order, summary.loc[order, "% da Receita"], color=colors, zorder=3)
    ax.set_ylabel("% da receita")
    ax.set_title("Distribuição de Receita por Segmento")
    ax.tick_params(axis="x", rotation=25)
    clean_axes(ax)

    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "revenue_by_segment.png", dpi=150)
    return fig

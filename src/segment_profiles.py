"""Mapeia clusters de K-Means para os 5 perfis de negócio (personas RFM).

A atribuição é baseada em regras sobre as médias de cada cluster, não no
índice numérico do cluster (0, 1, 2...) — o rótulo que o K-Means atribui a
cada grupo é arbitrário e pode mudar entre execuções/seeds, então a
identificação da persona precisa ser robusta a isso.
"""
import pandas as pd

PERSONAS = {
    "VIP": {
        "emoji": "🏆",
        "descricao": "Alta frequência, alto valor, compra recente",
        "acao": "Programa de fidelidade, acesso antecipado a lançamentos, upsell",
    },
    "Dormentes": {
        "emoji": "💤",
        "descricao": "Não compram há muitos meses",
        "acao": "Campanha de reativação com desconto agressivo",
    },
    "Novos": {
        "emoji": "🌱",
        "descricao": "Primeira compra recente, ainda pouco histórico",
        "acao": "Onboarding, cupom de segunda compra",
    },
    "Grandes Compradores": {
        "emoji": "💰",
        "descricao": "Poucas compras, mas ticket médio muito alto",
        "acao": "Atendimento consultivo, cross-sell de itens premium",
    },
    "Frequentes": {
        "emoji": "🛒",
        "descricao": "Muitas compras de valor baixo/médio",
        "acao": "Programa de pontos, bundles para aumentar ticket médio",
    },
}


def assign_personas(rfm: pd.DataFrame, cluster_col: str = "Cluster_KMeans") -> pd.DataFrame:
    """Recebe o DataFrame RFM segmentado e retorna uma cópia com a coluna
    'Segmento' contendo o nome da persona de negócio para cada cluster."""
    rfm = rfm.copy()
    stats = rfm.groupby(cluster_col).agg(
        Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"),
        Monetary=("Monetary", "mean"),
        Avg_Ticket=("Avg_Ticket", "mean"),
        Tenure_Days=("Tenure_Days", "mean"),
    )

    remaining = set(stats.index)
    mapping: dict[int, str] = {}

    # VIP: melhor combinação de frequência+valor altos e recência baixa.
    z = (stats.rank() - stats.rank().mean()) / stats.rank().std()
    score_vip = z["Frequency"] + z["Monetary"] - z["Recency"]
    vip_cluster = score_vip.loc[list(remaining)].idxmax()
    mapping[vip_cluster] = "VIP"
    remaining.discard(vip_cluster)

    # Dormentes: maior recência (mais tempo sem comprar) entre os restantes.
    dormant_cluster = stats.loc[list(remaining), "Recency"].idxmax()
    mapping[dormant_cluster] = "Dormentes"
    remaining.discard(dormant_cluster)

    # Novos: menor tenure (cliente mais recente na base) entre os restantes.
    new_cluster = stats.loc[list(remaining), "Tenure_Days"].idxmin()
    mapping[new_cluster] = "Novos"
    remaining.discard(new_cluster)

    # Grandes Compradores: maior ticket médio entre os restantes.
    big_spender_cluster = stats.loc[list(remaining), "Avg_Ticket"].idxmax()
    mapping[big_spender_cluster] = "Grandes Compradores"
    remaining.discard(big_spender_cluster)

    # Frequentes: o que sobrar.
    for c in remaining:
        mapping[c] = "Frequentes"

    rfm["Segmento"] = rfm[cluster_col].map(mapping)
    return rfm


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    """Tabela-resumo por segmento: tamanho, % da base e médias RFM."""
    cols = ["Recency", "Frequency", "Monetary", "Avg_Ticket", "Std_Interval", "Tenure_Days"]
    summary = rfm.groupby("Segmento")[cols].mean().round(1)
    summary["Clientes"] = rfm["Segmento"].value_counts()
    summary["% da Base"] = (summary["Clientes"] / len(rfm) * 100).round(1)
    summary["Receita Total"] = rfm.groupby("Segmento")["Monetary"].sum().round(2)
    summary["% da Receita"] = (summary["Receita Total"] / rfm["Monetary"].sum() * 100).round(1)
    return summary.sort_values("Receita Total", ascending=False)

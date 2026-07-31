"""Gera notebooks/01_eda_e_modelagem.ipynb via nbformat. Roda uma única vez;
não faz parte do pipeline de produção."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# Segmentador de Clientes (RFM) — EDA e Modelagem

**Negócio:** uma empresa de varejo online quer segmentar sua base de clientes para
campanhas de marketing personalizadas.

**Dataset:** [Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (UCI) —
transações reais de um varejista de presentes/utilidades domésticas do Reino Unido,
01/12/2010 a 09/12/2011 (541.909 linhas brutas).

**Abordagem:** construir features RFM (Recência, Frequência, Valor Monetário,
Ticket Médio, Regularidade) por cliente e agrupá-los via K-Means/DBSCAN em
segmentos comportamentais interpretáveis para o time de marketing.""")

code("""import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import data_prep, rfm_features, clustering, visualization
from src.segment_profiles import assign_personas, segment_summary, PERSONAS
from src.config import K_RANGE, RANDOM_STATE

pd.set_option("display.max_columns", 20)
plt.rcParams["figure.dpi"] = 100""")

md("## 1. Carregamento e limpeza dos dados")

code("""raw = data_prep.load_raw_transactions()
print(f"Linhas brutas: {len(raw):,}")
raw.head()""")

code("""print("Valores nulos por coluna:")
print(raw.isnull().sum())
print(f"\\nCancelamentos (InvoiceNo iniciado em 'C'): {raw['InvoiceNo'].astype(str).str.startswith('C').sum():,}")
print(f"Quantity <= 0: {(raw['Quantity'] <= 0).sum():,}")
print(f"UnitPrice <= 0: {(raw['UnitPrice'] <= 0).sum():,}")""")

code("""clean = data_prep.clean_transactions(raw)
print(f"Transações após limpeza: {len(clean):,} ({len(clean)/len(raw):.1%} do bruto)")
print(f"Clientes únicos: {clean['CustomerID'].nunique():,}")
print(f"Faturamento total: £{clean['TotalPrice'].sum():,.2f}")
clean.to_csv("../data/processed/transactions_clean.csv", index=False)
clean.head()""")

md("## 2. Análise exploratória das transações")

code("""top_countries = clean.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(top_countries.index, top_countries.values, color=visualization.PERSONA_COLORS["VIP"], zorder=3)
ax.set_ylabel("Faturamento (£)")
ax.set_title("Top 10 Países por Faturamento")
ax.tick_params(axis="x", rotation=40)
visualization.clean_axes(ax)
fig.tight_layout()
plt.show()
print(f"Reino Unido concentra {clean.loc[clean.Country=='United Kingdom','TotalPrice'].sum() / clean['TotalPrice'].sum():.1%} do faturamento.")""")

code("""monthly = clean.set_index(pd.to_datetime(clean["InvoiceDate"])).resample("ME")["TotalPrice"].sum()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(monthly.index, monthly.values, marker="o", color=visualization.PERSONA_COLORS["VIP"], linewidth=2)
ax.set_ylabel("Faturamento (£)")
ax.set_title("Faturamento Mensal")
visualization.clean_axes(ax)
fig.tight_layout()
plt.show()""")

code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(np.log1p(clean["Quantity"]), bins=40, color=visualization.PERSONA_COLORS["Frequentes"])
axes[0].set_title("Distribuição de Quantity (log1p)")
axes[1].hist(np.log1p(clean["UnitPrice"]), bins=40, color=visualization.PERSONA_COLORS["Grandes Compradores"])
axes[1].set_title("Distribuição de UnitPrice (log1p)")
for ax in axes:
    visualization.clean_axes(ax)
fig.tight_layout()
plt.show()""")

md("""## 3. Engenharia de features RFM

Para cada cliente, agregamos as transações em 5 features (+ `Tenure_Days`, usada
apenas para interpretação de negócio, não para clusterização):

- **Recency**: dias desde a última compra
- **Frequency**: número de pedidos distintos
- **Monetary**: valor total gasto
- **Avg_Ticket**: ticket médio por pedido
- **Std_Interval**: desvio-padrão do intervalo entre compras (regularidade)""")

code("""rfm = rfm_features.build_rfm(clean)
rfm.to_csv("../data/processed/rfm_features.csv", index=False)
print(f"Clientes: {len(rfm):,}")
rfm.describe().round(1)""")

code("""fig, axes = plt.subplots(1, 5, figsize=(18, 3.5))
cols = ["Recency", "Frequency", "Monetary", "Avg_Ticket", "Std_Interval"]
for ax, col in zip(axes, cols):
    ax.hist(rfm[col], bins=30, color=visualization.PERSONA_COLORS["VIP"])
    ax.set_title(col)
    visualization.clean_axes(ax)
fig.suptitle("Distribuições das Features RFM (antes da transformação)", y=1.05)
fig.tight_layout()
plt.show()
print("Assimetria (skew):")
print(rfm[cols].skew().round(2))""")

md("""Todas as features (exceto `Recency`) têm assimetria forte (skew > 2), típico
de dados de gasto/frequência no varejo — poucos clientes muito ativos "puxam" a
cauda direita da distribuição. Antes da clusterização, aplicamos:

1. **Winsorização** (percentil 99) nas 4 features assimétricas.
2. **Log1p** nessas mesmas features.
3. **Padronização** (`StandardScaler`).
4. **PCA para 3 componentes**, retendo ~94% da variância — reduz ruído e
   correlação entre as 5 features RFM antes de calcular distâncias euclidianas.""")

md("## 4. Determinação do número de clusters (K)")

code("""X_pca, scaler, pca = clustering.preprocess_features(rfm)
print(f"Variância explicada pelos {X_pca.shape[1]} componentes: {pca.explained_variance_ratio_.sum():.1%}")

eval_df = clustering.evaluate_k_range(X_pca, K_RANGE)
eval_df""")

code("""fig = visualization.plot_elbow_silhouette(eval_df, chosen_k=clustering.FINAL_K, save=False)
plt.show()""")

md(f"""**Leitura do gráfico:** o silhouette score é maximizado em K=2 (~0.44), e cai de
forma consistente conforme K aumenta — comportamento esperado em dados RFM reais,
onde o comportamento de compra é um contínuo, não grupos naturalmente bem
separados. K=2 e K=3 dividem os clientes de forma estatisticamente "mais limpa",
mas pouco acionável para marketing (ex.: "ativos" vs. "inativos" não diz o que
fazer com cada grupo).

**Escolha final: K=5.** Justificativa de negócio (documentada em
`docs/METODOLOGIA.md`): 5 clusters mapeiam de forma quase perfeita para as 5
personas que o time de marketing já usa (VIP, Dormentes, Novos, Grandes
Compradores, Frequentes), a um custo de apenas ~0.04 de silhouette frente ao
K=4 (0.395 → 0.353) — uma troca razoável entre coesão estatística e
interpretabilidade/ação de negócio.""")

md("## 5. Clusterização com K-Means")

code("""segmented, X_pca = clustering.run(k=clustering.FINAL_K, save=True)
final_sil = clustering.safe_silhouette_score(
    X_pca, segmented["Cluster_KMeans"],
    sample_size=min(clustering.SILHOUETTE_SAMPLE_SIZE, len(X_pca)), random_state=RANDOM_STATE,
)
print(f"K = {clustering.FINAL_K} | Silhouette Score = {final_sil:.3f}")
segmented["Cluster_KMeans"].value_counts().sort_index()""")

code("""fig = visualization.plot_pca_scatter(segmented, save=False)
plt.show()""")

md("## 6. Comparação com DBSCAN")

code("""min_samples = 2 * clustering.PCA_COMPONENTS_CLUSTERING
k_distances = clustering.estimate_dbscan_eps(X_pca, min_samples)
eps = float(np.percentile(k_distances, 90))
fig = visualization.plot_dbscan_kdistance(k_distances, eps, save=False)
plt.show()
print(f"eps escolhido (percentil 90 do gráfico de k-distância) = {eps:.3f} | min_samples = {min_samples}")""")

code("""n_dbscan_clusters = segmented["Cluster_DBSCAN"].nunique() - (1 if -1 in segmented["Cluster_DBSCAN"].values else 0)
n_noise = int((segmented["Cluster_DBSCAN"] == -1).sum())
print(f"DBSCAN encontrou {n_dbscan_clusters} clusters + {n_noise} pontos de ruído ({n_noise/len(segmented):.1%} da base)")
segmented["Cluster_DBSCAN"].value_counts().sort_index()""")

md("""**K-Means vs. DBSCAN:** o DBSCAN, por ser baseado em densidade, não força um
número fixo de grupos — ele naturalmente encontra 2 clusters densos dominantes
(agrupando a maior parte da base) mais alguns microclusters e ~6% de "ruído"
(clientes com padrão de compra atípico, candidatos a investigação manual, não a
uma campanha de massa). Isso o torna complementar ao K-Means, e não um
substituto: usamos o **K-Means (K=5)** como segmentação principal, acionável
para campanhas, e o **DBSCAN** como uma checagem de outliers/anomalias.""")

md("## 7. Perfis de negócio (personas)")

code("""segmented = assign_personas(segmented)
summary = segment_summary(segmented)
summary""")

code("""fig = visualization.plot_radar_charts(summary, save=False)
plt.show()""")

code("""fig = visualization.plot_revenue_by_segment(summary, save=False)
plt.show()""")

code("""for persona in summary.index:
    info = PERSONAS[persona]
    row = summary.loc[persona]
    print(f"{info['emoji']} {persona} — {row['Clientes']:.0f} clientes ({row['% da Base']:.1f}% da base, {row['% da Receita']:.1f}% da receita)")
    print(f"   {info['descricao']}")
    print(f"   Ação recomendada: {info['acao']}\\n")""")

md("""## 8. Conclusões e valor de negócio

- A base de **4.334 clientes** se divide em **5 segmentos comportamentais
  interpretáveis** (Silhouette Score = 0.353, K escolhido por
  cotovelo + silhouette + interpretabilidade de negócio).
- O segmento **VIP** é apenas ~20% da base, mas concentra a maior fatia da
  receita — um padrão clássico de Pareto no varejo, que reforça o valor de
  priorizar retenção desse grupo.
- **Dormentes** e **Novos** juntos são ~34% da base, mas menos de 5% da
  receita — alvo natural de campanhas de reativação/onboarding para elevar
  sua contribuição.
- **Grandes Compradores** (ticket médio alto, baixa frequência) são um público
  de cross-sell/upsell de itens premium, diferente do público de fidelidade do
  segmento Frequentes.

Esses segmentos alimentam diretamente decisões de campanha (ver
`docs/METODOLOGIA.md` e o README do projeto para o detalhamento de cada
persona e o impacto de negócio estimado).""")

nb["cells"] = cells
with open("notebooks/01_eda_e_modelagem.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook gerado.")

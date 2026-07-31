"""Agregação de transações limpas em features RFM por cliente."""
import pandas as pd

from src.config import RFM_PATH, TRANSACTIONS_CLEAN_PATH


def build_rfm(transactions: pd.DataFrame) -> pd.DataFrame:
    """Constrói as features RFM + Avg_Ticket + Std_Interval por CustomerID.

    - Recency: dias desde a última compra (referência = 1 dia após a última
      data do dataset).
    - Frequency: número de pedidos (invoices) distintos.
    - Monetary: valor total gasto.
    - Avg_Ticket: ticket médio (Monetary / Frequency).
    - Std_Interval: desvio-padrão, em dias, do intervalo entre compras
      consecutivas — mede a regularidade do cliente. Clientes com apenas
      1 pedido não têm intervalo a medir; preenchidos com 0 (não há
      evidência de irregularidade).
    """
    df = transactions.copy()
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    orders = (
        df.groupby(["CustomerID", "InvoiceNo"])
        .agg(OrderDate=("InvoiceDate", "min"), OrderValue=("TotalPrice", "sum"))
        .reset_index()
    )

    rfm = (
        orders.groupby("CustomerID")
        .agg(
            Recency=("OrderDate", lambda x: (snapshot_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("OrderValue", "sum"),
        )
        .reset_index()
    )
    rfm["Avg_Ticket"] = rfm["Monetary"] / rfm["Frequency"]

    def std_interval(dates: pd.Series) -> float:
        if len(dates) < 2:
            return 0.0
        diffs = dates.sort_values().diff().dt.days.dropna()
        return diffs.std(ddof=0)

    std_df = (
        orders.groupby("CustomerID")["OrderDate"]
        .apply(std_interval)
        .reset_index(name="Std_Interval")
    )
    rfm = rfm.merge(std_df, on="CustomerID")
    rfm["Std_Interval"] = rfm["Std_Interval"].fillna(0.0)

    # Tenure: dias desde a primeira compra. Não é uma feature RFM clássica
    # nem entra na clusterização, mas é essencial para diferenciar, na
    # interpretação de negócio, um cliente "Novo" (baixa frequência porque
    # ainda é recente) de um cliente inativo há muito tempo.
    tenure = (
        orders.groupby("CustomerID")["OrderDate"]
        .min()
        .reset_index(name="FirstPurchaseDate")
    )
    tenure["Tenure_Days"] = (snapshot_date - tenure["FirstPurchaseDate"]).dt.days
    rfm = rfm.merge(tenure[["CustomerID", "Tenure_Days"]], on="CustomerID")

    return rfm.reset_index(drop=True)


def run(save: bool = True) -> pd.DataFrame:
    transactions = pd.read_csv(TRANSACTIONS_CLEAN_PATH, parse_dates=["InvoiceDate"])
    rfm = build_rfm(transactions)
    if save:
        RFM_PATH.parent.mkdir(parents=True, exist_ok=True)
        rfm.to_csv(RFM_PATH, index=False)
    return rfm


if __name__ == "__main__":
    rfm = run()
    print(f"Clientes com features RFM: {len(rfm):,}")
    print(rfm.describe())

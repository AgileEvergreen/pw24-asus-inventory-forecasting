from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.forecast_inventory import ScenarioParams, analyze_all_articles


st.set_page_config(
    page_title="PW24 - Previsione Domanda e Scorte ASUS",
    page_icon="📊",
    layout="wide",
)

DATA_PATH = Path("data/asus_demand_history.csv")


@st.cache_data
def load_demand_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"File non trovato: {path}. Esegui prima 'python generate_data.py'."
        )
    df = pd.read_csv(path)
    df["data_dt"] = pd.to_datetime(df["data"])
    return df


def plot_demand_history_and_forecast(info: dict, article_label: str, best_model: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.2))

    hist_dates = info["dates"]
    actual = info["actual"]
    fut_dates = info["future_dates"]
    best_fut = info["future_forecasts"][best_model]

    ax.plot(hist_dates, actual, marker="o", markersize=4, linewidth=2, label="Domanda storica reale")
    ax.plot(
        fut_dates,
        best_fut,
        marker="s",
        markersize=5,
        linewidth=2.2,
        linestyle="--",
        label=f"Previsione futura ({best_model})",
    )

    # Collega visivamente l'ultimo punto storico al primo punto futuro
    ax.plot(
        [hist_dates.iloc[-1], fut_dates[0]],
        [actual[-1], best_fut[0]],
        linestyle=":",
        linewidth=1.5,
    )

    ax.set_title(f"Domanda storica e previsione — {article_label}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Periodo")
    ax.set_ylabel("Unità (pz/mese)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    fig.autofmt_xdate()
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def plot_model_comparison(sku_metrics_df: pd.DataFrame, metric_col: str = "MAPE") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    models = sku_metrics_df["modello"].tolist()
    values = sku_metrics_df[metric_col].tolist()

    bars = ax.bar(models, values, width=0.52)
    ax.set_title(f"Confronto modelli su finestra di test ({metric_col})", fontsize=10.5, fontweight="bold")
    ax.set_ylabel(metric_col + (" (%)" if metric_col == "MAPE" else " (pz)"))
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

    for bar, val in zip(bars, values):
        if pd.notna(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    return fig


def plot_stock_breakdown_single(inv: dict, article_label: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    labels = ["Ciclica", "Sicurezza", "Anticipata", "Pipeline"]
    values = [
        inv["scorta_ciclica"],
        inv["scorta_sicurezza"],
        inv["scorta_anticipata"],
        inv["scorta_pipeline"],
    ]

    bars = ax.bar(labels, values, width=0.52)
    ax.set_title(f"Composizione delle 4 scorte — {article_label}", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Unità (pz)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return fig


def plot_all_articles_stacked_stocks(summary_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(summary_df))
    width = 0.55

    ciclica = summary_df["scorta_ciclica"].to_numpy(dtype=float)
    sicurezza = summary_df["scorta_sicurezza"].to_numpy(dtype=float)
    anticipata = summary_df["scorta_anticipata"].to_numpy(dtype=float)
    pipeline = summary_df["scorta_pipeline"].to_numpy(dtype=float)

    ax.bar(x, ciclica, width, label="Scorta ciclica")
    ax.bar(x, sicurezza, width, bottom=ciclica, label="Scorta di sicurezza")
    ax.bar(x, anticipata, width, bottom=ciclica + sicurezza, label="Scorta anticipata")
    ax.bar(x, pipeline, width, bottom=ciclica + sicurezza + anticipata, label="Scorta pipeline")

    ax.set_title("Confronto composizione scorte tra i 4 articoli ASUS", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["sku"], rotation=0)
    ax.set_ylabel("Unità (pz)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig

def format_eur(value: float) -> str:
    """Formatta un importo in stile italiano: es. 12043.48 -> '€ 12.043,48'."""
    formatted = f"{float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"€ {formatted}"

def main() -> None:
    st.title("Previsione della Domanda e Pianificazione delle Scorte — ASUS")
    st.caption(
        "Project Work (PW 24) — Simulazione su serie storiche sintetiche mensili, "
        "confronto modelli previsionali e stima delle 4 tipologie di scorte."
    )

    try:
        demand_df = load_demand_data(DATA_PATH)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    # Mappa articoli
    article_options = (
        demand_df[["sku", "nome_articolo", "andamento_domanda"]]
        .drop_duplicates()
        .assign(label=lambda d: d["sku"] + " — " + d["nome_articolo"] + " (" + d["andamento_domanda"] + ")")
    )
    label_to_sku = dict(zip(article_options["label"], article_options["sku"]))

    with st.sidebar:
        st.header("Controlli di scenario")
        selected_label = st.selectbox("Articolo ASUS", options=article_options["label"].tolist())
        selected_sku = label_to_sku[selected_label]

        variability_mult = st.slider(
            "Variabilità della domanda (moltiplicatore)",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
        )
        seasonality_mult = st.slider(
            "Intensità stagionalità (moltiplicatore)",
            min_value=0.0,
            max_value=2.0,
            value=1.0,
            step=0.1,
        )
        lead_time_mult = st.slider(
            "Lead time di approvvigionamento (moltiplicatore)",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
        )
        horizon_months = st.slider(
            "Orizzonte di previsione (mesi)",
            min_value=3,
            max_value=12,
            value=6,
            step=1,
        )

        st.divider()
        st.subheader("Parametri modelli")
        window_sma = st.slider("Finestra Media Mobile Semplice (mesi)", min_value=2, max_value=6, value=3, step=1)
        alpha_ses = st.slider("Alpha Attenuazione Esponenziale", min_value=0.1, max_value=0.9, value=0.35, step=0.05)

    scenario = ScenarioParams(
        variability_mult=variability_mult,
        seasonality_mult=seasonality_mult,
        lead_time_mult=lead_time_mult,
        window_sma=window_sma,
        alpha_ses=alpha_ses,
        horizon_months=horizon_months,
    )

    metrics_df, future_df, details = analyze_all_articles(demand_df, scenario=scenario)

    sku_info = details[selected_sku]
    inv = sku_info["inventory"]
    best_model = inv["miglior_modello"]
    sku_metrics = metrics_df[metrics_df["sku"] == selected_sku].reset_index(drop=True)

    # KPI principali per l'articolo selezionato
    st.subheader(f"Indicatori chiave — {selected_label}")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Domanda mensile prevista", f"{inv['domanda_mensile_prevista']:.1f} pz")
    k2.metric("Miglior modello (MAPE)", f"{inv['mape_miglior_modello']:.2f}%", delta=best_model, delta_color="off")
    k3.metric("Scorta totale stimata", f"{inv['scorta_totale']:.1f} pz")
    k4.metric("Punto di riordino (ROP)", f"{inv['punto_di_riordino_rop']:.1f} pz")
    k5.metric("Costo mantenimento/mese", format_eur(inv["costo_mantenimento_mensile_eur"]))

    # Grafico 1: Storico + Previsione
    st.pyplot(plot_demand_history_and_forecast(sku_info, selected_label, best_model), clear_figure=True)

    # Grafico 2 e 3 affiancati: Errori modelli + 4 Scorte
    col_left, col_right = st.columns(2)
    with col_left:
        metric_choice = st.selectbox("Metrica di errore da confrontare", options=["MAPE", "MAE", "RMSE"], index=0)
        st.pyplot(plot_model_comparison(sku_metrics, metric_col=metric_choice), clear_figure=True)
        sku_metrics_display = sku_metrics[["modello", "MAE", "RMSE", "MAPE"]].rename(columns={
            "modello": "Modello",
            "MAE": "MAE (pz)",
            "RMSE": "RMSE (pz)",
            "MAPE": "MAPE (%)",
        })
        st.dataframe(sku_metrics_display, width="stretch", hide_index=True)

    with col_right:
        st.markdown("#### Dettaglio 4 tipologie di scorte")
        st.pyplot(plot_stock_breakdown_single(inv, selected_sku), clear_figure=True)
        stock_table = pd.DataFrame([
            {"Tipologia di scorta": "Scorta ciclica", "Valore": f"{inv['scorta_ciclica']:.1f} pz"},
            {"Tipologia di scorta": "Scorta di sicurezza", "Valore": f"{inv['scorta_sicurezza']:.1f} pz"},
            {"Tipologia di scorta": "Scorta anticipata", "Valore": f"{inv['scorta_anticipata']:.1f} pz"},
            {"Tipologia di scorta": "Scorta pipeline", "Valore": f"{inv['scorta_pipeline']:.1f} pz"},
            {"Tipologia di scorta": "Totale scorte", "Valore": f"{inv['scorta_totale']:.1f} pz"},
        ])
        st.dataframe(stock_table, width="stretch", hide_index=True)

    # Vista comparativa su tutti e 4 gli articoli ASUS
    st.divider()
    st.subheader("Confronto complessivo sui 4 articoli ASUS")
    summary_rows = []
    for sku, info in details.items():
        art_name = demand_df.loc[demand_df["sku"] == sku, "nome_articolo"].iloc[0]
        pattern = demand_df.loc[demand_df["sku"] == sku, "andamento_domanda"].iloc[0]
        row = {
            "sku": sku,
            "nome_articolo": art_name,
            "andamento_domanda": pattern,
        }
        row.update(info["inventory"])
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    st.pyplot(plot_all_articles_stacked_stocks(summary_df), clear_figure=True)
    display_summary = summary_df[[
        "sku",
        "nome_articolo",
        "andamento_domanda",
        "miglior_modello",
        "mape_miglior_modello",
        "scorta_ciclica",
        "scorta_sicurezza",
        "scorta_anticipata",
        "scorta_pipeline",
        "scorta_totale",
        "punto_di_riordino_rop",
        "costo_mantenimento_mensile_eur",
    ]].copy()

    display_summary["mape_miglior_modello"] = display_summary["mape_miglior_modello"].apply(
        lambda v: f"{float(v):.2f}%".replace(".", ",") if pd.notna(v) else "-"
    )
    display_summary["costo_mantenimento_mensile_eur"] = display_summary["costo_mantenimento_mensile_eur"].apply(format_eur)

    display_summary = display_summary.rename(columns={
        "sku": "SKU",
        "nome_articolo": "Articolo",
        "andamento_domanda": "Andamento",
        "miglior_modello": "Miglior modello",
        "mape_miglior_modello": "Errore MAPE (%)",
        "scorta_ciclica": "Scorta ciclica (pz)",
        "scorta_sicurezza": "Scorta sicurezza (pz)",
        "scorta_anticipata": "Scorta anticipata (pz)",
        "scorta_pipeline": "Scorta pipeline (pz)",
        "scorta_totale": "Scorta totale (pz)",
        "punto_di_riordino_rop": "ROP (pz)",
        "costo_mantenimento_mensile_eur": "Costo mantenimento/mese (€)",
    })

    st.dataframe(display_summary, width="stretch", hide_index=True)

    with st.expander("Visualizza previsioni mensili future per l'articolo selezionato"):
        fut_sku = future_df[future_df["sku"] == selected_sku].reset_index(drop=True)
        st.dataframe(fut_sku, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
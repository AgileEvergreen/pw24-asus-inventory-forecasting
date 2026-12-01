from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class ScenarioParams:
    """Parametri configurabili per simulare scenari di domanda e approvvigionamento."""
    variability_mult: float = 1.0      # Moltiplicatore variabilità / scorta di sicurezza
    seasonality_mult: float = 1.0      # Moltiplicatore intensità stagionalità
    lead_time_mult: float = 1.0        # Moltiplicatore lead time
    window_sma: int = 3                # Finestra Media Mobile Semplice (mesi)
    alpha_ses: float = 0.35            # Parametro alpha Attenuazione Esponenziale
    order_cycle_months: float = 1.0    # Ciclo di riordino base (in mesi) per scorta ciclica
    horizon_months: int = 6            # Orizzonte di previsione futuro (mesi)


def sma_forecast_series(y: np.ndarray, window: int = 3) -> np.ndarray:
    """Calcola la serie prevista one-step-ahead con Media Mobile Semplice."""
    n = len(y)
    preds = np.full(n, np.nan, dtype=float)
    for t in range(window, n):
        preds[t] = np.mean(y[t - window : t])
    return preds


def ses_forecast_series(y: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Calcola la serie prevista one-step-ahead con Attenuazione Esponenziale Semplice."""
    n = len(y)
    preds = np.full(n, np.nan, dtype=float)
    level = float(y[0])
    for t in range(1, n):
        preds[t] = level
        level = alpha * float(y[t]) + (1.0 - alpha) * level
    return preds


def multiplicative_seasonal_forecast(
    y: np.ndarray,
    months: np.ndarray,
    horizon: int = 6,
    seasonality_mult: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stima trend lineare + indici stagionali mensili (modello moltiplicativo)
    e restituisce: (previsioni_storiche, previsioni_future, indici_stagionali_12m).
    """
    n = len(y)
    t = np.arange(n, dtype=float)

    slope, intercept = np.polyfit(t, y, deg=1)
    trend_hist = np.maximum(intercept + slope * t, 1.0)

    raw_ratios = np.clip(y / trend_hist, 0.5, 2.0)
    seasonal_12 = np.ones(12, dtype=float)
    for m in range(1, 13):
        vals = raw_ratios[months == m]
        if len(vals) > 0:
            seasonal_12[m - 1] = float(np.mean(vals))

    seasonal_12 = seasonal_12 / np.mean(seasonal_12)
    adj_seasonal_12 = np.maximum(1.0 + (seasonal_12 - 1.0) * seasonality_mult, 0.2)
    adj_seasonal_12 = adj_seasonal_12 / np.mean(adj_seasonal_12)

    hist_idx = np.array([adj_seasonal_12[m - 1] for m in months], dtype=float)
    hist_preds = trend_hist * hist_idx

    last_month = int(months[-1])
    future_preds = []
    for step in range(1, horizon + 1):
        t_fut = float(n - 1 + step)
        m_fut = ((last_month - 1 + step) % 12) + 1
        trend_fut = max(intercept + slope * t_fut, 1.0)
        future_preds.append(trend_fut * adj_seasonal_12[m_fut - 1])

    return hist_preds, np.array(future_preds, dtype=float), adj_seasonal_12


def future_sma_ses_forecasts(
    y: np.ndarray,
    months: np.ndarray,
    sma_hist: np.ndarray,
    ses_hist: np.ndarray,
    horizon: int = 6,
    seasonality_mult: float = 1.0,
    window_sma: int = 3,
    alpha_ses: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Proietta in avanti SMA e SES mantenendo un eventuale aggiustamento stagionale leggero."""
    base_mean = max(float(np.mean(y)), 1.0)
    m_factors = np.ones(12, dtype=float)
    for m in range(1, 13):
        vals = y[months == m]
        if len(vals) > 0:
            m_factors[m - 1] = float(np.mean(vals)) / base_mean
    m_factors = np.maximum(1.0 + (m_factors - 1.0) * (0.35 * seasonality_mult), 0.3)

    last_month = int(months[-1])
    last_sma = float(sma_hist[-1]) if not np.isnan(sma_hist[-1]) else float(np.mean(y[-window_sma:]))

    level = float(y[0])
    for val in y[1:]:
        level = alpha_ses * float(val) + (1.0 - alpha_ses) * level

    sma_fut, ses_fut = [], []
    for step in range(1, horizon + 1):
        m_fut = ((last_month - 1 + step) % 12) + 1
        f_adj = m_factors[m_fut - 1]
        sma_fut.append(max(last_sma * f_adj, 1.0))
        ses_fut.append(max(level * f_adj, 1.0))

    return np.array(sma_fut, dtype=float), np.array(ses_fut, dtype=float)


def compute_error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calcola MAE, RMSE e MAPE ignorando eventuali NaN."""
    mask = ~np.isnan(actual) & ~np.isnan(predicted)
    a = actual[mask]
    p = predicted[mask]
    if len(a) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}

    errors = a - p
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    mape = float(np.mean(np.abs(errors) / np.maximum(np.abs(a), 1e-6)) * 100.0)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2)}


def compute_inventory_breakdown(
    monthly_demand_forecast: float,
    historical_demand_std: float,
    lead_time_weeks: float,
    service_level_z: float,
    advance_stock_factor: float,
    max_seasonal_index: float,
    scenario: ScenarioParams,
) -> dict[str, float]:
    """
    Stima le 4 tipologie di scorte (in unità fisiche):
    1. Scorta ciclica
    2. Scorta di sicurezza
    3. Scorta anticipata
    4. Scorta pipeline
    """
    eff_lead_time_weeks = max(lead_time_weeks * scenario.lead_time_mult, 0.5)
    lead_time_months = eff_lead_time_weeks / 4.33

    d_month = max(float(monthly_demand_forecast), 1.0)
    d_week = d_month / 4.33

    pipeline_stock = d_week * eff_lead_time_weeks

    sigma_month = max(float(historical_demand_std), 1.0) * scenario.variability_mult
    sigma_lt = sigma_month * np.sqrt(max(lead_time_months, 0.1))
    safety_stock = service_level_z * sigma_lt

    order_qty = d_month * scenario.order_cycle_months
    cycle_stock = 0.5 * order_qty

    season_boost = max(max_seasonal_index - 1.0, 0.0) * scenario.seasonality_mult
    advance_stock = d_month * advance_stock_factor * (1.0 + season_boost)

    total_stock = cycle_stock + safety_stock + advance_stock + pipeline_stock
    reorder_point = (d_month * lead_time_months) + safety_stock

    return {
        "lead_time_effettivo_sett": round(eff_lead_time_weeks, 2),
        "domanda_mensile_prevista": round(d_month, 1),
        "scorta_ciclica": round(cycle_stock, 1),
        "scorta_sicurezza": round(safety_stock, 1),
        "scorta_anticipata": round(advance_stock, 1),
        "scorta_pipeline": round(pipeline_stock, 1),
        "scorta_totale": round(total_stock, 1),
        "punto_di_riordino_rop": round(reorder_point, 1),
    }


def analyze_all_articles(
    demand_df: pd.DataFrame,
    scenario: ScenarioParams | None = None,
    test_periods: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """
    Esegue previsioni, confronto metriche, selezione miglior modello e stima delle 4 scorte
    per tutti gli articoli presenti nel dataset.
    """
    if scenario is None:
        scenario = ScenarioParams()

    metrics_rows = []
    future_rows = []
    details_by_sku: dict[str, dict] = {}

    for sku, grp in demand_df.groupby("sku", sort=False):
        grp = grp.sort_values("data").reset_index(drop=True)
        y = grp["domanda"].to_numpy(dtype=float)
        months = grp["mese"].to_numpy(dtype=int)
        dates = pd.to_datetime(grp["data"])

        article_name = str(grp["nome_articolo"].iloc[0])
        pattern = str(grp["andamento_domanda"].iloc[0])
        lead_time_w = float(grp["lead_time_settimane"].iloc[0])
        z_val = float(grp["livello_servizio_z"].iloc[0])
        adv_factor = float(grp["fattore_scorta_anticipata"].iloc[0])
        unit_cost = float(grp["costo_unitario_eur"].iloc[0])
        holding_rate = float(grp["tasso_mantenimento"].iloc[0])

        sma_hist = sma_forecast_series(y, window=scenario.window_sma)
        ses_hist = ses_forecast_series(y, alpha=scenario.alpha_ses)
        seas_hist, seas_fut, seasonal_12 = multiplicative_seasonal_forecast(
            y=y,
            months=months,
            horizon=scenario.horizon_months,
            seasonality_mult=scenario.seasonality_mult,
        )
        sma_fut, ses_fut = future_sma_ses_forecasts(
            y=y,
            months=months,
            sma_hist=sma_hist,
            ses_hist=ses_hist,
            horizon=scenario.horizon_months,
            seasonality_mult=scenario.seasonality_mult,
            window_sma=scenario.window_sma,
            alpha_ses=scenario.alpha_ses,
        )

        split_idx = max(len(y) - test_periods, 1)
        models_hist = {
            "Media Mobile Semplice": sma_hist,
            "Attenuazione Esponenziale": ses_hist,
            "Moltiplicativo Stagionale": seas_hist,
        }
        models_fut = {
            "Media Mobile Semplice": sma_fut,
            "Attenuazione Esponenziale": ses_fut,
            "Moltiplicativo Stagionale": seas_fut,
        }

        sku_model_metrics = {}
        best_model = None
        best_mape = float("inf")

        for m_name, hist_pred in models_hist.items():
            m_err = compute_error_metrics(y[split_idx:], hist_pred[split_idx:])
            sku_model_metrics[m_name] = m_err
            metrics_rows.append({
                "sku": sku,
                "nome_articolo": article_name,
                "andamento_domanda": pattern,
                "modello": m_name,
                "MAE": m_err["MAE"],
                "RMSE": m_err["RMSE"],
                "MAPE": m_err["MAPE"],
            })
            if not np.isnan(m_err["MAPE"]) and m_err["MAPE"] < best_mape:
                best_mape = m_err["MAPE"]
                best_model = m_name

        if best_model is None:
            best_model = "Moltiplicativo Stagionale"

        best_fut_series = models_fut[best_model]
        avg_future_demand = float(np.mean(best_fut_series))
        hist_std = float(np.std(y, ddof=1)) * scenario.variability_mult
        max_seas_idx = float(np.max(seasonal_12))

        inv = compute_inventory_breakdown(
            monthly_demand_forecast=avg_future_demand,
            historical_demand_std=hist_std,
            lead_time_weeks=lead_time_w,
            service_level_z=z_val,
            advance_stock_factor=adv_factor,
            max_seasonal_index=max_seas_idx,
            scenario=scenario,
        )

        holding_cost_month_unit = (unit_cost * holding_rate) / 12.0
        inv["costo_mantenimento_mensile_eur"] = round(inv["scorta_totale"] * holding_cost_month_unit, 2)
        inv["miglior_modello"] = best_model
        inv["mape_miglior_modello"] = best_mape

        last_date = dates.iloc[-1]
        future_dates = pd.date_range(
            start=last_date + pd.offsets.MonthBegin(1),
            periods=scenario.horizon_months,
            freq="MS",
        )
        for idx, f_dt in enumerate(future_dates):
            future_rows.append({
                "data": f_dt.strftime("%Y-%m-%d"),
                "sku": sku,
                "nome_articolo": article_name,
                "andamento_domanda": pattern,
                "miglior_modello": best_model,
                "domanda_prevista": round(float(best_fut_series[idx]), 1),
                "prev_sma": round(float(sma_fut[idx]), 1),
                "prev_ses": round(float(ses_fut[idx]), 1),
                "prev_stagionale": round(float(seas_fut[idx]), 1),
            })

        details_by_sku[sku] = {
            "dates": dates,
            "actual": y,
            "months": months,
            "sma_hist": sma_hist,
            "ses_hist": ses_hist,
            "seas_hist": seas_hist,
            "future_dates": future_dates,
            "future_forecasts": models_fut,
            "best_model": best_model,
            "metrics": sku_model_metrics,
            "inventory": inv,
            "seasonal_12": seasonal_12,
        }

    metrics_df = pd.DataFrame(metrics_rows)
    future_df = pd.DataFrame(future_rows)
    return metrics_df, future_df, details_by_sku


def print_spaced_rows(df: pd.DataFrame, group_col: str | None = None) -> None:
    """Stampa un DataFrame separando le righe o i gruppi con una riga vuota."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    pd.set_option("display.colheader_justify", "left")

    if group_col and group_col in df.columns:
        for _, grp in df.groupby(group_col, sort=False):
            print(grp.to_string(index=False))
            print()
    else:
        for _, row in df.iterrows():
            print(pd.DataFrame([row]).to_string(index=False))
            print()


def main() -> None:
    data_dir = Path("data")
    demand_path = data_dir / "asus_demand_history.csv"
    if not demand_path.exists():
        raise FileNotFoundError("Esegui prima generate_data.py per creare data/asus_demand_history.csv")

    demand_df = pd.read_csv(demand_path)
    metrics_df, future_df, details = analyze_all_articles(demand_df)

    print("=== CONFRONTO ACCURATEZZA MODELLI (ULTIMI 6 MESI DI TEST) ===\n")
    print_spaced_rows(metrics_df, group_col="sku")

    print("=== MIGLIOR MODELLO E STIMA DELLE 4 SCORTE PER ARTICOLO ===\n")
    inv_rows = []
    for sku, info in details.items():
        row = {
            "sku": sku,
            "nome_articolo": demand_df.loc[demand_df["sku"] == sku, "nome_articolo"].iloc[0],
        }
        row.update(info["inventory"])
        inv_rows.append(row)
    print_spaced_rows(pd.DataFrame(inv_rows))

    print("=== PREVISIONI FUTURE (PROSSIMI 6 MESI) ===\n")
    print_spaced_rows(future_df, group_col="sku")

def print_spaced_rows(df: pd.DataFrame, group_col: str | None = None, blank_between_rows: bool = False) -> None:
    """Stampa un DataFrame separando i gruppi o le singole righe con righe vuote."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    pd.set_option("display.colheader_justify", "left")

    if group_col and group_col in df.columns:
        for _, grp in df.groupby(group_col, sort=False):
            if blank_between_rows:
                for _, row in grp.iterrows():
                    print(pd.DataFrame([row]).to_string(index=False))
                    print()
                print("-" * 90)
                print()
            else:
                print(grp.to_string(index=False))
                print()
    else:
        for _, row in df.iterrows():
            print(pd.DataFrame([row]).to_string(index=False))
            print()


def print_inventory_cards(inv_df: pd.DataFrame) -> None:
    """Stampa la stima delle 4 scorte in formato verticale per ogni articolo ASUS."""
    for _, row in inv_df.iterrows():
        print(f"[{row['sku']}] {row['nome_articolo']}  -->  Miglior modello: {row['miglior_modello']} (MAPE: {row['mape_miglior_modello']}%)")
        print(f"  - Domanda mensile prevista : {row['domanda_mensile_prevista']} pz/mese")
        print(f"  - Lead time effettivo       : {row['lead_time_effettivo_sett']} settimane")
        print(f"  - Scorta ciclica           : {row['scorta_ciclica']} pz")
        print(f"  - Scorta di sicurezza        : {row['scorta_sicurezza']} pz")
        print(f"  - Scorta anticipata          : {row['scorta_anticipata']} pz")
        print(f"  - Scorta pipeline            : {row['scorta_pipeline']} pz")
        print(f"  - Scorta totale stimata      : {row['scorta_totale']} pz")
        print(f"  - Punto di riordino (ROP)    : {row['punto_di_riordino_rop']} pz")
        print(f"  - Costo mantenimento/mese    : EUR {row['costo_mantenimento_mensile_eur']}")
        print()


def main() -> None:
    data_dir = Path("data")
    demand_path = data_dir / "asus_demand_history.csv"
    if not demand_path.exists():
        raise FileNotFoundError("Esegui prima generate_data.py per creare data/asus_demand_history.csv")

    demand_df = pd.read_csv(demand_path)
    metrics_df, future_df, details = analyze_all_articles(demand_df)

    print("=== CONFRONTO ACCURATEZZA MODELLI (ULTIMI 6 MESI DI TEST) ===\n")
    print_spaced_rows(metrics_df, group_col="sku")

    print("=== MIGLIOR MODELLO E STIMA DELLE 4 SCORTE PER ARTICOLO ===\n")
    inv_rows = []
    for sku, info in details.items():
        row = {
            "sku": sku,
            "nome_articolo": demand_df.loc[demand_df["sku"] == sku, "nome_articolo"].iloc[0],
        }
        row.update(info["inventory"])
        inv_rows.append(row)
    print_inventory_cards(pd.DataFrame(inv_rows))

    print("=== PREVISIONI FUTURE (PROSSIMI 6 MESI) ===\n")
    print_spaced_rows(future_df, group_col="sku", blank_between_rows=False)

if __name__ == "__main__":
    main()
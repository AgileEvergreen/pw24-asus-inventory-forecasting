from pathlib import Path
import numpy as np
import pandas as pd


def generate_asus_dataset(periods: int = 36, start_date: str = "2024-01-01", seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Genera una serie storica mensile della domanda per 4 articoli ASUS
    con andamenti distinti e una tabella di parametri logistici associati.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=periods, freq="MS")
    t = np.arange(periods)
    months = dates.month.to_numpy()

    # Indici stagionali mensili (12 mesi) per il notebook gaming (picchi Back-to-School e Q4)
    seasonal_idx_tuf = np.array([
        0.82, 0.78, 0.85, 0.88, 0.90, 0.95,
        1.05, 1.25, 1.30, 1.00, 1.45, 1.52
    ])

    # 1. Domanda stazionaria: ASUS Prime B650M-A WiFi
    demand_prime = np.round(420 + rng.normal(loc=0.0, scale=28.0, size=periods)).clip(min=320).astype(int)

    # 2. Trend crescente: ASUS ProArt Display PA279CRV
    proart_season = np.where(np.isin(months, [11, 12]), 1.12, np.where(np.isin(months, [1, 2]), 0.92, 1.0))
    demand_proart = np.round((160 + 4.2 * t) * proart_season + rng.normal(loc=0.0, scale=14.0, size=periods)).clip(min=120).astype(int)

    # 3. Forte stagionalità: ASUS TUF Gaming A15 (FA507)
    demand_tuf = np.round(230 * seasonal_idx_tuf[months - 1] + 1.5 * t + rng.normal(loc=0.0, scale=22.0, size=periods)).clip(min=140).astype(int)

    # 4. Componente casuale / alta variabilità: ASUS ROG Strix GeForce RTX
    base_rtx = 145.0
    spikes = rng.choice([0.0, 1.0], size=periods, p=[0.78, 0.22]) * rng.uniform(55.0, 130.0, size=periods)
    demand_rtx = np.round(base_rtx + spikes + rng.normal(loc=0.0, scale=36.0, size=periods)).clip(min=70).astype(int)

    records = []
    articles_meta = [
        {
            "sku": "ASUS-MB-B650M",
            "nome_articolo": "ASUS Prime B650M-A WiFi",
            "categoria": "Componenti PC - Motherboard",
            "andamento_domanda": "Stazionario",
            "costo_unitario_eur": 145.0,
            "tasso_mantenimento": 0.18,
            "lead_time_settimane": 3.0,
            "livello_servizio_z": 1.65,
            "fattore_scorta_anticipata": 0.05,
            "series": demand_prime,
        },
        {
            "sku": "ASUS-MON-PA279",
            "nome_articolo": "ASUS ProArt Display PA279CRV",
            "categoria": "Monitor Professionali - Creator",
            "andamento_domanda": "Trend crescente",
            "costo_unitario_eur": 430.0,
            "tasso_mantenimento": 0.20,
            "lead_time_settimane": 4.0,
            "livello_servizio_z": 1.65,
            "fattore_scorta_anticipata": 0.10,
            "series": demand_proart,
        },
        {
            "sku": "ASUS-NB-FA507",
            "nome_articolo": "ASUS TUF Gaming A15 (FA507)",
            "categoria": "Notebook Gaming",
            "andamento_domanda": "Stagionale",
            "costo_unitario_eur": 890.0,
            "tasso_mantenimento": 0.24,
            "lead_time_settimane": 5.0,
            "livello_servizio_z": 1.96,
            "fattore_scorta_anticipata": 0.25,
            "series": demand_tuf,
        },
        {
            "sku": "ASUS-GPU-ROGRTX",
            "nome_articolo": "ASUS ROG Strix GeForce RTX",
            "categoria": "Componenti PC - GPU Enthusiast",
            "andamento_domanda": "Alta variabilità / Casuale",
            "costo_unitario_eur": 780.0,
            "tasso_mantenimento": 0.28,
            "lead_time_settimane": 6.0,
            "livello_servizio_z": 1.96,
            "fattore_scorta_anticipata": 0.15,
            "series": demand_rtx,
        },
    ]

    for meta in articles_meta:
        for idx, dt in enumerate(dates):
            records.append({
                "data": dt.strftime("%Y-%m-%d"),
                "anno": dt.year,
                "mese": dt.month,
                "sku": meta["sku"],
                "nome_articolo": meta["nome_articolo"],
                "categoria": meta["categoria"],
                "andamento_domanda": meta["andamento_domanda"],
                "domanda": int(meta["series"][idx]),
                "costo_unitario_eur": meta["costo_unitario_eur"],
                "tasso_mantenimento": meta["tasso_mantenimento"],
                "lead_time_settimane": meta["lead_time_settimane"],
                "livello_servizio_z": meta["livello_servizio_z"],
                "fattore_scorta_anticipata": meta["fattore_scorta_anticipata"],
            })

    demand_df = pd.DataFrame(records)
    params_df = pd.DataFrame([
        {k: v for k, v in m.items() if k != "series"} for m in articles_meta
    ])
    return demand_df, params_df


def main() -> None:
    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    demand_df, params_df = generate_asus_dataset()
    csv_path = output_dir / "asus_demand_history.csv"
    params_path = output_dir / "asus_logistics_params.csv"

    demand_df.to_csv(csv_path, index=False)
    params_df.to_csv(params_path, index=False)

    summary = (
        demand_df.groupby(["sku", "nome_articolo", "andamento_domanda"])["domanda"]
        .agg(["count", "mean", "std", "min", "max"])
        .round(2)
    )
    print(f"Salvati: {csv_path} ({len(demand_df)} righe) e {params_path}")
    print("\nRiepilogo serie storiche generate:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
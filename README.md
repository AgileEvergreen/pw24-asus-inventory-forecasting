# PW 24 — Mini-dashboard Python per la previsione della domanda e pianificazione delle scorte (Caso studio: ASUS)

Project Work per il Corso di Laurea Triennale in **Informatica per le Aziende Digitali (L-31)** — Università Telematica Pegaso.

## Obiettivo del progetto
Il sistema implementa una pipeline analitica e una mini-dashboard interattiva in **Python** e **Streamlit** dedicata alla previsione della domanda
e al dimensionamento delle scorte di magazzino per **4 articoli reali del catalogo ASUS**, caratterizzati da distinti profili di domanda:

1. **`ASUS-MB-B650M` — ASUS Prime B650M-A WiFi:** domanda *stazionaria* (rotazione regolare con lieve rumore casuale).
2. **`ASUS-MON-PA279` — ASUS ProArt Display PA279CRV:** domanda con *trend crescente* e lieve componente di fine anno.
3. **`ASUS-NB-FA507` — ASUS TUF Gaming A15 (FA507):** domanda fortemente *stagionale* (picchi *Back-to-School* e Q4).
4. **`ASUS-GPU-ROGRTX` — ASUS ROG Strix GeForce RTX:** domanda ad *alta variabilità / componente casuale* (picchi impulsivi e dispersione elevata).

> **Nota metodologica sui dati:** In conformità con la traccia PW 24, le serie storiche mensili (36 periodi, gennaio 2024 – dicembre 2026) 
sono **generate sinteticamente** in Python con seme fisso (`seed=42`) per garantire riproducibilità e coerenza con i profili logistici degli articoli ASUS.

## Struttura della repository

PW24 - ASUS/
├── data/
│   ├── asus_demand_history.csv      # Serie storiche mensili della domanda (144 righe)
│   └── asus_logistics_params.csv    # Parametri logistici ed economici per singolo SKU
├── src/
│   ├── __init__.py
│   └── forecast_inventory.py        # Motore di forecasting, metriche di errore e calcolo 4 scorte
├── app.py                           # Mini-dashboard interattiva Streamlit
├── generate_data.py                 # Script riproducibile per la generazione dei dataset
├── requirements.txt                 # Dipendenze Python
├── .gitignore
└── README.md
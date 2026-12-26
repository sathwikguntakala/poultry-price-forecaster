# Poultry Price Forecaster

Forecasts daily poultry prices in Andhra Pradesh and Telangana 1, 3, 7 and 14 days ahead, with walk-forward testing, automatic retraining and drift alerts.

![The model has a lower average error than the naive forecast at every horizon, and its 7-day forecasts follow the Vijayawada price with some lag at turning points](results/test.png)

## Results

Tested on **real daily egg prices** for six markets, January 2023 to March 2026. Error is the average miss in ₹ per 100 eggs.

| Days ahead | Naive (no change) | XGBoost + LSTM | Improvement | 95% interval |
|---|---|---|---|---|
| 1 | 4.30 | 4.07 | 5.2% | 1.9 to 8.3% |
| 3 | 12.22 | 11.61 | 4.9% | 0.8 to 9.1% |
| 7 | 22.58 | 21.63 | 4.2% | -3.0 to 10.9% |
| 14 | 34.41 | 30.90 | 10.2% | 0.0 to 20.0% |

**How to read this:** the gains are real but small at 1 and 3 days. At 7 days the interval includes zero, so the improvement is not proven, and at 14 days it is borderline.

**An honest note on model choice:** the XGBoost + LSTM average was chosen on 2021-2022 validation data, before looking at the test period. On the test period XGBoost alone did better (7 to 16%), and the LSTM alone lost to naive beyond one day. I report the model I had chosen, because picking the winner after seeing test scores would overstate the result. All scores are in [results/test_scores.csv](results/test_scores.csv).

## Why eggs, when the goal is chicken

My [cw-scraper](https://github.com/sathwikguntakala/cw-scraper) project collects daily chicken prices, but its history is still too short to train on. Egg prices from the National Egg Coordination Committee (NECC) go back to 2009 for the same region and the same industry, so the pipeline is built and tested on them. It reads chicken prices from Firestore with `--source firestore`, and refuses to train until it has 730 days.

Reading that data safely needs care, and the loader handles two problems:

- When the source website is down, the scraper stores fixed fallback prices (₹144 and ₹140). Days where both appear are dropped.
- The 59 districts are two base prices plus fixed offsets, so only the two real series are used.

## How it works

```mermaid
flowchart LR
    A[Daily prices<br/>CSV or Firestore] --> B[Clean<br/>and check]
    B --> C[Features<br/>past data only]
    C --> D[Walk-forward<br/>backtest]
    C --> E[Retrain<br/>challenger]
    E --> F{Beats live model<br/>and naive?}
    F -->|yes| G[Promote]
    F -->|no| H[Keep the winner]
    G --> I[Forecast + API]
    H --> I
    C --> J[Drift check] --> K[GitHub issue]
```

- **Features:** recent returns, distance from moving averages, volatility, days since the price last moved, last year's move at the same time, and the Namakkal price as a leading market.
- **Backtest:** the models are refitted every six months and always predict the unseen block that follows.
- **No leakage:** a 14-day target on the last training day would contain test prices, so such targets are removed. A test changes every future price and checks that no past feature moves.
- **Promotion:** a new model goes live only if it beats both the current one and the naive forecast on the latest 180 days.
- **Drift limits:** the common PSI limit of 0.25 is a poor fit for trending prices: it would have raised an alarm in 66 of the 67 past 90-day windows. Each feature gets its own limit from those windows instead, which cuts that to 4.

## Run it

```bash
pip install -r requirements.txt

python -m forecaster.backtest             # reproduce the results table
python -m forecaster.pipeline retrain     # train and promote
python -m forecaster.pipeline drift       # exit code 3 means drift was found
python -m forecaster.pipeline forecast    # write results/forecast.csv
uvicorn forecaster.api:app                # then open /forecast/Vijayawada
```

For chicken prices, set `FIREBASE_SERVICE_ACCOUNT` to your service account JSON and add `--source firestore` to the pipeline commands. The `weekly forecast` GitHub Action does this on a schedule once you turn the schedule on.

Tests: `pip install -r requirements-dev.txt`, then `pytest`.

## Limits

- The bundled prices end on 7 April 2026, so forecasts made from the CSV start there.
- NECC prices are suggested prices, not recorded sales.
- The six markets often move together, so they are not six independent tests. The intervals account for this by resampling whole blocks of dates.
- The model can't foresee shocks such as disease outbreaks or lockdowns.
- These results are for eggs. They don't show how well chicken prices can be predicted.

## Author

Made by **Sathwik Guntakala**. [GitHub](https://github.com/sathwikguntakala) · [LinkedIn](https://www.linkedin.com/in/sathwik-guntakala-226213411) · [Portfolio](https://sathwik-guntakala.netlify.app/)

## Credits

Price data: NECC, collected by [PremPastagia/necc-price-dashboard](https://github.com/PremPastagia/necc-price-dashboard) (MIT License). See [data/README.md](data/README.md).

MIT License.

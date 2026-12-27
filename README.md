# F1 predictor

**Work in progress.** I can generate qualifying and race rankings, but the predictions are still inconsistent. I'm testing which inputs actually improve the order on weekends the model hasn't been tuned on.

My [car and driver analysis](https://github.com/isaac9702/F1-Car-Driver-Performance-Analysis-Program) looks back at lap times. Here I'm asking a different question. Before anyone goes out on track, how much can the last few weekends tell us about the next one?

## Try a historical prediction

Use Python 3.11 or 3.12 in a virtual environment. Run these commands from the project root.

```bash
python -m pip install -r requirements.txt
python predictor.py --year 2025 --round 15 --no-show
```

The first run needs internet access to load earlier sessions through [FastF1](https://docs.fastf1.dev/). Look in `figures/` for separate qualifying and race predictions in CSV and PNG format. Session data is cached in `f1_cache/`. To account for a driver change, supply `--roster entries.csv` with columns `Driver,Team` using the lineup known before the weekend.

## How I rank drivers

[The scoring code](Predictions/f1_scoring.py) combines recent results, team pace and individual performance relative to teammates. Qualifying and race rankings use separate weights. Most form measures look back five rounds. The race model also considers recent retirements.

The scores describe the order the model expects. They aren't win probabilities. A driver with little recent data is particularly difficult to place, and unexpected incidents can change the result completely.

## Checking the predictions

```bash
python -m unittest discover -p 'test_*.py'
python backtest.py --year 2025 --tune-rounds 3 4 5 6 7 8 --holdout-rounds 9 10 11 12 13 14 --no-show
```

The offline tests check the calculations. To measure accuracy, the backtest compares predictions with real results and simple baselines. Mean absolute error measures the average number of positions missed. Spearman correlation measures how closely the predicted order follows the actual order.

I'm also experimenting with [circuit history](experiment_circuit_history.py). The question is whether past performance at the same circuit adds anything once recent form is already included.

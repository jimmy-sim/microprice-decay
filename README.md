# How fast does a microprice forecast go stale?

At a $99.99 bid and $100.01 ask, the midpoint is $100. But if the bid queue is much larger than the ask queue, the next price may be more likely to rise. I reproduced [Sasha Stoikov's microprice](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2970694), which learns a midpoint adjustment from the spread and top-of-book size imbalance. Then I asked whether that adjustment helps predict the *next second's midpoint* when the input quote is 0, 1, 5, or 10 seconds old.

[Walk through a real CVX forecast in the visual notebook](quote-replay.ipynb). The saved figures open on GitHub. Use the Colab link in the notebook to change the stock, decision time, or quote age.

## Method

I used Stoikov's [BAC and CVX samples and reference notebook](https://github.com/sstoikov/microprice/tree/4e5f29a843cb59f82bf3c64b0725642792048124), pinned to commit `4e5f29a843cb59f82bf3c64b0725642792048124`. The CSVs have one quote snapshot per second, not every exchange event. They have 22 observed trading dates, March 1–30, 2011, despite filenames ending in March 31. A tick is $0.01. I fitted each stock on the first 16 dates (through March 22) and evaluated on the last six (March 23–30).

The state is spread in ticks and imbalance `bid_size / (bid_size + ask_size)`. Like the notebook, I used 10 imbalance buckets and spreads up to 2 ticks for BAC, and 4 buckets and spreads up to 4 ticks for CVX. The size-weighted midpoint is `ask * imbalance + bid * (1 - imbalance)`. From training transitions, I estimated `Q` for unchanged midpoints, `T` for changed midpoints, and `r` for the expected one-step midpoint change. I mirrored bid and ask states to impose symmetry, then solved

`g1 = (I - Q)^(-1) r`, `B = (I - Q)^(-1) T`, and `G6 = g1 + B g1 + ... + B^5 g1`.

`midpoint + G6` is the learned forecast. `G6` is the **six-term approximation shown in the notebook**, not a proof that an infinite series converges. On these fitted matrices, the largest change between six and ten terms was under 0.00002 tick. The model predicts after a sequence of midpoint moves; I deliberately score it against a fixed one-second target. That mismatch is part of interpreting the results.

For the forecasting run, I parse the files without a header, validate cent prices and sizes, and pair training rows only when the next observation is exactly one second later on the same date. The pair must start and end in a modeled spread state. Following the reference's move support, I exclude training moves over one tick. I determine imbalance bucket edges from training quotes only and normalize all transition counts by the same origin count. Evaluation does **not** filter on future price moves. A decision at time `t` predicts the midpoint at `t+1` using the quote at `t-age`. All methods and ages use the same decision times and targets; I compare a delayed midpoint, delayed weighted midpoint, delayed microprice, and the currently observable midpoint at `t`.

## Held-out results

RMSE is in $0.01 ticks. Lower is better. Each BAC row uses the same 142,111 decisions; each CVX row uses the same 136,809 decisions.

| Stock | Input age (s) | Delayed midpoint | Delayed weighted | Delayed microprice | Fresh midpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| BAC | 0 | 0.12054 | 0.23963 | 0.27743 | 0.12054 |
| BAC | 1 | 0.16758 | 0.25521 | 0.28980 | 0.12054 |
| BAC | 5 | 0.28428 | 0.31975 | 0.34461 | 0.12054 |
| BAC | 10 | 0.38445 | 0.39695 | 0.41455 | 0.12054 |
| CVX | 0 | 0.61053 | 0.69208 | 0.61154 | 0.61053 |
| CVX | 1 | 0.86400 | 0.90702 | 0.85770 | 0.61053 |
| CVX | 5 | 1.56140 | 1.57265 | 1.55233 | 0.61053 |
| CVX | 10 | 2.17609 | 2.18211 | 2.16915 | 0.61053 |

![Next-second midpoint RMSE versus quote age](results/quote_age_rmse.png)

BAC's learned microprice loses to even the same-age midpoint on all six test days at every age. CVX's learned price is nearly tied with the fresh midpoint at age zero, then improves on the *same-age* midpoint by about 0.006–0.009 tick at ages 1–10 seconds. It wins that paired RMSE comparison on all six CVX days at those ages. For age one, the day-level mean RMSE difference (microprice minus same-age midpoint) is -0.00625 tick; a two-sided 95% Student-t interval across the six daily differences is [-0.00866, -0.00384]. This interval is descriptive with only six days. CVX's MAE still favors the midpoint, and the **fresh midpoint beats every delayed forecast**. In these samples, there is no input age at which the learned forecast beats the latest observable midpoint for a one-second target.

## Replication and audit

`reference_check.py` independently recreates the notebook's count construction and executes the author's functions from the downloaded notebook. The maximum difference in `G6` is below `6e-16` tick for BAC and `2e-16` tick for CVX. The clean estimator differs from the notebook by at most 0.0101 tick for BAC and 0.0663 tick for CVX. The largest CVX difference is a four-tick-spread, extreme-imbalance state: the notebook gives about -0.0625 tick, while the clean full-sample estimator gives -0.1288 tick. The notebook's raw floating point cutoff excludes 26,324 quotes that round to a four-tick spread. Applying the same cutoff to the clean estimator moves that state's estimate to -0.0674 tick; the rest reflects pairing and count conventions. The replication check preserves the notebook's first-row/header behavior, float spread filter, shifts after filtering, and spread-block `Q`. The held-out experiment uses the chronological construction described above.

The training audit records 271 BAC and 32,042 CVX supported pairs with moves over one tick that were excluded. The common test sample excludes 66 of 142,177 BAC rows and 5,364 of 142,173 CVX rows because one of the required time matches or spread states is unavailable. [Pooled scores](results/pooled_scores.csv), [daily scores and error sums](results/daily_scores.csv), [audit counts](results/data_audit.csv), and [per-state reference checks](results/reference_check.csv) make the numbers inspectable.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python microprice.py --download
.venv/bin/python reference_check.py
```

`--download` fetches the two CSVs and notebook from the pinned author commit into ignored `data/` and verifies their SHA256 hashes before every run. `microprice.py` writes the results and chart. The source repository does not provide a license file, so I do not redistribute its data or notebook here.

This is a price-prediction study, not a trading backtest. It does not model fills, fees, or market impact, and the March 2011 sample covers only two stocks and six held-out days. It cannot establish a profitable strategy or subsecond latency requirements.

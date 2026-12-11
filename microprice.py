"""Reproduce Stoikov's six-term microprice and test quote-age decay.

Run `python microprice.py --download` once, then `python microprice.py`.
The raw source files remain in ignored data/. Prices and errors use $0.01 ticks.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import t as student_t


SOURCE_COMMIT = "4e5f29a843cb59f82bf3c64b0725642792048124"
SOURCE_PREFIX = f"https://raw.githubusercontent.com/sstoikov/microprice/{SOURCE_COMMIT}/"
FILES = {
    "BAC_20110301_20110331.csv": "8e683125053558399717971e80a7a6dcec8b4a29120b721d6e1710333162dea0",
    "CVX_20110301_20110331.csv": "bea8ce463c0a204cdb1f2cfb52877f7da035e25d5050ae735cfd57564d8bf62d",
    "Microprice - Big Data Conference.ipynb": "7025178c60344d967e3e056e4c6c554604d01eaf3079161f38f8c92e95596b4c",
}
TICK = 0.01
TRAIN_DAYS = 16
AGES = (0, 1, 5, 10)
SPECS = {"BAC": (10, 2), "CVX": (4, 4)}
COLS = ["date", "time", "bid", "bid_size", "ask", "ask_size"]


def get_data(folder: Path, download: bool = False) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    for name, expected in FILES.items():
        path = folder / name
        if download and not path.exists():
            from urllib.parse import quote
            path.write_bytes(urlopen(SOURCE_PREFIX + quote(name), timeout=60).read())
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run with --download")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {path}: {actual}")


def read_quotes(path: Path) -> pd.DataFrame:
    """Source CSV has no header and uses bare carriage-return record endings."""
    q = pd.read_csv(path, header=None, names=COLS)
    if q[COLS].isna().any().any():
        raise ValueError(f"Missing source values in {path}")
    if q.duplicated(["date", "time"]).any():
        raise ValueError(f"Duplicate date/time in {path}")
    q = q.sort_values(["date", "time"], kind="stable").reset_index(drop=True)
    for side in ("bid", "ask"):
        cents = q[side].to_numpy() / TICK
        if not np.allclose(cents, np.rint(cents), atol=1e-7, rtol=0):
            raise ValueError(f"Non-cent {side} price in {path}")
        q[f"{side}_tick"] = np.rint(cents).astype(np.int64)
    if ((q.ask_tick <= q.bid_tick) | (q.bid_size <= 0) | (q.ask_size <= 0)).any():
        raise ValueError(f"Crossed quotes or nonpositive sizes in {path}")
    q["spread"] = q.ask_tick - q.bid_tick
    q["mid_tick"] = (q.bid_tick + q.ask_tick) / 2
    q["imb"] = q.bid_size / (q.bid_size + q.ask_size)
    q["weighted_tick"] = q.bid_tick + q.spread * q.imb
    return q


def one_second_pairs(q: pd.DataFrame) -> pd.DataFrame:
    """Join within a source date on exactly t+1, before any spread filtering."""
    nxt = q[["date", "time", "spread", "mid_tick", "imb"]].copy()
    nxt["time"] -= 1
    nxt = nxt.rename(columns={"spread": "next_spread", "mid_tick": "next_mid_tick", "imb": "next_imb"})
    return q.merge(nxt, on=["date", "time"], how="left", validate="one_to_one")


def bucket(imb: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges[1:-1], imb, side="right")


def fit(q: pd.DataFrame, n_bins: int, n_spreads: int) -> dict:
    """Fit Q (no mid move), T (mid move), and expected move r in tick units.

    Only exact one-second, same-date pairs with modeled origin and destination
    spread and a move of at most one tick enter the Markov estimate. The same
    origin count normalizes Q, T, and r. Mirroring imposes bid/ask symmetry.
    """
    candidate = q[q.spread.between(1, n_spreads)]
    edges = np.quantile(candidate.imb, np.linspace(0, 1, n_bins + 1))
    if np.unique(edges).size != edges.size:
        raise ValueError("Repeated imbalance quantile edges")
    p = one_second_pairs(q)
    n_exact = int(p.next_mid_tick.notna().sum())
    p = p[p.spread.between(1, n_spreads) & p.next_spread.between(1, n_spreads)].copy()
    n_supported = len(p)
    p["move"] = p.next_mid_tick - p.mid_tick
    n_large = int((p.move.abs() > 1).sum())
    p = p[p.move.abs() <= 1]
    n = n_bins * n_spreads
    origin = (p.spread.to_numpy(dtype=int) - 1) * n_bins + bucket(p.imb.to_numpy(), edges)
    dest = (p.next_spread.to_numpy(dtype=int) - 1) * n_bins + bucket(p.next_imb.to_numpy(), edges)
    move = p.move.to_numpy(dtype=float)
    origin = np.r_[origin, (origin // n_bins) * n_bins + n_bins - 1 - origin % n_bins]
    dest = np.r_[dest, (dest // n_bins) * n_bins + n_bins - 1 - dest % n_bins]
    move = np.r_[move, -move]
    counts = np.bincount(origin, minlength=n).astype(float)
    if np.any(counts == 0):
        raise ValueError(f"Empty model states: {np.where(counts == 0)[0].tolist()}")
    qc = np.zeros((n, n)); tc = np.zeros((n, n))
    still = move == 0
    np.add.at(qc, (origin[still], dest[still]), 1)
    np.add.at(tc, (origin[~still], dest[~still]), 1)
    Q, T = qc / counts[:, None], tc / counts[:, None]
    r = np.bincount(origin, weights=move, minlength=n) / counts
    g1 = solve(np.eye(n) - Q, r, assume_a="gen")
    B = solve(np.eye(n) - Q, T, assume_a="gen")
    terms = []
    term = g1.copy()
    for _ in range(10):
        terms.append(term.copy()); term = B @ term
    adj6 = np.sum(terms[:6], axis=0)
    adj10 = np.sum(terms, axis=0)
    return {"edges": edges, "adjustment": adj6, "g1": g1, "Q": Q, "T": T,
            "counts": counts, "n_bins": n_bins, "n_spreads": n_spreads,
            "exact_pairs": n_exact, "supported_pairs": n_supported,
            "large_moves_excluded": n_large, "fit_pairs": len(p),
            "max_g6_g10_tick": float(np.max(np.abs(adj6 - adj10)))}


def forecast(q: pd.DataFrame, model: dict) -> np.ndarray:
    state = (q.spread.to_numpy(dtype=int) - 1) * model["n_bins"] + bucket(q.imb.to_numpy(), model["edges"])
    if np.any((state < 0) | (state >= len(model["adjustment"]))):
        raise ValueError("Forecast requested outside fitted spread states")
    return q.mid_tick.to_numpy() + model["adjustment"][state]


def evaluate(q: pd.DataFrame, model: dict, symbol: str) -> tuple[list[dict], list[dict], dict]:
    """Use identical decisions/targets for all ages and four estimators."""
    indexed = q.set_index(["date", "time"])
    if not indexed.index.is_unique:
        raise ValueError("Duplicate held-out date/time")
    day = q.date.to_numpy(); clock = q.time.to_numpy()
    sources = {}
    for age in AGES:
        ix = pd.MultiIndex.from_arrays([day, clock - age], names=["date", "time"])
        sources[age] = indexed.reindex(ix).reset_index(drop=True)
    ix = pd.MultiIndex.from_arrays([day, clock + 1], names=["date", "time"])
    target = indexed.reindex(ix).mid_tick.to_numpy()
    common = np.isfinite(target)
    for src in sources.values():
        common &= src.spread.between(1, model["n_spreads"]).to_numpy()
    decisions = q.loc[common, ["date", "time"]].reset_index(drop=True)
    target = target[common]
    fresh_mid = sources[0].loc[common, "mid_tick"].to_numpy()
    daily, pooled = [], []
    for age, src in sources.items():
        src = src.loc[common].reset_index(drop=True)
        predictions = {"midpoint": src.mid_tick.to_numpy(),
                       "weighted": src.weighted_tick.to_numpy(),
                       "microprice": forecast(src, model),
                       "fresh_midpoint": fresh_mid}
        for method, pred in predictions.items():
            error = pred - target
            frame = pd.DataFrame({"date": decisions.date, "squared": error**2, "absolute": np.abs(error)})
            for date, group in frame.groupby("date", sort=True):
                daily.append({"symbol": symbol, "date": pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(date)),
                              "age_seconds": age, "method": method, "n": len(group),
                              "sum_sq": group.squared.sum(), "sum_abs": group.absolute.sum(),
                              "rmse_ticks": np.sqrt(group.squared.mean()), "mae_ticks": group.absolute.mean()})
            pooled.append({"symbol": symbol, "age_seconds": age, "method": method,
                           "n": len(error), "rmse_ticks": np.sqrt(np.mean(error**2)),
                           "mae_ticks": np.mean(np.abs(error))})
    audit = {"symbol": symbol, "test_rows": len(q), "common_test_rows": len(decisions),
             "excluded_test_rows": len(q) - len(decisions),
             "first_test_date": str((pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(day.min()))).date()),
             "last_test_date": str((pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(day.max()))).date())}
    return daily, pooled, audit


def plot_decay(scores: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=False)
    style = {"midpoint": ("#555555", "o"), "weighted": ("#2a8f9f", "s"),
             "microprice": ("#cc643d", "^"), "fresh_midpoint": ("#111111", None)}
    for ax, symbol in zip(axes, SPECS):
        part = scores[scores.symbol == symbol]
        for method, (color, marker) in style.items():
            rows = part[part.method == method].sort_values("age_seconds")
            ax.plot(rows.age_seconds, rows.rmse_ticks, label=method.replace("_", " "),
                    color=color, marker=marker, linewidth=1.8)
        ax.set(title=symbol, xlabel="Age of model input (seconds)", xticks=AGES)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Next-second midpoint RMSE (ticks)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, .99))
    fig.tight_layout(rect=(0, 0, 1, .86))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="download and verify the pinned author files")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    get_data(args.data, args.download)
    args.results.mkdir(exist_ok=True, parents=True)
    daily, pooled, audits = [], [], []
    for symbol, (bins, spreads) in SPECS.items():
        q = read_quotes(args.data / f"{symbol}_20110301_20110331.csv")
        days = np.sort(q.date.unique())
        if len(days) != 22:
            raise ValueError(f"Expected 22 observed dates for {symbol}")
        train = q[q.date.isin(days[:TRAIN_DAYS])].copy()
        test = q[q.date.isin(days[TRAIN_DAYS:])].copy()
        model = fit(train, bins, spreads)
        d, p, audit = evaluate(test, model, symbol)
        daily.extend(d); pooled.extend(p)
        raw_spread = q.ask - q.bid
        float_boundary_lost = int(((q.spread == spreads) & (raw_spread > spreads * TICK)).sum())
        audits.append({"symbol": symbol, "source_rows": len(q), "source_days": len(days),
                       "train_rows": len(train), "train_days": TRAIN_DAYS,
                       "test_days": len(days) - TRAIN_DAYS, **{k: v for k, v in model.items() if k in
                       ("exact_pairs", "supported_pairs", "large_moves_excluded", "fit_pairs", "max_g6_g10_tick")},
                       "float_boundary_lost_in_reference": float_boundary_lost, **audit})
    daily_df = pd.DataFrame(daily); pooled_df = pd.DataFrame(pooled)
    daily_df.to_csv(args.results / "daily_scores.csv", index=False, float_format="%.10g")
    pooled_df.to_csv(args.results / "pooled_scores.csv", index=False, float_format="%.10g")
    pd.DataFrame(audits).to_csv(args.results / "data_audit.csv", index=False, float_format="%.10g")
    plot_decay(pooled_df, args.results / "quote_age_rmse.png")
    print(pooled_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nDaily paired RMSE differences (microprice minus same-age midpoint):")
    for symbol in SPECS:
        for age in AGES:
            d = daily_df[(daily_df.symbol == symbol) & (daily_df.age_seconds == age)]
            pivot = d.pivot(index="date", columns="method", values="rmse_ticks")
            diff = pivot.microprice - pivot.midpoint
            half = student_t.ppf(.975, len(diff)-1) * diff.std(ddof=1) / np.sqrt(len(diff))
            print(f"{symbol} {age:2d}s: mean {diff.mean():+.5f} ticks, 95% day-t CI [{diff.mean()-half:+.5f}, {diff.mean()+half:+.5f}], wins {(diff<0).sum()}/{len(diff)} days")


if __name__ == "__main__":
    main()

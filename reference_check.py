"""Check an independent, notebook-compatible count construction against Stoikov's functions.

This intentionally preserves the notebook's header, float spread filter, shift,
and spread-block choices. It is only a replication check; microprice.py uses
chronological pairs and coherent transition counts for held-out forecasts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import block_diag, solve

from microprice import SPECS, TRAIN_DAYS, get_data, read_quotes, fit, evaluate


def notebook_functions(notebook: Path) -> dict:
    cells = json.loads(notebook.read_text())["cells"]
    ns = {"pd": pd, "np": np, "block_diag": block_diag}
    for i in (4, 20, 21):
        exec("".join(cells[i]["source"]), ns)
    return ns


def six_terms(g1: np.ndarray, b: np.ndarray) -> np.ndarray:
    total = np.zeros_like(g1)
    term = g1.copy()
    for _ in range(6):
        total += term
        term = b @ term
    return total


def independent_reference(path: Path, n_bins: int, n_spreads: int) -> tuple[np.ndarray, np.ndarray]:
    # The notebook treats the first data row as a CSV header.
    q = pd.read_csv(path)
    q.columns = ["date", "time", "bid", "bid_size", "ask", "ask_size"]
    raw_spread = q.ask - q.bid
    tick = round(raw_spread[raw_spread > 0].min() * 100) / 100
    q["spread"] = np.round(raw_spread / tick) * tick
    # Its `T.spread = ...` creates an attribute that shadows the new column.
    q = q[(raw_spread <= n_spreads * tick) & (raw_spread > 0)].copy()
    q["mid"] = (q.bid + q.ask) / 2
    q["imb_bucket"] = pd.qcut(q.bid_size / (q.bid_size + q.ask_size), n_bins, labels=False)
    for source, target in (("spread", "next_spread"), ("mid", "next_mid"),
                           ("imb_bucket", "next_bucket")):
        q[target] = q[source].shift(-1)
    q["dmid"] = np.round((q.next_mid - q.mid) / tick * 2) * tick / 2
    q = q[q.dmid.between(-1.1 * tick, 1.1 * tick)].copy()
    mirror = q.copy()
    mirror["imb_bucket"] = n_bins - 1 - mirror.imb_bucket
    mirror["next_bucket"] = n_bins - 1 - mirror.next_bucket
    mirror["dmid"] = -mirror.dmid
    q = pd.concat([q, mirror], ignore_index=True)
    n = n_bins * n_spreads
    origin = (np.rint(q.spread / tick).astype(int) - 1) * n_bins + q.imb_bucket.to_numpy(dtype=int)
    destination = (np.rint(q.next_spread / tick).astype(int) - 1) * n_bins + q.next_bucket.to_numpy(dtype=int)
    move = np.rint(q.dmid / tick * 2).astype(int)
    qc = np.zeros((n, n)); rc = np.zeros((n, 4)); tc = np.zeros((n, n))
    still = move == 0
    # The notebook's Q is block diagonal by spread, regardless of next spread.
    next_bin = q.next_bucket.to_numpy(dtype=int)
    q_destination = (origin // n_bins) * n_bins + next_bin
    np.add.at(qc, (origin[still], q_destination[still]), 1)
    move_codes = {-2: 0, -1: 1, 1: 2, 2: 3}
    moved_rows = np.where(~still)[0]
    np.add.at(rc, (origin[moved_rows], [move_codes[int(move[i])] for i in moved_rows]), 1)
    in_state = (destination >= 0) & (destination < n)
    np.add.at(tc, (origin[~still & in_state], destination[~still & in_state]), 1)
    denom_r = qc.sum(axis=1) + rc.sum(axis=1)
    denom_t = qc.sum(axis=1) + tc.sum(axis=1)
    Q = qc / denom_r[:, None]
    R = rc / denom_r[:, None]
    T = tc / denom_t[:, None]
    g1 = solve(np.eye(n) - Q, R @ (np.array([-2, -1, 1, 2]) * tick / 2))
    B = solve(np.eye(n) - Q, T)
    return g1, six_terms(g1, B)


def synthetic_checks() -> None:
    rows = pd.DataFrame([
        [1, 10, 100.00, 1, 100.01, 3],
        [1, 11, 100.00, 2, 100.01, 2],
        [1, 13, 100.01, 3, 100.02, 1],
        [2, 10, 100.02, 1, 100.03, 3],
    ], columns=["date", "time", "bid", "bid_size", "ask", "ask_size"])
    from microprice import one_second_pairs
    p = one_second_pairs(rows.assign(spread=1, mid_tick=[10000.5, 10000.5, 10001.5, 10002.5], imb=[.25, .5, .75, .25]))
    assert p.next_mid_tick.notna().tolist() == [True, False, False, False]
    assert p.loc[0, "next_mid_tick"] == 10000.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    get_data(args.data)
    synthetic_checks()
    ns = notebook_functions(args.data / "Microprice - Big Data Conference.ipynb")
    results = []
    for symbol, (bins, spreads) in SPECS.items():
        path = args.data / f"{symbol}_20110301_20110331.csv"
        q = read_quotes(path)
        assert len(q) == {"BAC": 521128, "CVX": 521261}[symbol]
        assert q.date.nunique() == 22 and q.date.min() == 40603 and q.date.max() == 40632
        assert q.duplicated(["date", "time"]).sum() == 0
        ns.update(n_imb=bins, n_spread=spreads)
        import os
        original_cwd = os.getcwd()
        try:
            os.chdir(args.data)
            data = ns["get_df"](symbol)
            prepped, tick = ns["prep_data_sym"](data, bins, 1, spreads)
            g1, B, *_ = ns["estimate"](prepped)
        finally:
            os.chdir(original_cwd)
        author_g6 = six_terms(g1, B)
        own_g1, own_g6 = independent_reference(path, bins, spreads)
        max_g1 = np.max(np.abs(g1 - own_g1)) / tick
        max_g6 = np.max(np.abs(author_g6 - own_g6)) / tick
        assert max_g1 < 1e-9 and max_g6 < 1e-9, (symbol, max_g1, max_g6)
        clean = fit(q, bins, spreads)
        raw_spread = q.ask - q.bid
        float_cutoff = fit(q[raw_spread <= spreads * tick].copy(), bins, spreads)
        assert np.allclose((clean["Q"] + clean["T"]).sum(axis=1), 1)
        flip = np.arange(bins * spreads).reshape(spreads, bins)[:, ::-1].ravel()
        assert np.max(np.abs(clean["adjustment"] + clean["adjustment"][flip])) < 1e-10
        assert np.max(np.abs(clean["Q"] - clean["Q"][flip][:, flip])) < 1e-10
        days = np.sort(q.date.unique())
        train = q[q.date.isin(days[:TRAIN_DAYS])].copy()
        test = q[q.date.isin(days[TRAIN_DAYS:])].copy()
        trained = fit(train, bins, spreads)
        # Regression for accidental leakage: alter all held-out size inputs,
        # repeat the same split, and verify every fitted array stays fixed.
        altered = q.copy()
        held_out = altered.date.isin(days[TRAIN_DAYS:])
        altered.loc[held_out, "bid_size"] *= 7
        altered.loc[held_out, "imb"] = altered.loc[held_out, "bid_size"] / (
            altered.loc[held_out, "bid_size"] + altered.loc[held_out, "ask_size"])
        retrained = fit(altered[altered.date.isin(days[:TRAIN_DAYS])], bins, spreads)
        for key in ("edges", "adjustment", "g1", "Q", "T", "counts"):
            assert np.array_equal(trained[key], retrained[key]), (symbol, key)
        daily, pooled, audit = evaluate(test, trained, symbol)
        assert len({row["n"] for row in pooled}) == 1
        assert all(sum(r["n"] for r in daily if r["age_seconds"] == age and r["method"] == "midpoint")
                   == audit["common_test_rows"] for age in (0, 1, 5, 10))
        for state in range(bins * spreads):
            results.append({"symbol": symbol, "spread_ticks": state // bins + 1,
                            "imbalance_bucket": state % bins + 1,
                            "author_g1_ticks": g1[state] / tick,
                            "replicated_g1_ticks": own_g1[state] / tick,
                            "author_g6_ticks": author_g6[state] / tick,
                            "replicated_g6_ticks": own_g6[state] / tick,
                            "clean_g6_ticks": clean["adjustment"][state],
                            "float_cutoff_clean_g6_ticks": float_cutoff["adjustment"][state]})
        delta = clean["adjustment"] - author_g6 / tick
        worst = np.argmax(np.abs(delta))
        print(f"{symbol}: notebook parity max G1 {max_g1:.3g}, G6 {max_g6:.3g} ticks; "
              f"clean vs notebook max {np.max(np.abs(delta)):.5f} ticks "
              f"at spread {worst // bins + 1}, bucket {worst % bins + 1}")
    args.results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.results / "reference_check.csv", index=False, float_format="%.10g")
    print(f"numpy {np.__version__}, pandas {pd.__version__}, scipy {__import__('scipy').__version__}")


if __name__ == "__main__":
    main()

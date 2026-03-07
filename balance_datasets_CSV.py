#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Mar  7 13:22:14 2026

@author: ron.teichner
"""

#!/usr/bin/env python3
"""
Balance a CSV by dataset by removing entire Id groups.

- Reports, per dataset: number of rows and number of unique Ids (before & after)
- Balances primarily by ROWS while removing complete Ids (within each dataset)
- Randomly selects Ids to remove (seedable)

Input CSV is expected to contain at least:
  - 'dataset' (categorical)
  - 'Id'      (group identifier)
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def report(df: pd.DataFrame, title: str) -> None:
    """Print rows + unique Id counts per dataset."""
    rows = df.groupby("dataset").size().rename("rows")
    ids = df.groupby("dataset")["Id"].nunique().rename("unique_ids")
    rep = pd.concat([rows, ids], axis=1).sort_index()
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(rep.to_string())
    print("=" * 80)
    print(f"Total rows: {len(df):,}")
    print(f"Total datasets: {df['dataset'].nunique()}")
    print("=" * 80)


def greedy_keep_ids(ids, sizes, target_rows, rng, trials=2000):
    """
    Randomized greedy:
      - shuffle IDs
      - keep adding if it doesn't exceed target_rows
    Returns keep_set, achieved_rows
    """
    best_keep = set()
    best_sum = -1

    ids = np.array(ids)
    sizes = np.array(sizes)

    for _ in range(trials):
        perm = rng.permutation(len(ids))
        total = 0
        keep_idx = []

        for j in perm:
            s = int(sizes[j])
            if total + s <= target_rows:
                total += s
                keep_idx.append(j)
            if total == target_rows:
                # Perfect hit
                keep = set(ids[keep_idx].tolist())
                return keep, total

        if total > best_sum:
            best_sum = total
            best_keep = set(ids[keep_idx].tolist())

    return best_keep, best_sum


def balance_by_rows_remove_full_ids(df, rng, trials=2000):
    """
    Balance datasets by ROWS, but only by removing COMPLETE Id groups.
    1) Compute target_rows as min rows among datasets
    2) For each dataset, pick subset of Ids to KEEP (sum rows <= target_rows, as large as possible)
    3) Set global final_target = min(achieved_rows across datasets) so everyone can match it
    4) Re-run selection per dataset against final_target (try to hit exact, else closest <=)
    """
    # Size of each (dataset, Id) group
    gsize = df.groupby(["dataset", "Id"]).size().rename("rows_per_id").reset_index()

    # Total rows by dataset
    total_rows = df.groupby("dataset").size()
    initial_target = int(total_rows.min())

    print(f"\nInitial target (min dataset rows): {initial_target}")

    # First pass: best possible <= initial_target for each dataset
    achieved = {}
    keep_map = {}

    for dset, sub in gsize.groupby("dataset"):
        ids = sub["Id"].tolist()
        sizes = sub["rows_per_id"].tolist()
        keep_ids, keep_rows = greedy_keep_ids(ids, sizes, initial_target, rng, trials=trials)
        keep_map[dset] = keep_ids
        achieved[dset] = keep_rows

    final_target = int(min(achieved.values()))
    print(f"Final target chosen (min achievable rows after whole-Id constraint): {final_target}")

    # Second pass: enforce selection against final_target (attempt exact hit)
    keep_map2 = {}
    achieved2 = {}

    for dset, sub in gsize.groupby("dataset"):
        ids = sub["Id"].tolist()
        sizes = sub["rows_per_id"].tolist()
        keep_ids, keep_rows = greedy_keep_ids(ids, sizes, final_target, rng, trials=trials)
        keep_map2[dset] = keep_ids
        achieved2[dset] = keep_rows

    # Build boolean mask for rows to keep (dataset-specific Id keep-sets)
    keep_mask = df.apply(lambda r: r["Id"] in keep_map2[r["dataset"]], axis=1)
    df_balanced = df.loc[keep_mask].copy()

    return df_balanced, initial_target, final_target, achieved, achieved2


def balance_by_ids_count(df, rng):
    """
    Alternative mode: balance datasets by NUMBER OF UNIQUE IDS (exactly),
    by removing whole Id groups. Row counts may differ after.
    """
    ids_per_dataset = df.groupby("dataset")["Id"].nunique()
    target_ids = int(ids_per_dataset.min())
    print(f"\nTarget unique Ids (min across datasets): {target_ids}")

    remove_sets = {}
    for dset, sub in df.groupby("dataset"):
        ids = sub["Id"].drop_duplicates().to_numpy()
        n_remove = int(len(ids) - target_ids)
        if n_remove <= 0:
            remove_sets[dset] = set()
            continue
        remove_ids = set(rng.choice(ids, size=n_remove, replace=False).tolist())
        remove_sets[dset] = remove_ids

    keep_mask = df.apply(lambda r: r["Id"] not in remove_sets[r["dataset"]], axis=1)
    df_balanced = df.loc[keep_mask].copy()
    return df_balanced, target_ids


def main():
    ap = argparse.ArgumentParser(description="Count rows per dataset, then balance by removing complete Ids.")
    ap.add_argument("-i", "--input", required=True, help="Input CSV path")
    ap.add_argument("-o", "--output", required=True, help="Output balanced CSV path")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    ap.add_argument("--mode", choices=["rows", "ids"], default="rows",
                    help="Balance by 'rows' (default) or by 'ids' (exact IDs per dataset)")
    ap.add_argument("--trials", type=int, default=3000,
                    help="Random trials for row-balancing knapsack search (higher = closer to target, slower)")
    args = ap.parse_args()

    inp = Path(args.input)
    outp = Path(args.output)

    df = pd.read_csv(inp)

    # Basic validation
    required = {"dataset", "Id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")

    rng = np.random.default_rng(args.seed)

    report(df, title="INPUT REPORT (before balancing)")

    if args.mode == "rows":
        df_bal, initial_target, final_target, achieved1, achieved2 = balance_by_rows_remove_full_ids(
            df, rng, trials=args.trials
        )
        # Report whether perfectly balanced by rows:
        rows_after = df_bal.groupby("dataset").size()
        all_equal = rows_after.nunique() == 1
        if not all_equal:
            print("\nWARNING: Not all datasets ended with exactly the same row count.")
            print("This can happen because we remove whole Id groups of varying sizes.")
            print("Try increasing --trials or choose --mode ids if you need exact balancing criteria.")
        else:
            print("\nSuccess: All datasets have identical row counts after balancing.")

    else:  # mode == "ids"
        df_bal, target_ids = balance_by_ids_count(df, rng)

    report(df_bal, title="OUTPUT REPORT (after balancing)")

    # Save
    df_bal.to_csv(outp, index=False)
    print(f"\nSaved balanced CSV to: {outp.resolve()}")


if __name__ == "__main__":
    main()
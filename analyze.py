"""analyze.py

Top factors: km_since_service and avg_daily_km are the strongest separators between cars
that later broke down and those that did not. Cars with higher km_since_service and
higher avg_daily_km have a higher risk of breakdown in this dataset.

This script performs a simple, transparent analysis using pandas (no heavy ML):
- compares group means and computes Cohen's d for effect size per column
- selects columns with meaningful effect sizes
- builds a weighted 0-100 risk score using only those columns
- prints the top 10 cars by risk

Run: pip install pandas
      python analyze.py
"""

from typing import List
import math
import pandas as pd

DF_PATH = "fleet_history.csv"
NUMERIC_COLS = [
    "odometer_km",
    "km_since_service",
    "avg_daily_km",
    "load_factor",
    "age_years",
]


def cohen_d(a: pd.Series, b: pd.Series) -> float:
    """Compute Cohen's d for two samples a (broke) and b (not broke)."""
    na = a.dropna()
    nb = b.dropna()
    na_n = len(na)
    nb_n = len(nb)
    if na_n < 2 or nb_n < 2:
        return 0.0
    ma = na.mean()
    mb = nb.mean()
    sa = na.std(ddof=1)
    sb = nb.std(ddof=1)
    # pooled standard deviation
    pooled = math.sqrt(((na_n - 1) * sa * sa + (nb_n - 1) * sb * sb) / float(na_n + nb_n - 2))
    if pooled == 0:
        return 0.0
    return (ma - mb) / pooled


def describe_separation(df: pd.DataFrame, cols: List[str]):
    """Compare each column between broke_down == 1 and == 0 and print stats.

    Returns a list of columns that meaningfully separate the groups (by Cohen's d).
    """
    group_broke = df[df["broke_down"] == 1]
    group_ok = df[df["broke_down"] == 0]

    separating = []
    print("Column comparison between broke (1) and not-broke (0):\n")
    for c in cols:
        a = group_broke[c]
        b = group_ok[c]
        ma = a.mean()
        mb = b.mean()
        sa = a.std(ddof=1)
        sb = b.std(ddof=1)
        n_a = a.count()
        n_b = b.count()
        d = cohen_d(a, b)
        print(f"{c}: broke_mean={ma:.3f}, ok_mean={mb:.3f}, broke_n={n_a}, ok_n={n_b}, d={d:.3f}")
        # heuristic: consider a column separating if |d| >= 0.5 (medium effect)
        if abs(d) >= 0.5:
            separating.append((c, d, ma - mb))
    print("\nColumns considered to separate the groups (|Cohen's d| >= 0.5):")
    for c, d, diff in separating:
        print(f" - {c}: d={d:.3f}, mean_diff={diff:.3f}")
    if not separating:
        print(" (none met the threshold; consider lowering the threshold or inspecting raw distributions)")
    print()
    return separating


def build_risk_score(df: pd.DataFrame, separating_cols: List[tuple]) -> pd.DataFrame:
    """Build a simple 0-100 risk score using only separating columns.

    Strategy:
    - For each separating column, compute a 0..1 scaled score per car using min-max scaling
      where the direction is chosen so that larger scaled values mean higher risk.
    - Weight each column by the absolute mean difference between broke and ok groups.
    - Combine weighted scores and rescale to 0..100.
    """
    if not separating_cols:
        # fallback: return zero risk for all
        df = df.copy()
        df["risk_score"] = 0.0
        return df

    # determine direction and min/max for scaling
    col_info = []  # list of (col, weight, higher_is_risk, min, max)
    weights = []
    for col, d, mean_diff in separating_cols:
        # weight by absolute mean difference (stronger separation -> higher weight)
        weight = abs(mean_diff)
        weights.append(weight)
    # normalize weights
    total_w = sum(weights) if sum(weights) > 0 else 1.0

    for i, (col, d, mean_diff) in enumerate(separating_cols):
        higher_is_risk = mean_diff > 0
        col_min = df[col].min()
        col_max = df[col].max()
        if col_max == col_min:
            # avoid division by zero
            col_max = col_min + 1.0
        col_info.append((col, weights[i] / total_w, higher_is_risk, col_min, col_max))

    # compute scaled scores
    df = df.copy()
    combined = 0.0
    # initialize risk column
    df["_combined"] = 0.0
    for col, w, higher_is_risk, mn, mx in col_info:
        # min-max scale to 0..1
        if higher_is_risk:
            scaled = (df[col] - mn) / (mx - mn)
        else:
            # if lower values indicate higher risk, invert the scale
            scaled = (mx - df[col]) / (mx - mn)
        # clamp
        scaled = scaled.clip(0.0, 1.0)
        df[f"_s_{col}"] = scaled
        df["_combined"] = df["_combined"] + w * scaled

    # scale combined 0..1 to 0..100
    min_comb = df["_combined"].min()
    max_comb = df["_combined"].max()
    if max_comb == min_comb:
        df["risk_score"] = (df["_combined"] - min_comb) * 100.0
    else:
        df["risk_score"] = (df["_combined"] - min_comb) / (max_comb - min_comb) * 100.0

    # drop helper columns if you prefer (keep scaled cols for inspection)
    return df


def main():
    df = pd.read_csv(DF_PATH)
    print(f"Loaded {len(df)} rows from {DF_PATH}\n")

    # 1) Compare columns
    separating = describe_separation(df, NUMERIC_COLS)

    # 2) Build risk score using only separating columns
    selected = [(c, d, diff) for (c, d, diff) in separating]
    df_scored = build_risk_score(df, selected)

    # 3) Rank cars by risk and print top 10
    top10 = df_scored.sort_values("risk_score", ascending=False).head(10)

    print("Top 10 cars by risk score (0-100):\n")
    for _, r in top10.iterrows():
        contribs = []
        for col in NUMERIC_COLS:
            if f"_s_{col}" in r.index:
                contribs.append(f"{col}={r[f'_s_{col}']:.2f}")
        print(f"{r['car_id']}: risk={r['risk_score']:.1f} -- {' '.join(contribs)}")

    # also print a compact table
    print("\nTop 10 full rows:\n")
    print(top10[["car_id", "risk_score"] + NUMERIC_COLS].to_string(index=False))


if __name__ == "__main__":
    main()

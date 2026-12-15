# -*- coding: utf-8 -*-

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


# ============================================================
# 1. Files and analysis settings
# ============================================================

BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

ENV_FILE = BASE_DIR / "metadata_env3.csv"
SUM_FILE = BASE_DIR / "metadata_sum.csv"
OUT_DIR = BASE_DIR / "RF_event_PDP_ALE"

TARGET = "HPBRA"

FEATURES = [
    "Human1",
    "HumanS",
    "Temp",
    "RH",
    "Airflow",
    "PM2.5",
    "PM10",
    "Out_PM10",
    "Out_PM2.5",
    "Out_T",
    "Out_RH",
]

TARGET_FEATURES = ["HumanS", "RH", "Temp"]

FEATURE_LABELS = {
    "HumanS": "Cumulative passenger volume",
    "RH": "Relative humidity (%)",
    "Temp": "In-carriage air temperature (\N{DEGREE SIGN}C)",
}

TYPE_MAP = {
    "Touch_surface": "Contact surface",
    "Contact surface": "Contact surface",
    "Vent": "Vent",
}

GROUP_COLORS = {
    "Contact surface": "#F4A7A3",
    "Vent": "#67D5D4",
}

RF_PARAMS = {
    "Contact surface": {
        "n_estimators": 500,
        "min_samples_split": 3,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "max_depth": 20,
        "criterion": "squared_error",
        "bootstrap": True,
    },
    "Vent": {
        "n_estimators": 1500,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "max_depth": None,
        "criterion": "squared_error",
        "bootstrap": True,
    },
}

SEED = 123
N_BOOT = 1000
N_BINS = 10
LOWER_Q = 0.05
UPPER_Q = 0.95
MIN_EVENTS_PER_SIDE = 3
N_JOBS = -1


# ============================================================
# 2. Read only the specified columns from each input file
# ============================================================

def read_columns(path, columns):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8-sig") as handle:
        header = handle.readline()

    sep = "\t" if header.count("\t") > header.count(",") else ","

    df = pd.read_csv(
        path,
        sep=sep,
        encoding="utf-8-sig",
        dtype=str,
        usecols=lambda name: name.strip() in columns,
    )

    df.columns = df.columns.str.strip()

    missing = [name for name in columns if name not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    df = df.loc[:, columns].copy()

    for name in columns:
        df[name] = df[name].str.strip()

    return df.replace("", np.nan)


# ============================================================
# 3. Use env3 for modeling and sum for event information
# ============================================================

def load_data():
    env_columns = ["SampleID", "Type", TARGET] + FEATURES
    event_columns = ["SampleID", "Line", "Date", "Time_day"]

    env = read_columns(ENV_FILE, env_columns)
    meta = read_columns(SUM_FILE, event_columns)

    # Only the two target interfaces are included.
    env["Type"] = env["Type"].map(TYPE_MAP)
    env = env.loc[env["Type"].notna()].copy()

    if env["SampleID"].isna().any():
        raise ValueError("Missing SampleID in metadata_env3.csv.")

    duplicate_ids = env.loc[
        env["SampleID"].duplicated(keep=False), "SampleID"
    ].unique()

    if len(duplicate_ids):
        raise ValueError(
            f"Duplicate SampleID values in metadata_env3.csv: "
            f"{duplicate_ids.tolist()}"
        )

    # HPBRA and every predictor are taken exclusively from env3.
    numeric_cols = FEATURES + [TARGET]

    for name in numeric_cols:
        env[name] = pd.to_numeric(env[name], errors="coerce")

    env[numeric_cols] = env[numeric_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    incomplete = env[numeric_cols].isna().any(axis=1)
    print("Samples with incomplete modeling data:", int(incomplete.sum()))

    if incomplete.any():
        print("Excluded SampleID values:", env.loc[incomplete, "SampleID"].tolist())

    env = env.loc[~incomplete].copy()

    if env.empty:
        raise ValueError("No complete modeling samples remain in metadata_env3.csv.")

    # Extra samples in metadata_sum.csv are ignored.
    meta = meta.loc[meta["SampleID"].isin(env["SampleID"])].copy()

    # Normalize event fields before checking for conflicting assignments.
    meta["Time_day"] = meta["Time_day"].str.lower()
    meta["Date"] = pd.to_datetime(
        meta["Date"],
        format="%Y%m%d",
        errors="coerce",
    ).dt.strftime("%Y%m%d")

    # Repeated identical event records are harmless.
    meta = meta.drop_duplicates(subset=event_columns)

    conflicting = meta.loc[
        meta["SampleID"].duplicated(keep=False), "SampleID"
    ].unique()

    if len(conflicting):
        raise ValueError(
            "Conflicting event assignments in metadata_sum.csv for: "
            + ", ".join(conflicting)
        )

    # Keep all eligible env3 rows and explicitly check for missing matches.
    data = env.merge(
        meta,
        on="SampleID",
        how="left",
        validate="one_to_one",
        sort=False,
        indicator=True,
    )

    unmatched = data["_merge"].ne("both")
    if unmatched.any():
        raise ValueError(
            "Modeling samples missing from metadata_sum.csv: "
            + ", ".join(data.loc[unmatched, "SampleID"])
        )

    data = data.drop(columns="_merge")

    bad_event = (
        data[["Line", "Date", "Time_day"]].isna().any(axis=1)
        | ~data["Time_day"].isin(["am", "pm"])
    )

    if bad_event.any():
        raise ValueError(
            "Invalid Line, Date, or Time_day for: "
            + ", ".join(data.loc[bad_event, "SampleID"])
        )

    data["EventID"] = (
        data["Line"] + "_" + data["Date"] + "_" + data["Time_day"]
    )

    data = data.reset_index(drop=True)

    group_counts = data.groupby("Type").agg(
        N_samples=("SampleID", "size"),
        N_events=("EventID", "nunique"),
    )

    print("\nSamples and sampling events:")
    print(group_counts.to_string())
    print("\nTotal distinct events:", data["EventID"].nunique())

    for group in RF_PARAMS:
        n_events = data.loc[data["Type"] == group, "EventID"].nunique()
        if n_events < 2:
            raise ValueError(f"Fewer than two sampling events for {group}.")

    return data


# ============================================================
# 4. Calculate PDP and first-order ALE on the same grid
# ============================================================

def calculate_curves(model, X, column_index):
    x = X[:, column_index]
    sorted_x = np.sort(x)

    # Observed order statistics give nonempty intervals after ties are removed.
    probabilities = np.linspace(LOWER_Q, UPPER_Q, N_BINS + 1)
    ranks = np.rint(probabilities * (len(sorted_x) - 1)).astype(int)
    grid = np.unique(sorted_x[ranks])

    if len(grid) < 2:
        return None

    # PDP uses the full empirical distribution of the other predictors.
    X_pdp = np.tile(X, (len(grid), 1))
    X_pdp[:, column_index] = np.repeat(grid, len(X))

    raw_pdp = (
        model.predict(X_pdp)
        .reshape(len(grid), len(X))
        .mean(axis=1)
    )

    # ALE uses only observations in the corresponding local interval.
    inside = (x >= grid[0]) & (x <= grid[-1])
    X_local = X[inside]
    x_local = X_local[:, column_index]

    bin_ids = np.searchsorted(grid[1:], x_local, side="left")
    n_intervals = len(grid) - 1
    counts = np.bincount(bin_ids, minlength=n_intervals)

    X_low = X_local.copy()
    X_high = X_local.copy()

    X_low[:, column_index] = grid[bin_ids]
    X_high[:, column_index] = grid[bin_ids + 1]

    changes = model.predict(X_high) - model.predict(X_low)

    sums = np.bincount(
        bin_ids,
        weights=changes,
        minlength=n_intervals,
    )

    raw_ale = np.r_[0.0, np.cumsum(sums / counts)]

    # Centering changes the vertical offset, not the breakpoint location.
    pdp = raw_pdp - np.interp(x_local, grid, raw_pdp).mean()
    ale = raw_ale - np.interp(x_local, grid, raw_ale).mean()

    return grid, pdp, ale


# ============================================================
# 5. Estimate a candidate breakpoint by segmented regression
# ============================================================

def estimate_breakpoint(grid, effect, observed_x, event_ids):
    """
    Select the interior knot minimizing residual sum of squares
    in a continuous two-segment linear model.

    Each side must contain at least two grid nodes and the
    specified number of distinct original sampling events.
    """
    if len(grid) < 5:
        return np.nan

    z = (grid - grid[0]) / (grid[-1] - grid[0])
    linear_design = np.column_stack([np.ones(len(z)), z])

    def residual_ss(design):
        coef = np.linalg.lstsq(design, effect, rcond=None)[0]
        residuals = effect - design @ coef
        return np.sum(residuals ** 2)

    best_rss = residual_ss(linear_design)
    best_point = np.nan

    tolerance = 1e-10 * max(
        np.sum((effect - effect.mean()) ** 2),
        np.finfo(float).eps,
    )

    for k in range(2, len(grid) - 2):
        candidate = grid[k]

        left = (observed_x >= grid[0]) & (observed_x < candidate)
        right = (observed_x > candidate) & (observed_x <= grid[-1])

        n_left = np.unique(event_ids[left]).size
        n_right = np.unique(event_ids[right]).size

        if min(n_left, n_right) < MIN_EVENTS_PER_SIDE:
            continue

        hinge = np.maximum(z - z[k], 0.0)
        design = np.column_stack([linear_design, hinge])
        rss = residual_ss(design)

        if rss < best_rss - tolerance:
            best_rss = rss
            best_point = candidate

    return best_point


# ============================================================
# 6. Analyze the full dataset or one bootstrap replicate
# ============================================================

def analyze_dataset(data, replicate, records, curve_records):
    for group, parameters in RF_PARAMS.items():
        subset = data.loc[data["Type"] == group]

        X = subset[FEATURES].to_numpy(dtype=float)
        y = subset[TARGET].to_numpy(dtype=float)
        events = subset["EventID"].to_numpy()

        model = None

        if np.unique(events).size >= 2:
            model = RandomForestRegressor(
                **parameters,
                random_state=SEED,
                n_jobs=N_JOBS,
            )
            model.fit(X, y)

        for feature in TARGET_FEATURES:
            j = FEATURES.index(feature)

            record = {
                "Replicate": replicate,
                "Type": group,
                "Feature": feature,
                "PDP": np.nan,
                "ALE": np.nan,
            }

            result = None
            if model is not None:
                result = calculate_curves(model, X, j)

            if result is not None:
                grid, pdp, ale = result

                for method, effect in [("PDP", pdp), ("ALE", ale)]:
                    record[method] = estimate_breakpoint(
                        grid, effect, X[:, j], events
                    )

                    if replicate == 0:
                        for x_value, y_value in zip(grid, effect):
                            curve_records.append({
                                "Type": group,
                                "Feature": feature,
                                "Method": method,
                                "X": x_value,
                                "Centered_effect": y_value,
                            })

            record["ALE_minus_PDP"] = record["ALE"] - record["PDP"]
            records.append(record)


# ============================================================
# 7. Summarize paired bootstrap results
# ============================================================

def summarize_results(results):
    rows = []

    for (group, feature), subset in results.groupby(["Type", "Feature"]):
        original = subset.loc[subset["Replicate"] == 0].iloc[0]
        bootstrap = subset.loc[subset["Replicate"] > 0]

        for method in ["PDP", "ALE", "ALE_minus_PDP"]:
            valid = bootstrap[method].dropna()

            rows.append({
                "Type": group,
                "Feature": feature,
                "Method": method,
                "Full_sample": original[method],
                "Bootstrap_mean": valid.mean(),
                "Bootstrap_median": valid.median(),
                "Lower_95": valid.quantile(0.025),
                "Upper_95": valid.quantile(0.975),
                "N_valid": len(valid),
                "N_boot": len(bootstrap),
                "Valid_fraction": len(valid) / len(bootstrap),
            })

    return pd.DataFrame(rows)


# ============================================================
# 8. Draw the six-panel comparison
# ============================================================

def draw_figure(data, curves, results):
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 6.8), constrained_layout=True
    )

    for row, group in enumerate(RF_PARAMS):
        for col, feature in enumerate(TARGET_FEATURES):
            ax = axes[row, col]

            original = results.loc[
                (results["Replicate"] == 0)
                & (results["Type"] == group)
                & (results["Feature"] == feature)
            ].iloc[0]

            observed = data.loc[data["Type"] == group, feature]

            ax.plot(
                observed,
                np.full(len(observed), 0.025),
                "|",
                transform=ax.get_xaxis_transform(),
                color="0.60",
                alpha=0.55,
            )

            for method in ["PDP", "ALE"]:
                curve = curves.loc[
                    (curves["Type"] == group)
                    & (curves["Feature"] == feature)
                    & (curves["Method"] == method)
                ]

                color = GROUP_COLORS[group] if method == "PDP" else "#34445A"
                style = "-" if method == "PDP" else "--"

                ax.plot(
                    curve["X"],
                    curve["Centered_effect"],
                    color=color,
                    linestyle=style,
                    linewidth=2.2,
                    label=method,
                )

                point = original[method]
                if np.isfinite(point):
                    ax.axvline(
                        point,
                        color=color,
                        linestyle=style,
                        linewidth=1.2,
                        alpha=0.85,
                    )

            panel = chr(ord("a") + row * 3 + col)
            ax.set_title(f"({panel}) {group}", loc="left")
            ax.set_xlabel(FEATURE_LABELS[feature])

            if col == 0:
                ax.set_ylabel("Centered effect on HPBRA")

            ax.legend(frameon=False)

    fig.savefig(OUT_DIR / "PDP_ALE_comparison.png", dpi=600)
    fig.savefig(OUT_DIR / "PDP_ALE_comparison.pdf")
    plt.close(fig)


# ============================================================
# 9. Main analysis
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()

    audit_cols = ["SampleID", "Type", "Line", "Date", "Time_day", "EventID"]

    data[audit_cols].to_csv(
        OUT_DIR / "sample_events.csv",
        index=False,
        encoding="utf-8-sig",
    )

    event_counts = (
        data.groupby(["Line", "Date", "Time_day", "EventID", "Type"])
        .size()
        .unstack("Type", fill_value=0)
        .reset_index()
    )

    event_counts.to_csv(
        OUT_DIR / "event_sample_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Each block contains all eligible samples from one event.
    blocks = list(data.groupby("EventID", sort=True).indices.values())
    n_events = len(blocks)

    records = []
    curve_records = []

    print("\nFitting full-sample RF models...", flush=True)
    analyze_dataset(data, 0, records, curve_records)

    rng = np.random.default_rng(SEED)

    for replicate in range(1, N_BOOT + 1):
        draw = rng.integers(0, n_events, size=n_events)

        # If an event is drawn twice, all its rows appear twice.
        sampled_rows = np.concatenate([blocks[i] for i in draw])
        sampled_data = data.iloc[sampled_rows]

        # Both interfaces use the same draw of events.
        analyze_dataset(sampled_data, replicate, records, curve_records)

        if replicate == 1 or replicate % 25 == 0:
            print(
                f"Completed bootstrap replicate {replicate}/{N_BOOT}",
                flush=True,
            )

    results = pd.DataFrame(records)

    curves = pd.DataFrame(
        curve_records,
        columns=["Type", "Feature", "Method", "X", "Centered_effect"],
    )

    summary = summarize_results(results)

    results.to_csv(
        OUT_DIR / "breakpoint_replicates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    curves.to_csv(
        OUT_DIR / "full_sample_curves.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUT_DIR / "breakpoint_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    draw_figure(data, curves, results)

    print(f"\nAnalysis completed. Output directory: {OUT_DIR}")
    print("\nPaired breakpoint differences (ALE minus PDP):")
    print(
        summary.loc[
            summary["Method"] == "ALE_minus_PDP"
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

import calendar
import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from app.agents.sales.analytics import SalesDataset, _round_pct, _to_native

BASELINE_MODEL_NAMES = ("seasonal_naive_lag7", "weekday_adjusted_mean")
ML_MODEL_NAMES = ("ridge", "hist_gradient_boosting")
MIN_WAPE_IMPROVEMENT_PCT = 0.1
LATE_HISTORY_GRACE_DAYS = 7
COLD_START_MIN_DAYS = 14
MIN_TRAIN_DAYS_FOR_ML = 35


def _safe_wape(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return None
    return round((float(np.sum(np.abs(y_true - y_pred))) / denom) * 100.0, 2)


def _safe_bias_pct(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    denom = float(np.sum(y_true))
    if denom == 0.0:
        return None
    return round((float(np.sum(y_pred - y_true)) / denom) * 100.0, 2)


def _compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str,
) -> dict[str, Any]:
    if len(y_true) == 0:
        return {
            f"{prefix}_mae": None,
            f"{prefix}_rmse": None,
            f"{prefix}_wape_pct": None,
            f"{prefix}_bias_pct": None,
        }
    errors = y_true - y_pred
    mae = round(float(np.mean(np.abs(errors))), 4)
    rmse = round(float(np.sqrt(np.mean(errors ** 2))), 4)
    return {
        f"{prefix}_mae": mae,
        f"{prefix}_rmse": rmse,
        f"{prefix}_wape_pct": _safe_wape(y_true, y_pred),
        f"{prefix}_bias_pct": _safe_bias_pct(y_true, y_pred),
    }


def build_daily_product_demand(
    dataset: SalesDataset,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Build a continuous daily product-level demand panel from completed sales only.

    - Inactive products (is_active=False) are excluded from the modeling panel and returned separately.
    - Active products are reindexed across calendar days (filling zero-sales days with 0).
    - If an active SKU has no sales near dataset start (>7 days after effective_start), its observed
      sales start date is used as the start of observed history without assuming it is a launch date.
    """
    products_df = dataset.products
    if products_df.empty:
        return (
            pd.DataFrame(columns=["product_id", "product_name", "category", "date", "quantity"]),
            [],
            {},
        )

    active_prods = products_df.loc[products_df["is_active"]].sort_values("product_id")
    inactive_prods = products_df.loc[~products_df["is_active"]].sort_values("product_id")

    inactive_records = [
        {
            "product_id": str(row["product_id"]),
            "product_name": str(row["product_name"]),
            "category": str(row["category"]),
            "is_active": False,
            "forecast_total_units": 0.0,
        }
        for _, row in inactive_prods.iterrows()
    ]

    if active_prods.empty or dataset.effective_start is None or dataset.effective_end is None:
        return (
            pd.DataFrame(columns=["product_id", "product_name", "category", "date", "quantity"]),
            inactive_records,
            {},
        )

    eff_start = dataset.effective_start.normalize()
    eff_end = dataset.effective_end.normalize()
    if eff_start > eff_end:
        return (
            pd.DataFrame(columns=["product_id", "product_name", "category", "date", "quantity"]),
            inactive_records,
            {},
        )

    comp_items = dataset.completed_items
    if comp_items.empty:
        daily_obs = pd.DataFrame(columns=["product_id", "order_day", "quantity"])
    else:
        daily_obs = (
            comp_items.groupby(["product_id", "order_day"], as_index=False)["quantity"]
            .sum()
        )

    panel_frames: list[pd.DataFrame] = []
    sku_metadata: dict[str, dict[str, Any]] = {}

    for _, p_row in active_prods.iterrows():
        pid = str(p_row["product_id"])
        pname = str(p_row["product_name"])
        category = str(p_row["category"])

        sku_obs = daily_obs.loc[daily_obs["product_id"] == pid]
        if sku_obs.empty:
            series_start = eff_start
            first_sale = None
            last_sale = None
            is_late_observed = False
        else:
            first_sale = sku_obs["order_day"].min().normalize()
            last_sale = sku_obs["order_day"].max().normalize()
            if (first_sale - eff_start).days > LATE_HISTORY_GRACE_DAYS:
                series_start = first_sale
                is_late_observed = True
            else:
                series_start = eff_start
                is_late_observed = False

        cal_idx = pd.date_range(start=series_start, end=eff_end, freq="D")
        if sku_obs.empty:
            qty_series = pd.Series(0, index=cal_idx, dtype=float)
        else:
            qty_series = (
                sku_obs.set_index("order_day")["quantity"]
                .reindex(cal_idx, fill_value=0)
                .astype(float)
            )

        observed_days = int(len(cal_idx))
        zero_days = int((qty_series == 0).sum())
        sku_metadata[pid] = {
            "product_id": pid,
            "product_name": pname,
            "category": category,
            "series_start": series_start.strftime("%Y-%m-%d"),
            "series_end": eff_end.strftime("%Y-%m-%d"),
            "observed_days": observed_days,
            "zero_sales_days": zero_days,
            "first_observed_sale": first_sale.strftime("%Y-%m-%d") if first_sale is not None else None,
            "last_observed_sale": last_sale.strftime("%Y-%m-%d") if last_sale is not None else None,
            "is_late_observed_start": is_late_observed,
            "is_cold_start": observed_days < COLD_START_MIN_DAYS,
        }

        panel_frames.append(
            pd.DataFrame(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "category": category,
                    "date": cal_idx,
                    "quantity": qty_series.values,
                }
            )
        )

    daily_panel = pd.concat(panel_frames, ignore_index=True) if panel_frames else pd.DataFrame()
    return daily_panel, inactive_records, sku_metadata


def _extract_calendar_features(
    dates: pd.Series | pd.DatetimeIndex,
    origin_date: pd.Timestamp,
) -> dict[str, np.ndarray]:
    dt = pd.DatetimeIndex(dates)
    dow = dt.day_of_week.to_numpy(dtype=int)
    dom = dt.day.to_numpy(dtype=int)
    month = dt.month.to_numpy(dtype=int)
    quarter = dt.quarter.to_numpy(dtype=int)
    woy = dt.isocalendar().week.to_numpy(dtype=int)
    doy = dt.day_of_year.to_numpy(dtype=int)
    t_days = (dt - origin_date).days.to_numpy(dtype=float)

    dow_angle = 2.0 * math.pi * (dow / 7.0)
    month_angle = 2.0 * math.pi * ((month - 1) / 12.0)
    doy_angle = 2.0 * math.pi * ((doy - 1) / 365.25)

    return {
        "day_of_week": dow,
        "dow_sin": np.sin(dow_angle),
        "dow_cos": np.cos(dow_angle),
        "day_of_month": dom,
        "month": month,
        "month_sin": np.sin(month_angle),
        "month_cos": np.cos(month_angle),
        "quarter": quarter,
        "week_of_year": woy,
        "doy_sin": np.sin(doy_angle),
        "doy_cos": np.cos(doy_angle),
        "t_days": t_days,
    }


def _compute_lag_features_from_history(history: list[float]) -> dict[str, float]:
    n = len(history)
    lag_1 = float(history[-1]) if n >= 1 else np.nan
    lag_7 = float(history[-7]) if n >= 7 else np.nan
    lag_14 = float(history[-14]) if n >= 14 else np.nan
    lag_28 = float(history[-28]) if n >= 28 else np.nan

    rolling_mean_7 = float(np.mean(history[-7:])) if n >= 1 else np.nan
    rolling_mean_14 = float(np.mean(history[-14:])) if n >= 1 else np.nan
    rolling_mean_28 = float(np.mean(history[-28:])) if n >= 1 else np.nan
    rolling_std_7 = float(np.std(history[-7:], ddof=1)) if n >= 2 else 0.0
    rolling_std_28 = float(np.std(history[-28:], ddof=1)) if n >= 2 else 0.0

    same_dow_vals = [float(history[-k]) for k in (7, 14, 21, 28) if n >= k]
    same_dow_mean_4w = float(np.mean(same_dow_vals)) if same_dow_vals else np.nan

    return {
        "lag_1": lag_1,
        "lag_7": lag_7,
        "lag_14": lag_14,
        "lag_28": lag_28,
        "rolling_mean_7": rolling_mean_7,
        "rolling_mean_14": rolling_mean_14,
        "rolling_mean_28": rolling_mean_28,
        "rolling_std_7": rolling_std_7,
        "rolling_std_28": rolling_std_28,
        "same_dow_rolling_mean_4w": same_dow_mean_4w,
    }


def _compute_fold_priors(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute fold-specific SKU and category baselines strictly from training data."""
    global_mean = float(train_df["quantity"].mean()) if not train_df.empty else 0.0

    cat_means = (
        train_df.groupby("category")["quantity"].mean().to_dict()
        if not train_df.empty
        else {}
    )
    sku_stats = (
        train_df.groupby("product_id")["quantity"].agg(["count", "mean"]).to_dict("index")
        if not train_df.empty
        else {}
    )
    sku_cats = (
        train_df.groupby("product_id")["category"].first().to_dict()
        if not train_df.empty
        else {}
    )

    # Empirical smoothing toward category/global mean for cold-start SKUs
    smoothing_weight = 7.0
    sku_smoothed_means: dict[str, float] = {}
    for pid, stats in sku_stats.items():
        cnt = float(stats["count"])
        raw_mean = float(stats["mean"])
        cat = sku_cats.get(pid)
        prior = float(cat_means.get(cat, global_mean))
        sku_smoothed_means[pid] = (cnt * raw_mean + smoothing_weight * prior) / (cnt + smoothing_weight)

    # Global weekday factors computed strictly on training fold
    train_with_dow = train_df.assign(dow=train_df["date"].dt.day_of_week)
    global_dow_means = train_with_dow.groupby("dow")["quantity"].mean().to_dict()
    global_dow_factors = {
        int(d): (float(m) / global_mean if global_mean > 0 else 1.0)
        for d, m in global_dow_means.items()
    }

    # SKU trailing 28-day mean and smoothed SKU weekday factors
    sku_recent_means: dict[str, float] = {}
    sku_dow_factors: dict[str, dict[int, float]] = {}
    for pid, grp in train_with_dow.groupby("product_id"):
        grp_sorted = grp.sort_values("date")
        recent_28 = grp_sorted.tail(28)["quantity"]
        sku_recent_means[pid] = float(recent_28.mean()) if not recent_28.empty else sku_smoothed_means[pid]

        sku_overall = float(grp_sorted["quantity"].mean())
        dow_stats = grp_sorted.groupby("dow")["quantity"].agg(["count", "mean"])
        factors: dict[int, float] = {}
        for dow_idx in range(7):
            g_factor = global_dow_factors.get(dow_idx, 1.0)
            if dow_idx in dow_stats.index and sku_overall > 0:
                cnt = float(dow_stats.loc[dow_idx, "count"])
                s_factor = float(dow_stats.loc[dow_idx, "mean"]) / sku_overall
                # Shrink noisy SKU weekday factor toward global weekday factor
                factors[dow_idx] = (cnt * s_factor + 8.0 * g_factor) / (cnt + 8.0)
            else:
                factors[dow_idx] = g_factor
        sku_dow_factors[pid] = factors

    return {
        "global_mean": global_mean,
        "cat_means": cat_means,
        "sku_smoothed_means": sku_smoothed_means,
        "global_dow_factors": global_dow_factors,
        "sku_recent_means": sku_recent_means,
        "sku_dow_factors": sku_dow_factors,
    }


def _build_training_features(
    train_df: pd.DataFrame,
    origin_date: pd.Timestamp,
    priors: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Construct causal lag + calendar features strictly inside a training slice."""
    df = train_df.sort_values(["product_id", "date"]).reset_index(drop=True)
    grouped = df.groupby("product_id", sort=False)["quantity"]
    shifted_1 = grouped.shift(1)

    df["lag_1"] = shifted_1
    df["lag_7"] = grouped.shift(7)
    df["lag_14"] = grouped.shift(14)
    df["lag_28"] = grouped.shift(28)

    df["rolling_mean_7"] = shifted_1.groupby(df["product_id"]).transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    df["rolling_mean_14"] = shifted_1.groupby(df["product_id"]).transform(
        lambda s: s.rolling(14, min_periods=1).mean()
    )
    df["rolling_mean_28"] = shifted_1.groupby(df["product_id"]).transform(
        lambda s: s.rolling(28, min_periods=1).mean()
    )
    df["rolling_std_7"] = shifted_1.groupby(df["product_id"]).transform(
        lambda s: s.rolling(7, min_periods=2).std()
    ).fillna(0.0)
    df["rolling_std_28"] = shifted_1.groupby(df["product_id"]).transform(
        lambda s: s.rolling(28, min_periods=2).std()
    ).fillna(0.0)

    lag_21 = grouped.shift(21)
    same_dow_frame = pd.concat(
        [df["lag_7"], df["lag_14"], lag_21, df["lag_28"]],
        axis=1,
    )
    df["same_dow_rolling_mean_4w"] = same_dow_frame.mean(axis=1)

    cal_feats = _extract_calendar_features(df["date"], origin_date)
    for col, arr in cal_feats.items():
        df[col] = arr

    df["sku_train_mean"] = df["product_id"].map(priors["sku_smoothed_means"]).fillna(priors["global_mean"])
    df["category_train_mean"] = df["category"].map(priors["cat_means"]).fillna(priors["global_mean"])

    # Drop the very first row per SKU where lag_1 is undefined so autoregressive signals exist
    valid_mask = df["lag_1"].notna()
    df_valid = df.loc[valid_mask].reset_index(drop=True)

    feature_cols = _get_feature_columns()
    return df_valid[feature_cols], df_valid["quantity"].to_numpy(dtype=float)


def _get_categorical_columns() -> list[str]:
    return ["product_id", "category", "day_of_week"]


def _get_numeric_columns() -> list[str]:
    return [
        "dow_sin",
        "dow_cos",
        "day_of_month",
        "month",
        "month_sin",
        "month_cos",
        "quarter",
        "week_of_year",
        "doy_sin",
        "doy_cos",
        "t_days",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_mean_28",
        "rolling_std_7",
        "rolling_std_28",
        "same_dow_rolling_mean_4w",
        "sku_train_mean",
        "category_train_mean",
    ]


def _get_feature_columns() -> list[str]:
    return _get_categorical_columns() + _get_numeric_columns()


def _build_ml_pipeline(model_name: str) -> Pipeline:
    cat_cols = _get_categorical_columns()
    num_cols = _get_numeric_columns()

    if model_name == "ridge":
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    num_cols,
                ),
            ]
        )
        return Pipeline([("preprocess", preprocessor), ("model", Ridge(alpha=10.0, random_state=42))])

    if model_name == "hist_gradient_boosting":
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                    cat_cols,
                ),
                ("num", "passthrough", num_cols),
            ]
        )
        return Pipeline(
            [
                ("preprocess", preprocessor),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=120,
                        max_depth=6,
                        learning_rate=0.06,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unsupported ML model name: {model_name}")


def _recursive_predict_baseline(
    model_name: str,
    product_ids: list[str],
    forecast_dates: pd.DatetimeIndex,
    history_by_sku: dict[str, list[float]],
    priors: dict[str, Any],
) -> pd.DataFrame:
    """Generate leakage-free recursive predictions for baseline models."""
    buffers = {pid: list(history_by_sku.get(pid, [])) for pid in product_ids}
    records: list[dict[str, Any]] = []

    for f_date in forecast_dates:
        dow = int(f_date.day_of_week)
        for pid in product_ids:
            buf = buffers[pid]
            if model_name == "seasonal_naive_lag7":
                if len(buf) >= 7:
                    pred = float(buf[-7])
                elif len(buf) >= 1:
                    pred = float(np.mean(buf))
                else:
                    pred = float(priors["sku_smoothed_means"].get(pid, priors["global_mean"]))
            elif model_name == "weekday_adjusted_mean":
                base_mean = float(priors["sku_recent_means"].get(pid, priors["global_mean"]))
                factor = float(
                    priors["sku_dow_factors"]
                    .get(pid, {})
                    .get(dow, priors["global_dow_factors"].get(dow, 1.0))
                )
                pred = base_mean * factor
            elif model_name == "historical_mean":
                pred = float(priors["sku_smoothed_means"].get(pid, priors["global_mean"]))
            else:
                raise ValueError(f"Unsupported baseline model: {model_name}")

            pred_clipped = max(0.0, float(pred))
            buffers[pid].append(pred_clipped)
            records.append(
                {
                    "product_id": pid,
                    "date": f_date,
                    "predicted_units": round(pred_clipped, 4),
                }
            )

    return pd.DataFrame(records)


def _recursive_predict_ml(
    fitted_pipeline: Pipeline,
    product_ids: list[str],
    sku_categories: dict[str, str],
    forecast_dates: pd.DatetimeIndex,
    history_by_sku: dict[str, list[float]],
    origin_date: pd.Timestamp,
    priors: dict[str, Any],
) -> pd.DataFrame:
    """
    Generate recursive multi-step ML forecasts day-by-day.

    For each future day, lag/rolling features use only history <= cutoff plus prior predictions.
    """
    buffers = {pid: list(history_by_sku.get(pid, [])) for pid in product_ids}
    feature_cols = _get_feature_columns()
    records: list[dict[str, Any]] = []

    for f_date in forecast_dates:
        cal = _extract_calendar_features(pd.DatetimeIndex([f_date]), origin_date)
        rows = []
        for pid in product_ids:
            cat = sku_categories[pid]
            lags = _compute_lag_features_from_history(buffers[pid])
            row = {
                "product_id": pid,
                "category": cat,
                "day_of_week": int(cal["day_of_week"][0]),
                "dow_sin": float(cal["dow_sin"][0]),
                "dow_cos": float(cal["dow_cos"][0]),
                "day_of_month": int(cal["day_of_month"][0]),
                "month": int(cal["month"][0]),
                "month_sin": float(cal["month_sin"][0]),
                "month_cos": float(cal["month_cos"][0]),
                "quarter": int(cal["quarter"][0]),
                "week_of_year": int(cal["week_of_year"][0]),
                "doy_sin": float(cal["doy_sin"][0]),
                "doy_cos": float(cal["doy_cos"][0]),
                "t_days": float(cal["t_days"][0]),
                **lags,
                "sku_train_mean": float(priors["sku_smoothed_means"].get(pid, priors["global_mean"])),
                "category_train_mean": float(priors["cat_means"].get(cat, priors["global_mean"])),
            }
            rows.append(row)

        batch_df = pd.DataFrame(rows)[feature_cols]
        preds = np.maximum(0.0, fitted_pipeline.predict(batch_df))

        for pid, pred_val in zip(product_ids, preds):
            pred_float = float(pred_val)
            buffers[pid].append(pred_float)
            records.append(
                {
                    "product_id": pid,
                    "date": f_date,
                    "predicted_units": round(pred_float, 4),
                }
            )

    return pd.DataFrame(records)


def _evaluate_candidate_models_walk_forward(
    daily_panel: pd.DataFrame,
    eval_horizon: int,
    n_folds: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Evaluate all baseline and ML models on identical chronological folds, horizons, and SKU sets.
    """
    min_date = daily_panel["date"].min().normalize()
    max_date = daily_panel["date"].max().normalize()
    total_days = int((max_date - min_date).days) + 1

    # Determine feasible folds leaving at least MIN_TRAIN_DAYS_FOR_ML before first cutoff
    max_possible_folds = max(0, (total_days - MIN_TRAIN_DAYS_FOR_ML) // eval_horizon)
    actual_folds = min(n_folds, max_possible_folds)
    if actual_folds == 0:
        return [], {"validation_mode": "insufficient_history", "folds_evaluated": 0}

    candidate_names = list(BASELINE_MODEL_NAMES) + list(ML_MODEL_NAMES)
    collected_preds: dict[str, list[pd.DataFrame]] = {name: [] for name in candidate_names}
    fold_summaries: list[dict[str, Any]] = []

    for fold_idx in range(actual_folds):
        steps_from_end = (actual_folds - fold_idx) * eval_horizon
        cutoff_date = max_date - pd.Timedelta(days=steps_from_end)
        val_start = cutoff_date + pd.Timedelta(days=1)
        val_end = cutoff_date + pd.Timedelta(days=eval_horizon)
        forecast_dates = pd.date_range(start=val_start, end=val_end, freq="D")

        train_df = daily_panel.loc[daily_panel["date"] <= cutoff_date].copy()
        val_df = daily_panel.loc[
            (daily_panel["date"] >= val_start) & (daily_panel["date"] <= val_end)
        ].copy()

        # Identical evaluated product set across all models in this fold
        common_pids = sorted(
            set(train_df["product_id"].unique()) & set(val_df["product_id"].unique())
        )
        if not common_pids:
            continue

        train_df = train_df.loc[train_df["product_id"].isin(common_pids)]
        val_df = val_df.loc[val_df["product_id"].isin(common_pids)]

        priors = _compute_fold_priors(train_df)
        history_by_sku = {
            pid: grp.sort_values("date")["quantity"].tolist()
            for pid, grp in train_df.groupby("product_id")
        }
        sku_categories = train_df.groupby("product_id")["category"].first().to_dict()

        X_train, y_train = _build_training_features(train_df, origin_date=min_date, priors=priors)
        if len(X_train) == 0:
            continue

        fold_summaries.append(
            {
                "fold": fold_idx + 1,
                "train_end": cutoff_date.strftime("%Y-%m-%d"),
                "val_start": val_start.strftime("%Y-%m-%d"),
                "val_end": val_end.strftime("%Y-%m-%d"),
                "skus_evaluated": len(common_pids),
                "train_rows": int(len(X_train)),
            }
        )

        # Baselines
        for b_name in BASELINE_MODEL_NAMES:
            pred_df = _recursive_predict_baseline(
                model_name=b_name,
                product_ids=common_pids,
                forecast_dates=forecast_dates,
                history_by_sku=history_by_sku,
                priors=priors,
            )
            merged = val_df[["product_id", "date", "quantity"]].merge(
                pred_df, on=["product_id", "date"], how="inner"
            )
            merged["fold"] = fold_idx + 1
            collected_preds[b_name].append(merged)

        # ML models
        for ml_name in ML_MODEL_NAMES:
            pipeline = _build_ml_pipeline(ml_name)
            pipeline.fit(X_train, y_train)
            pred_df = _recursive_predict_ml(
                fitted_pipeline=pipeline,
                product_ids=common_pids,
                sku_categories=sku_categories,
                forecast_dates=forecast_dates,
                history_by_sku=history_by_sku,
                origin_date=min_date,
                priors=priors,
            )
            merged = val_df[["product_id", "date", "quantity"]].merge(
                pred_df, on=["product_id", "date"], how="inner"
            )
            merged["fold"] = fold_idx + 1
            collected_preds[ml_name].append(merged)

    if not fold_summaries:
        return [], {"validation_mode": "insufficient_history", "folds_evaluated": 0}

    comparison_results: list[dict[str, Any]] = []
    for name in candidate_names:
        if not collected_preds[name]:
            continue
        all_eval = pd.concat(collected_preds[name], ignore_index=True)
        daily_metrics = _compute_regression_metrics(
            all_eval["quantity"].to_numpy(dtype=float),
            all_eval["predicted_units"].to_numpy(dtype=float),
            prefix="daily",
        )
        horizon_agg = (
            all_eval.groupby(["fold", "product_id"], as_index=False)[["quantity", "predicted_units"]]
            .sum()
        )
        horizon_metrics = _compute_regression_metrics(
            horizon_agg["quantity"].to_numpy(dtype=float),
            horizon_agg["predicted_units"].to_numpy(dtype=float),
            prefix="horizon",
        )
        comparison_results.append(
            {
                "model_name": name,
                "model_family": "baseline" if name in BASELINE_MODEL_NAMES else "ml",
                "evaluated_rows": int(len(all_eval)),
                **daily_metrics,
                **horizon_metrics,
            }
        )

    return comparison_results, {
        "validation_mode": "walk_forward_chronological",
        "folds_evaluated": len(fold_summaries),
        "eval_horizon_days": eval_horizon,
        "folds": fold_summaries,
    }


def _select_champion_model(
    comparison_results: list[dict[str, Any]],
) -> tuple[str, str]:
    """
    Apply baseline safety rule: select an ML model only if it measurably beats the best baseline.
    """
    baselines = [r for r in comparison_results if r["model_family"] == "baseline"]
    ml_models = [r for r in comparison_results if r["model_family"] == "ml"]

    def _rank_key(rec: dict[str, Any]) -> tuple[float, float, float]:
        h_wape = rec["horizon_wape_pct"] if rec["horizon_wape_pct"] is not None else float("inf")
        d_wape = rec["daily_wape_pct"] if rec["daily_wape_pct"] is not None else float("inf")
        d_rmse = rec["daily_rmse"] if rec["daily_rmse"] is not None else float("inf")
        return (h_wape, d_wape, d_rmse)

    best_baseline = min(baselines, key=_rank_key)
    if not ml_models:
        return best_baseline["model_name"], "No ML candidates evaluated; selected best baseline."

    best_ml = min(ml_models, key=_rank_key)
    base_h_wape = best_baseline["horizon_wape_pct"]
    ml_h_wape = best_ml["horizon_wape_pct"]
    base_d_wape = best_baseline["daily_wape_pct"]
    ml_d_wape = best_ml["daily_wape_pct"]

    if (
        base_h_wape is not None
        and ml_h_wape is not None
        and (base_h_wape - ml_h_wape) >= MIN_WAPE_IMPROVEMENT_PCT
        and (base_d_wape is None or ml_d_wape is None or ml_d_wape <= base_d_wape + 0.5)
    ):
        return (
            best_ml["model_name"],
            f"ML model '{best_ml['model_name']}' improved horizon WAPE by "
            f"{round(base_h_wape - ml_h_wape, 2)} percentage points over best baseline '{best_baseline['model_name']}'.",
        )

    return (
        best_baseline["model_name"],
        f"Baseline safety retained '{best_baseline['model_name']}' because ML candidates did not achieve "
        f"at least {MIN_WAPE_IMPROVEMENT_PCT} percentage point improvement in horizon WAPE.",
    )


def generate_demand_forecast(
    dataset: SalesDataset,
    horizon_days: int = 30,
    product_ids: Optional[list[str]] = None,
    n_folds: int = 3,
) -> dict[str, Any]:
    """
    Generate deterministic, leakage-free product-level demand forecasts from completed sales.

    Returns a JSON-serializable payload with forecasts, model comparison metrics, assumptions, and risks.
    """
    if horizon_days <= 0 or horizon_days > 365:
        raise ValueError("horizon_days must be between 1 and 365.")

    daily_panel, inactive_records, sku_metadata = build_daily_product_demand(dataset)

    assumptions = [
        "Forecasts use completed orders (order_status='completed') only and aggregate daily product-level quantity.",
        "Active products are reindexed across calendar days including zero-sales days; inactive products are excluded from training and forecasted as 0.",
        "Calendar features use day_of_week, month, quarter, and cyclical encodings learned from history without hardcoded weekend days or unverified selling_price.",
        "Recursive multi-step forecasting uses strictly past/predicted values with zero future target leakage.",
        f"Baseline safety: ML models are selected only when improving out-of-sample horizon WAPE by >= {MIN_WAPE_IMPROVEMENT_PCT} percentage points over the best baseline.",
    ]
    risks: list[str] = []

    if inactive_records:
        inactive_ids = ", ".join(r["product_id"] for r in inactive_records)
        risks.append(
            f"Excluded {len(inactive_records)} inactive product(s) from forecasting ({inactive_ids}); forecasted as 0 units."
        )

    late_skus = [pid for pid, meta in sku_metadata.items() if meta["is_late_observed_start"]]
    if late_skus:
        risks.append(
            f"Observed sales history start was used for {len(late_skus)} SKU(s) ({', '.join(late_skus)}) because no verified product launch date is available; pre-first-sale demand is not observed."
        )

    cold_start_skus = [pid for pid, meta in sku_metadata.items() if meta["is_cold_start"]]
    if cold_start_skus:
        risks.append(
            f"{len(cold_start_skus)} active SKU(s) have fewer than {COLD_START_MIN_DAYS} days of history ({', '.join(cold_start_skus)}); forecasts have lower confidence."
        )

    if daily_panel.empty:
        risks.append("No active product history available to generate demand forecasts.")
        return _to_native(
            {
                "forecasts": {
                    "horizon_days": horizon_days,
                    "forecast_start_date": None,
                    "forecast_end_date": None,
                    "total_forecasted_units": 0.0,
                    "product_forecasts": {},
                    "monthly_aggregate_forecasts": {},
                    "inactive_products_excluded": inactive_records,
                },
                "metrics": {
                    "selected_model": "none",
                    "selection_reason": "No active products or historical data.",
                    "validation_mode": "none",
                    "folds_evaluated": 0,
                    "active_products_forecasted": 0,
                    "inactive_products_excluded_count": len(inactive_records),
                    "model_comparison": [],
                },
                "assumptions": assumptions,
                "risks": risks,
            }
        )

    target_pids = sorted(sku_metadata.keys())
    if product_ids is not None:
        requested_set = {p.strip() for p in product_ids}
        target_pids = [pid for pid in target_pids if pid in requested_set]
        if not target_pids:
            risks.append("None of the requested product_ids matched active products in catalog.")
            return _to_native(
                {
                    "forecasts": {
                        "horizon_days": horizon_days,
                        "forecast_start_date": None,
                        "forecast_end_date": None,
                        "total_forecasted_units": 0.0,
                        "product_forecasts": {},
                        "monthly_aggregate_forecasts": {},
                        "inactive_products_excluded": inactive_records,
                    },
                    "metrics": {
                        "selected_model": "none",
                        "selection_reason": "No matching active product_ids.",
                        "validation_mode": "none",
                        "folds_evaluated": 0,
                        "active_products_forecasted": 0,
                        "inactive_products_excluded_count": len(inactive_records),
                        "model_comparison": [],
                    },
                    "assumptions": assumptions,
                    "risks": risks,
                }
            )

    min_date = daily_panel["date"].min().normalize()
    max_date = daily_panel["date"].max().normalize()
    total_days = int((max_date - min_date).days) + 1
    eval_horizon = min(horizon_days, 30)

    comparison_results, val_info = _evaluate_candidate_models_walk_forward(
        daily_panel=daily_panel,
        eval_horizon=eval_horizon,
        n_folds=n_folds,
    )

    if comparison_results:
        selected_model, selection_reason = _select_champion_model(comparison_results)
    else:
        if total_days >= COLD_START_MIN_DAYS:
            selected_model = "weekday_adjusted_mean"
            selection_reason = (
                f"History length ({total_days} days) is insufficient for multi-fold walk-forward CV; "
                "using weekday_adjusted_mean baseline."
            )
        else:
            selected_model = "historical_mean"
            selection_reason = (
                f"History length ({total_days} days) is below {COLD_START_MIN_DAYS} days; "
                "using historical_mean fallback."
            )
        risks.append(selection_reason)

    # Fit final model on full available history up to max_date and forecast forward
    full_priors = _compute_fold_priors(daily_panel)
    history_by_sku = {
        pid: grp.sort_values("date")["quantity"].tolist()
        for pid, grp in daily_panel.groupby("product_id")
    }
    sku_categories = daily_panel.groupby("product_id")["category"].first().to_dict()

    forecast_start = max_date + pd.Timedelta(days=1)
    forecast_end = max_date + pd.Timedelta(days=horizon_days)
    forecast_dates = pd.date_range(start=forecast_start, end=forecast_end, freq="D")

    if selected_model in ML_MODEL_NAMES:
        X_full, y_full = _build_training_features(daily_panel, origin_date=min_date, priors=full_priors)
        if len(X_full) > 0:
            final_pipeline = _build_ml_pipeline(selected_model)
            final_pipeline.fit(X_full, y_full)
            pred_df = _recursive_predict_ml(
                fitted_pipeline=final_pipeline,
                product_ids=target_pids,
                sku_categories=sku_categories,
                forecast_dates=forecast_dates,
                history_by_sku=history_by_sku,
                origin_date=min_date,
                priors=full_priors,
            )
        else:
            selected_model = "historical_mean"
            selection_reason = "Insufficient lagged rows for final ML fit; fell back to historical_mean."
            risks.append(selection_reason)
            pred_df = _recursive_predict_baseline(
                model_name=selected_model,
                product_ids=target_pids,
                forecast_dates=forecast_dates,
                history_by_sku=history_by_sku,
                priors=full_priors,
            )
    else:
        pred_df = _recursive_predict_baseline(
            model_name=selected_model,
            product_ids=target_pids,
            forecast_dates=forecast_dates,
            history_by_sku=history_by_sku,
            priors=full_priors,
        )

    pred_df["month"] = pred_df["date"].dt.strftime("%Y-%m")
    pred_df["date_str"] = pred_df["date"].dt.strftime("%Y-%m-%d")

    product_forecasts: dict[str, dict[str, Any]] = {}
    for pid in target_pids:
        meta = sku_metadata[pid]
        sku_preds = pred_df.loc[pred_df["product_id"] == pid].sort_values("date")
        total_u = round(float(sku_preds["predicted_units"].sum()), 2)
        monthly_map = {
            str(m): round(float(v), 2)
            for m, v in sku_preds.groupby("month")["predicted_units"].sum().items()
        }
        daily_list = [
            {"date": str(r["date_str"]), "predicted_units": round(float(r["predicted_units"]), 2)}
            for _, r in sku_preds.iterrows()
        ]
        product_forecasts[pid] = {
            "product_id": pid,
            "product_name": meta["product_name"],
            "category": meta["category"],
            "is_active": True,
            "total_units": total_u,
            "avg_daily_units": round(total_u / horizon_days, 2),
            "confidence": "low_cold_start" if meta["is_cold_start"] else "standard",
            "observed_days": meta["observed_days"],
            "monthly_totals": monthly_map,
            "daily_forecast": daily_list,
        }

    monthly_agg: dict[str, dict[str, Any]] = {}
    for m_key, grp in pred_df.groupby("month"):
        days_in_forecast = int(grp["date"].nunique())
        year_i, mon_i = map(int, str(m_key).split("-"))
        cal_days = calendar.monthrange(year_i, mon_i)[1]
        monthly_agg[str(m_key)] = {
            "total_units": round(float(grp["predicted_units"].sum()), 2),
            "forecasted_days_in_month": days_in_forecast,
            "calendar_days_in_month": cal_days,
            "is_partial_month_forecast": days_in_forecast < cal_days,
        }

    selected_eval = next(
        (r for r in comparison_results if r["model_name"] == selected_model),
        {},
    )
    total_forecasted_units = round(float(pred_df["predicted_units"].sum()), 2)

    if any(v["is_partial_month_forecast"] for v in monthly_agg.values()):
        assumptions.append(
            "Monthly aggregate forecasts flag partial calendar months (e.g., remaining days of the current month or final horizon tail) via is_partial_month_forecast."
        )

    metrics = {
        "selected_model": selected_model,
        "selection_reason": selection_reason,
        "validation_mode": val_info["validation_mode"],
        "folds_evaluated": val_info["folds_evaluated"],
        "eval_horizon_days": val_info.get("eval_horizon_days"),
        "training_days": total_days,
        "active_products_forecasted": len(target_pids),
        "inactive_products_excluded_count": len(inactive_records),
        "daily_mae": selected_eval.get("daily_mae"),
        "daily_rmse": selected_eval.get("daily_rmse"),
        "daily_wape_pct": selected_eval.get("daily_wape_pct"),
        "horizon_mae": selected_eval.get("horizon_mae"),
        "horizon_rmse": selected_eval.get("horizon_rmse"),
        "horizon_wape_pct": selected_eval.get("horizon_wape_pct"),
        "horizon_bias_pct": selected_eval.get("horizon_bias_pct"),
        "model_comparison": comparison_results,
    }

    return _to_native(
        {
            "forecasts": {
                "horizon_days": horizon_days,
                "history_start_date": min_date.strftime("%Y-%m-%d"),
                "history_end_date": max_date.strftime("%Y-%m-%d"),
                "forecast_start_date": forecast_start.strftime("%Y-%m-%d"),
                "forecast_end_date": forecast_end.strftime("%Y-%m-%d"),
                "total_forecasted_units": total_forecasted_units,
                "product_forecasts": product_forecasts,
                "monthly_aggregate_forecasts": monthly_agg,
                "inactive_products_excluded": inactive_records,
            },
            "metrics": metrics,
            "assumptions": assumptions,
            "risks": risks,
        }
    )

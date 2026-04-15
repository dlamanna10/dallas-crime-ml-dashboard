import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from pathlib import Path
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Dallas Officer Fatalities + Arrests ML", layout="wide")

ARRESTS_PATH = Path("Police_Arrests_20260121.csv")
OFFICER_DEATHS_PATH = Path("data/processed/officer_deaths_dallas.csv")
EARTH_RADIUS_M = 6_371_000


def _clean_category(series: pd.Series) -> pd.Series:
    s = series.fillna("").astype(str).str.strip()
    invalid = {"", "nan", "none", "null", "na", "n/a", "unknown", "unk"}
    return s.where(~s.str.lower().isin(invalid), pd.NA)


def _col_or_na(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series(pd.NA, index=df.index)


@st.cache_data(show_spinner=False)
def load_arrests(path: str) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        return pd.DataFrame()

    wanted = [
        "ArArrestDate",
        "ArArrestTime",
        "ArAction",
        "DrugType",
        "DrugRelated",
        "Age",
        "AgeAtArrestTime",
        "ArLZip",
        "ArLBeat",
        "ArLDistrict",
        "Race",
        "Sex",
    ]

    cols = pd.read_csv(source, nrows=0).columns.tolist()
    usecols = [c for c in wanted if c in cols]
    df = pd.read_csv(source, usecols=usecols, low_memory=False)

    if "ArArrestDate" in df.columns:
        df["arrest_date"] = pd.to_datetime(df["ArArrestDate"], errors="coerce")
    else:
        df["arrest_date"] = pd.NaT

    age_1 = pd.to_numeric(_col_or_na(df, "AgeAtArrestTime"), errors="coerce")
    age_2 = pd.to_numeric(_col_or_na(df, "Age"), errors="coerce")
    df["age"] = age_1.fillna(age_2)
    df["age"] = df["age"].where((df["age"] >= 10) & (df["age"] <= 95))

    df["drug_type"] = _clean_category(_col_or_na(df, "DrugType"))
    df["action"] = _clean_category(_col_or_na(df, "ArAction"))

    drug_related = _col_or_na(df, "DrugRelated").fillna("").astype(str).str.strip().str.upper()
    df["is_drug_related"] = drug_related.isin(["1", "TRUE", "T", "Y", "YES"]) | df["drug_type"].notna()

    zip_raw = _col_or_na(df, "ArLZip").fillna("").astype(str)
    df["zip_code"] = zip_raw.str.extract(r"(\d{5})", expand=False)
    beat_raw = _col_or_na(df, "ArLBeat").fillna("").astype(str)
    df["beat"] = beat_raw.str.extract(r"(\d+)", expand=False)
    district_raw = _col_or_na(df, "ArLDistrict").fillna("").astype(str)
    df["district"] = district_raw.str.extract(r"(\d+)", expand=False)

    for col in ["ArLBeat", "ArLDistrict", "Race", "Sex"]:
        if col in df.columns:
            df[col] = _clean_category(df[col])

    return df


@st.cache_data(show_spinner=False)
def load_officer_deaths(path: str) -> pd.DataFrame:
    source = Path(path)
    expected_cols = [
        "officer_name",
        "death_date",
        "year",
        "rank",
        "lat",
        "lon",
        "location_precision",
        "age",
        "incident_location_raw",
        "incident_description",
        "agency_name",
        "odmp_url",
        "cause_of_death",
    ]
    if not source.exists():
        return pd.DataFrame(columns=expected_cols)

    raw = pd.read_csv(source, low_memory=False)
    lowered = {c.lower().strip(): c for c in raw.columns}

    def pick(*candidates: str) -> str | None:
        for c in candidates:
            if c in lowered:
                return lowered[c]
        return None

    name_col = pick("officer_name", "officer", "name")
    date_col = pick("death_date", "date_of_death", "died_on", "eow")
    lat_col = pick("lat", "latitude")
    lon_col = pick("lon", "lng", "longitude")
    age_col = pick("age")
    rank_col = pick("rank")
    loc_col = pick("incident_location_raw", "location", "incident_location")
    desc_col = pick("incident_description")
    agency_name_col = pick("agency_name")
    url_col = pick("odmp_url")
    precision_col = pick("location_precision")
    cause_col = pick("cause_of_death", "cause")

    out = pd.DataFrame(index=raw.index)
    out["officer_name"] = _clean_category(_col_or_na(raw, name_col or ""))
    out["death_date"] = pd.to_datetime(_col_or_na(raw, date_col or ""), errors="coerce")
    out["year"] = out["death_date"].dt.year
    out["rank"] = _clean_category(_col_or_na(raw, rank_col or ""))
    out["lat"] = pd.to_numeric(_col_or_na(raw, lat_col or ""), errors="coerce")
    out["lon"] = pd.to_numeric(_col_or_na(raw, lon_col or ""), errors="coerce")
    out["location_precision"] = _clean_category(_col_or_na(raw, precision_col or ""))
    out["age"] = pd.to_numeric(_col_or_na(raw, age_col or ""), errors="coerce")
    out["incident_location_raw"] = _clean_category(_col_or_na(raw, loc_col or ""))
    out["incident_description"] = _clean_category(_col_or_na(raw, desc_col or ""))
    out["agency_name"] = _clean_category(_col_or_na(raw, agency_name_col or ""))
    out["odmp_url"] = _clean_category(_col_or_na(raw, url_col or ""))
    out["cause_of_death"] = _clean_category(_col_or_na(raw, cause_col or ""))

    out = out.dropna(subset=["officer_name"]).drop_duplicates(subset=["officer_name", "death_date"])
    return out


def run_dbscan(df_geo: pd.DataFrame, eps_meters: int, min_samples: int) -> pd.DataFrame:
    if len(df_geo) < 2:
        out = df_geo.copy()
        out["cluster_id"] = -1
        return out

    coords_rad = np.radians(df_geo[["lat", "lon"]].to_numpy())
    model = DBSCAN(
        eps=eps_meters / EARTH_RADIUS_M,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree",
    )
    labels = model.fit_predict(coords_rad)
    out = df_geo.copy()
    out["cluster_id"] = labels
    return out


def _precision_label(series: pd.Series) -> pd.Series:
    mapping = {
        "incident": "Incident coordinates",
        "agency_hq": "Agency HQ approximation",
        "agency_hq_fallback": "Dallas HQ fallback",
    }
    return series.fillna("mapped").astype(str).map(mapping).fillna("Mapped location")


def _map_points(df: pd.DataFrame, detail_fallback: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = df.copy()
    out["label"] = out["officer_name"].fillna("Unknown officer")
    out["death_date_label"] = out["death_date"].dt.strftime("%b %d, %Y").fillna("Unknown date")
    out["cause_label"] = out["cause_of_death"].fillna("Cause unavailable")
    out["precision_label"] = _precision_label(out["location_precision"])
    out["detail_label"] = (
        out["incident_location_raw"]
        .fillna(out["agency_name"])
        .fillna(detail_fallback)
    )
    out["rank_label"] = out["rank"].fillna("Rank unavailable")
    return out


def build_map_layers(
    clustered_exact: pd.DataFrame,
    fallback_points: pd.DataFrame,
    cluster_threshold: int,
) -> tuple[list, dict]:
    layers: list = []

    if not clustered_exact.empty:
        show_clustered = (
            len(clustered_exact) >= cluster_threshold
            and clustered_exact[["lat", "lon"]].drop_duplicates().shape[0] > 1
        )

        if show_clustered:
            cluster_points = clustered_exact[clustered_exact["cluster_id"] >= 0]
            noise_points = clustered_exact[clustered_exact["cluster_id"] < 0]

            if not cluster_points.empty:
                centroids = (
                    cluster_points.groupby("cluster_id", as_index=False)
                    .agg(
                        lat=("lat", "mean"),
                        lon=("lon", "mean"),
                        incident_count=("cluster_id", "size"),
                    )
                    .sort_values("incident_count", ascending=False)
                )
                centroids["radius_m"] = (centroids["incident_count"] ** 0.8) * 300
                centroids["label"] = "Cluster " + centroids["cluster_id"].astype(str)
                centroids["death_date_label"] = "Spatial cluster"
                centroids["cause_label"] = "Grouped officer deaths"
                centroids["precision_label"] = "DBSCAN cluster"
                centroids["detail_label"] = centroids["incident_count"].astype(str) + " incidents"
                centroids["rank_label"] = "Cluster centroid"
                layers.append(
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=centroids,
                        get_position="[lon, lat]",
                        get_fill_color=[255, 140, 0, 170],
                        get_radius="radius_m",
                        pickable=True,
                    )
                )

            if not noise_points.empty:
                raw_exact = _map_points(noise_points, "Dallas, TX")
                layers.append(
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=raw_exact,
                        get_position="[lon, lat]",
                        get_fill_color=[220, 53, 69, 185],
                        get_radius=120,
                        pickable=True,
                    )
                )
        else:
            raw_exact = _map_points(clustered_exact, "Dallas, TX")
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=raw_exact,
                    get_position="[lon, lat]",
                    get_fill_color=[220, 53, 69, 185],
                    get_radius=120,
                    pickable=True,
                )
            )

    if not fallback_points.empty:
        approx = _map_points(fallback_points, "Dallas, TX")
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=approx,
                get_position="[lon, lat]",
                get_fill_color=[30, 136, 229, 145],
                get_radius=95,
                pickable=True,
            )
        )

    tooltip = {
        "html": (
            "<b>{label}</b><br/>{rank_label}<br/>{death_date_label}<br/>"
            "{cause_label}<br/>{precision_label}<br/>{detail_label}"
        ),
        "style": {"color": "white"},
    }
    return layers, tooltip


def render_interpretation(title: str, lines: list[str], caveat: str | None = None) -> None:
    if not lines:
        return
    st.markdown(f"**{title}**")
    st.markdown("\n".join(f"- {line}" for line in lines))
    if caveat:
        st.caption(caveat)


def interpret_officer_map(
    exact_geo: pd.DataFrame,
    fallback_points: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    eps_meters: int,
    min_samples: int,
    include_fallback: bool,
) -> list[str]:
    lines: list[str] = []

    if exact_geo.empty:
        lines.append("ODMP did not return exact incident coordinates for the current mapped records, so hotspot detection is not meaningful here.")
    elif cluster_summary.empty:
        lines.append(
            f"With a {eps_meters}-meter radius and minimum {min_samples} incidents, the exact officer-death locations are too dispersed to form a dense DBSCAN hotspot."
        )
    else:
        clustered_points = int(cluster_summary["incident_count"].sum())
        densest = cluster_summary.iloc[0]
        lines.append(
            f"{clustered_points} of {len(exact_geo)} exact incident locations ({clustered_points / len(exact_geo):.0%}) fall into DBSCAN clusters at the current settings."
        )
        lines.append(
            f"The densest hotspot contains {int(densest['incident_count'])} incidents, which is {densest['incident_count'] / len(exact_geo):.0%} of the exact-location dataset."
        )

    if not exact_geo.empty:
        top_cause = exact_geo["cause_of_death"].dropna().value_counts()
        if not top_cause.empty:
            lines.append(
                f"The most common recorded cause among exact mapped incidents is `{top_cause.index[0]}` with {int(top_cause.iloc[0])} records."
            )

    if include_fallback and not fallback_points.empty:
        lines.append(
            f"{len(fallback_points)} blue pins are Dallas Police HQ fallbacks, so use them as coverage markers rather than true incident locations."
        )

    return lines


def interpret_officer_trend(by_year: pd.DataFrame) -> list[str]:
    if by_year.empty:
        return []

    lines: list[str] = []
    peak = by_year.sort_values("officer_deaths", ascending=False).iloc[0]
    mean_count = by_year["officer_deaths"].mean()
    multi_loss_years = int((by_year["officer_deaths"] > 1).sum())

    lines.append(
        f"The largest spike in the series is {int(peak['year'])}, with {int(peak['officer_deaths'])} officer deaths recorded."
    )
    lines.append(
        f"Across {len(by_year)} years with at least one recorded death, the average is {mean_count:.1f} deaths per year."
    )
    lines.append(
        f"{multi_loss_years} years in the series had more than one recorded death, which suggests the timeline is driven by isolated spikes rather than steady annual volume."
    )
    return lines


def _top_confusion(cm_df: pd.DataFrame) -> tuple[str, str, float] | None:
    wrong = cm_df[cm_df["actual"] != cm_df["predicted"]].sort_values("rate", ascending=False)
    if wrong.empty:
        return None
    top = wrong.iloc[0]
    if float(top["rate"]) <= 0:
        return None
    return str(top["actual"]), str(top["predicted"]), float(top["rate"])


def interpret_classifier_results(clf_result: dict, model_df: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    accuracy = float(clf_result["accuracy"])
    f1_macro = float(clf_result["f1_macro"])
    baseline = float(model_df["action_model"].value_counts(normalize=True).iloc[0])

    if f1_macro >= 0.7:
        strength = "strong"
    elif f1_macro >= 0.5:
        strength = "moderate"
    else:
        strength = "limited"

    lines.append(
        f"The action classifier shows {strength} predictive signal with accuracy {accuracy:.3f} and macro F1 {f1_macro:.3f}."
    )
    if accuracy >= baseline:
        lines.append(
            f"It beats a naive most-common-action baseline ({baseline:.3f}) by {(accuracy - baseline) * 100:.1f} percentage points."
        )
    else:
        lines.append(
            f"It does not beat a naive most-common-action baseline ({baseline:.3f}), so the feature set is weak for this filter configuration."
        )

    top_feature = clf_result["importance"]["feature"].iloc[0]
    lines.append(f"The strongest predictor in this run is `{top_feature}`.")

    confusion = _top_confusion(clf_result["cm"])
    if confusion:
        actual, predicted, rate = confusion
        lines.append(
            f"The largest confusion is `{actual}` being predicted as `{predicted}` about {rate:.0%} of the time."
        )

    if accuracy - f1_macro > 0.1:
        lines.append("Accuracy is noticeably higher than macro F1, which usually means the model handles common actions better than rarer ones.")

    return lines


def interpret_regressor_results(reg_result: dict, model_df: pd.DataFrame, age_by_drug: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    mae = float(reg_result["mae"])
    r2 = float(reg_result["r2"])
    baseline_mae = float((model_df["age"] - model_df["age"].median()).abs().mean())

    if r2 >= 0.5:
        strength = "strong"
    elif r2 >= 0.2:
        strength = "moderate"
    elif r2 > 0:
        strength = "limited"
    else:
        strength = "very weak"

    lines.append(f"The age regressor has {strength} explanatory power with R² {r2:.3f} and MAE {mae:.2f} years.")
    if mae <= baseline_mae:
        lines.append(
            f"Compared with a median-age baseline ({baseline_mae:.2f} years MAE), the model reduces typical error by {baseline_mae - mae:.2f} years."
        )
    else:
        lines.append(
            f"It underperforms a median-age baseline ({baseline_mae:.2f} years MAE), so these features do not explain age very well in the current sample."
        )

    top_feature = reg_result["importance"]["feature"].iloc[0]
    lines.append(f"The most influential predictor of age in this run is `{top_feature}`.")

    if len(age_by_drug) >= 2:
        oldest = age_by_drug.iloc[0]
        youngest = age_by_drug.iloc[-1]
        lines.append(
            f"In the observed sample, `{oldest['drug_type_model']}` has the highest median age ({oldest['median_age']:.1f}) while `{youngest['drug_type_model']}` is lowest ({youngest['median_age']:.1f})."
        )

    return lines


FORECAST_LAGS = [1, 2, 3, 6, 12]
FORECAST_NUM_FEATURES = [
    "month_sin",
    "month_cos",
    "trend",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "roll_3",
    "roll_6",
]
FORECAST_FEATURES = ["geography", *FORECAST_NUM_FEATURES]


@st.cache_data(show_spinner=False)
def prepare_arrest_forecast_data(path: str, geography_level: str, min_history_months: int) -> dict:
    arrests = load_arrests(path)
    geo_col = "beat" if geography_level == "Beat" else "zip_code"

    if arrests.empty or geo_col not in arrests.columns:
        return {
            "panel_complete": pd.DataFrame(),
            "model_frame": pd.DataFrame(),
            "coverage": pd.DataFrame(),
            "last_complete_month": pd.NaT,
            "dropped_incomplete_month": False,
        }

    d = arrests.dropna(subset=["arrest_date", geo_col]).copy()
    if d.empty:
        return {
            "panel_complete": pd.DataFrame(),
            "model_frame": pd.DataFrame(),
            "coverage": pd.DataFrame(),
            "last_complete_month": pd.NaT,
            "dropped_incomplete_month": False,
        }

    d["geography"] = d[geo_col].astype(str).str.strip()
    d = d[d["geography"].ne("")].copy()
    d["month"] = d["arrest_date"].dt.to_period("M").dt.to_timestamp()

    latest_date = d["arrest_date"].max()
    latest_month = latest_date.to_period("M").to_timestamp()
    latest_month_end = latest_month + pd.offsets.MonthEnd(0)
    dropped_incomplete_month = latest_date.normalize() < latest_month_end.normalize()
    if dropped_incomplete_month:
        d = d[d["month"] < latest_month].copy()

    if d.empty:
        return {
            "panel_complete": pd.DataFrame(),
            "model_frame": pd.DataFrame(),
            "coverage": pd.DataFrame(),
            "last_complete_month": pd.NaT,
            "dropped_incomplete_month": dropped_incomplete_month,
        }

    monthly_counts = (
        d.groupby(["geography", "month"])
        .size()
        .reset_index(name="arrest_count")
    )

    coverage = (
        monthly_counts.groupby("geography", as_index=False)
        .agg(
            total_arrests=("arrest_count", "sum"),
            active_months=("month", "nunique"),
        )
        .sort_values("total_arrests", ascending=False)
    )
    coverage = coverage[coverage["active_months"] >= min_history_months].copy()
    if coverage.empty:
        return {
            "panel_complete": pd.DataFrame(),
            "model_frame": pd.DataFrame(),
            "coverage": pd.DataFrame(),
            "last_complete_month": pd.NaT,
            "dropped_incomplete_month": dropped_incomplete_month,
        }

    monthly_counts = monthly_counts[monthly_counts["geography"].isin(coverage["geography"])].copy()
    month_index = pd.date_range(monthly_counts["month"].min(), monthly_counts["month"].max(), freq="MS")
    geography_values = coverage["geography"].sort_values().tolist()

    full_index = pd.MultiIndex.from_product(
        [geography_values, month_index],
        names=["geography", "month"],
    )
    panel_complete = (
        monthly_counts.set_index(["geography", "month"])
        .reindex(full_index, fill_value=0)
        .reset_index()
        .sort_values(["geography", "month"])
        .reset_index(drop=True)
    )

    start_month = month_index.min()
    panel_complete["trend"] = (
        (panel_complete["month"].dt.year - start_month.year) * 12
        + (panel_complete["month"].dt.month - start_month.month)
    ).astype(float)
    panel_complete["month_sin"] = np.sin(2 * np.pi * panel_complete["month"].dt.month / 12)
    panel_complete["month_cos"] = np.cos(2 * np.pi * panel_complete["month"].dt.month / 12)

    grouped = panel_complete.groupby("geography")["arrest_count"]
    for lag in FORECAST_LAGS:
        panel_complete[f"lag_{lag}"] = grouped.shift(lag)
    panel_complete["roll_3"] = grouped.transform(lambda s: s.shift(1).rolling(3).mean())
    panel_complete["roll_6"] = grouped.transform(lambda s: s.shift(1).rolling(6).mean())

    model_frame = panel_complete.dropna(subset=FORECAST_NUM_FEATURES).copy()
    coverage["avg_monthly_arrests"] = coverage["total_arrests"] / len(month_index)

    return {
        "panel_complete": panel_complete,
        "model_frame": model_frame,
        "coverage": coverage.sort_values("total_arrests", ascending=False).reset_index(drop=True),
        "last_complete_month": panel_complete["month"].max(),
        "dropped_incomplete_month": dropped_incomplete_month,
    }


@st.cache_resource(show_spinner=False)
def train_arrest_forecast_model(
    path: str,
    geography_level: str,
    min_history_months: int,
    holdout_months: int,
) -> dict:
    prepared = prepare_arrest_forecast_data(path, geography_level, min_history_months)
    model_frame = prepared["model_frame"]
    if model_frame.empty:
        return {
            "pipeline": None,
            "test_predictions": pd.DataFrame(),
            "metrics": {},
        }

    unique_months = pd.Index(sorted(model_frame["month"].unique()))
    if len(unique_months) <= holdout_months:
        return {
            "pipeline": None,
            "test_predictions": pd.DataFrame(),
            "metrics": {},
        }

    split_month = unique_months[-holdout_months]
    train = model_frame[model_frame["month"] < split_month].copy()
    test = model_frame[model_frame["month"] >= split_month].copy()
    if train.empty or test.empty:
        return {
            "pipeline": None,
            "test_predictions": pd.DataFrame(),
            "metrics": {},
        }

    prep = ColumnTransformer(
        transformers=[
            (
                "geo",
                OneHotEncoder(handle_unknown="ignore"),
                ["geography"],
            ),
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                FORECAST_NUM_FEATURES,
            ),
        ]
    )

    reg = RandomForestRegressor(
        n_estimators=350,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    pipe = Pipeline([("prep", prep), ("model", reg)])
    pipe.fit(train[FORECAST_FEATURES], train["arrest_count"])

    test = test.copy()
    test["prediction"] = np.clip(pipe.predict(test[FORECAST_FEATURES]), 0, None)
    test["baseline_prediction"] = test["lag_1"].clip(lower=0)

    abs_err = (test["arrest_count"] - test["prediction"]).abs()
    base_abs_err = (test["arrest_count"] - test["baseline_prediction"]).abs()
    total_actual = float(test["arrest_count"].sum())

    metrics = {
        "mae": float(mean_absolute_error(test["arrest_count"], test["prediction"])),
        "baseline_mae": float(mean_absolute_error(test["arrest_count"], test["baseline_prediction"])),
        "wape": float(abs_err.sum() / total_actual) if total_actual else float("nan"),
        "baseline_wape": float(base_abs_err.sum() / total_actual) if total_actual else float("nan"),
        "holdout_months": int(holdout_months),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }

    return {
        "pipeline": pipe,
        "test_predictions": test,
        "metrics": metrics,
    }


def build_future_feature_rows(history: pd.DataFrame, target_month: pd.Timestamp) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame(columns=FORECAST_FEATURES)

    start_month = history["month"].min()
    rows: list[dict[str, float | str]] = []
    for geography, geo_history in history.groupby("geography"):
        counts = geo_history.sort_values("month")["arrest_count"].tolist()
        if len(counts) < 12:
            continue
        rows.append(
            {
                "geography": geography,
                "month_sin": float(np.sin(2 * np.pi * target_month.month / 12)),
                "month_cos": float(np.cos(2 * np.pi * target_month.month / 12)),
                "trend": float((target_month.year - start_month.year) * 12 + (target_month.month - start_month.month)),
                "lag_1": float(counts[-1]),
                "lag_2": float(counts[-2]),
                "lag_3": float(counts[-3]),
                "lag_6": float(counts[-6]),
                "lag_12": float(counts[-12]),
                "roll_3": float(np.mean(counts[-3:])),
                "roll_6": float(np.mean(counts[-6:])),
            }
        )
    return pd.DataFrame(rows, columns=FORECAST_FEATURES)


def forecast_arrest_counts(
    panel_complete: pd.DataFrame,
    pipeline: Pipeline | None,
    horizon: int,
    geographies: list[str] | None = None,
) -> pd.DataFrame:
    if pipeline is None or panel_complete.empty or horizon < 1:
        return pd.DataFrame(columns=["geography", "month", "forecast_count"])

    history = panel_complete.copy()
    if geographies is not None:
        history = history[history["geography"].isin(geographies)].copy()
    if history.empty:
        return pd.DataFrame(columns=["geography", "month", "forecast_count"])

    forecasts: list[pd.DataFrame] = []
    for _ in range(horizon):
        target_month = history["month"].max() + pd.offsets.MonthBegin(1)
        feature_rows = build_future_feature_rows(history, target_month)
        if feature_rows.empty:
            break
        feature_rows["forecast_count"] = np.clip(pipeline.predict(feature_rows[FORECAST_FEATURES]), 0, None)
        feature_rows["month"] = target_month
        forecasts.append(feature_rows[["geography", "month", "forecast_count"]].copy())

        append_rows = feature_rows[["geography", "month", "forecast_count"]].rename(
            columns={"forecast_count": "arrest_count"}
        )
        history = pd.concat([history, append_rows], ignore_index=True)

    if not forecasts:
        return pd.DataFrame(columns=["geography", "month", "forecast_count"])
    return pd.concat(forecasts, ignore_index=True)


def interpret_forecast_results(
    geography_level: str,
    geography: str,
    actual_history: pd.DataFrame,
    forecast_df: pd.DataFrame,
    selected_backtest: pd.DataFrame,
    model_metrics: dict,
) -> list[str]:
    lines: list[str] = []
    if actual_history.empty or forecast_df.empty:
        return lines

    next_forecast = float(forecast_df.iloc[0]["forecast_count"])
    recent_3 = float(actual_history.tail(3)["arrest_count"].mean()) if len(actual_history) >= 3 else float(actual_history["arrest_count"].mean())
    recent_12 = float(actual_history.tail(12)["arrest_count"].mean()) if len(actual_history) >= 12 else float(actual_history["arrest_count"].mean())

    if recent_3 > 0:
        pct = (next_forecast - recent_3) / recent_3
        if pct > 0.08:
            lines.append(
                f"{geography_level} `{geography}` is forecast to run above its recent 3-month average by about {pct:.0%} next month."
            )
        elif pct < -0.08:
            lines.append(
                f"{geography_level} `{geography}` is forecast to run below its recent 3-month average by about {abs(pct):.0%} next month."
            )
        else:
            lines.append(f"{geography_level} `{geography}` is forecast to stay close to its recent 3-month arrest level next month.")

    if recent_12 > 0:
        long_gap = (next_forecast - recent_12) / recent_12
        lines.append(
            f"Relative to its trailing 12-month average, the next-month forecast is {long_gap:+.0%}."
        )

    if not selected_backtest.empty:
        geo_mae = float(mean_absolute_error(selected_backtest["arrest_count"], selected_backtest["prediction"]))
        geo_baseline_mae = float(
            mean_absolute_error(selected_backtest["arrest_count"], selected_backtest["baseline_prediction"])
        )
        if geo_mae <= geo_baseline_mae:
            lines.append(
                f"On the holdout window for `{geography}`, the model beats a simple last-month baseline by {geo_baseline_mae - geo_mae:.2f} arrests of MAE."
            )
        else:
            lines.append(
                f"On the holdout window for `{geography}`, a simple last-month baseline outperforms the model by {geo_mae - geo_baseline_mae:.2f} arrests of MAE."
            )

    if model_metrics:
        lines.append(
            f"Across all modeled {geography_level.lower()} series, holdout MAE is {model_metrics['mae']:.2f} arrests versus {model_metrics['baseline_mae']:.2f} for the naive baseline."
        )

    return lines


def fit_action_classifier(df_model: pd.DataFrame) -> dict:
    X = df_model[["drug_type_model", "age"]]
    y = df_model["action_model"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    prep = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["drug_type_model"],
            ),
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                ["age"],
            ),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    pipe = Pipeline([("prep", prep), ("model", clf)])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    labels = sorted(y_test.unique().tolist())

    cm = confusion_matrix(y_test, pred, labels=labels, normalize="true")
    cm_df = (
        pd.DataFrame(cm, index=labels, columns=labels)
        .reset_index(names="actual")
        .melt(id_vars="actual", var_name="predicted", value_name="rate")
    )

    feat_names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pipe.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({"feature": feat_names, "importance": imp}).sort_values("importance", ascending=False)
    imp_df["feature"] = (
        imp_df["feature"]
        .str.replace("cat__drug_type_model_", "drug: ", regex=False)
        .str.replace("num__age", "age", regex=False)
    )

    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "cm": cm_df,
        "importance": imp_df.head(15),
    }


def fit_age_regressor(df_model: pd.DataFrame) -> dict:
    X = df_model[["drug_type_model", "action_model"]]
    y = df_model["age"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
    )

    prep = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["drug_type_model", "action_model"],
            ),
        ]
    )

    reg = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )

    pipe = Pipeline([("prep", prep), ("model", reg)])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)

    feat_names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pipe.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({"feature": feat_names, "importance": imp}).sort_values("importance", ascending=False)
    imp_df["feature"] = (
        imp_df["feature"]
        .str.replace("cat__drug_type_model_", "drug: ", regex=False)
        .str.replace("cat__action_model_", "action: ", regex=False)
    )

    scatter = pd.DataFrame(
        {
            "actual_age": y_test,
            "predicted_age": pred,
        }
    )

    return {
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
        "importance": imp_df.head(15),
        "scatter": scatter,
    }


def prepare_arrests_model_frame(
    arrests: pd.DataFrame,
    sample_size: int,
    top_drugs: int,
    top_actions: int,
    only_drug_related: bool,
) -> pd.DataFrame:
    d = arrests.copy()
    d = d.dropna(subset=["action", "age"])

    if only_drug_related:
        d = d[d["is_drug_related"]]

    d["drug_type"] = d["drug_type"].fillna("No drug specified")

    if len(d) > sample_size:
        d = d.sample(sample_size, random_state=42)

    top_drug_vals = d["drug_type"].value_counts().head(top_drugs).index
    top_action_vals = d["action"].value_counts().head(top_actions).index

    d["drug_type_model"] = np.where(d["drug_type"].isin(top_drug_vals), d["drug_type"], "Other drug type")
    d["action_model"] = np.where(d["action"].isin(top_action_vals), d["action"], "Other action")

    d = d[d["action_model"] != "Other action"]
    return d


st.title("Dallas Policing ML Lab")
st.caption(
    "Dashboard focused on three goals: officer-fatality location patterns, arrest forecasting by geography, and ML insights from arrests data."
)

arrests = load_arrests(str(ARRESTS_PATH))
officer_deaths = load_officer_deaths(str(OFFICER_DEATHS_PATH))

tab1, tab2, tab3 = st.tabs(
    [
        "Officer Fatalities (Location ML)",
        "Arrest Forecasting (Beat/ZIP)",
        "Arrests ML (Drug, Action, Age)",
    ]
)

with tab1:
    st.subheader("Officer Fatalities: Location Correlation via Clustering")
    st.write(
        "This section uses unsupervised ML (DBSCAN) to detect spatial concentration in officer-fatality incidents."
    )
    st.code("python etl/scrape_officer_deaths_dallas.py", language="bash")

    if officer_deaths.empty:
        st.warning(
            "Missing `data/processed/officer_deaths_dallas.csv`. Run the scraper script first, then refresh this page."
        )
    else:
        mappable = officer_deaths.dropna(subset=["lat", "lon"]).copy()
        exact_geo = mappable[mappable["location_precision"].eq("incident")].copy()
        fallback_geo = mappable[mappable["location_precision"].isin(["agency_hq", "agency_hq_fallback"])].copy()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total officer deaths", f"{len(officer_deaths):,}")
        c2.metric("Mapped records", f"{len(mappable):,}")
        c3.metric("Exact incident pins", f"{len(exact_geo):,}")
        c4.metric("HQ-based pins", f"{len(fallback_geo):,}")
        year_min = int(officer_deaths["year"].min()) if officer_deaths["year"].notna().any() else 0
        year_max = int(officer_deaths["year"].max()) if officer_deaths["year"].notna().any() else 0
        st.caption(f"Year range: {year_min} - {year_max}" if year_min else "Year range: N/A")

        if mappable.empty:
            st.info("Officer records are present, but no mappable coordinates were loaded from the processed CSV.")
        else:
            m1, m2, m3 = st.columns(3)
            cluster_threshold = m1.slider("Cluster map when incidents >=", 10, 300, 40, step=5)
            eps_meters = m2.slider("DBSCAN radius (meters)", 200, 3000, 900, step=100)
            min_samples = m3.slider("Minimum incidents per cluster", 2, 8, 2)

            include_fallback = st.toggle(
                "Include HQ fallback pins",
                value=exact_geo.empty and not fallback_geo.empty,
                help="Shows approximate Dallas Police HQ markers for records without ODMP incident coordinates.",
            )

            if include_fallback and not fallback_geo.empty:
                st.caption("Red markers are exact incident locations. Blue markers are HQ-based approximations.")

            if not exact_geo.empty:
                clustered_exact = run_dbscan(exact_geo, eps_meters=eps_meters, min_samples=min_samples)
            else:
                clustered_exact = exact_geo.copy()
                clustered_exact["cluster_id"] = pd.Series(dtype=int)
            fallback_for_map = fallback_geo if include_fallback else fallback_geo.iloc[0:0].copy()
            layers, tooltip = build_map_layers(
                clustered_exact=clustered_exact,
                fallback_points=fallback_for_map,
                cluster_threshold=cluster_threshold,
            )

            map_points = pd.concat(
                [
                    clustered_exact.drop(columns=["cluster_id"], errors="ignore"),
                    fallback_for_map,
                ],
                ignore_index=True,
            )

            if map_points.empty:
                st.info("No officer pins are selected for the map. Re-enable HQ fallback pins to see approximate locations.")
            else:
                center_lat = float(map_points["lat"].mean())
                center_lon = float(map_points["lon"].mean())
                deck = pdk.Deck(
                    map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
                    initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=10, pitch=0),
                    layers=layers,
                    tooltip=tooltip,
                )
                st.pydeck_chart(deck, use_container_width=True)

            cluster_summary = (
                clustered_exact[clustered_exact["cluster_id"] >= 0]
                .groupby("cluster_id", as_index=False)
                .agg(
                    incident_count=("cluster_id", "size"),
                    mean_lat=("lat", "mean"),
                    mean_lon=("lon", "mean"),
                )
                .sort_values("incident_count", ascending=False)
            )

            if not cluster_summary.empty:
                top_cluster_share = cluster_summary["incident_count"].max() / len(clustered_exact)
                st.metric("Share in densest cluster", f"{top_cluster_share:.1%}")
                st.dataframe(cluster_summary, use_container_width=True, hide_index=True)
            elif exact_geo.empty and not fallback_geo.empty:
                st.info("Only HQ-based fallback pins are available for the current view, so spatial clustering is skipped.")
            else:
                st.info("No dense clusters detected at current DBSCAN settings.")

            render_interpretation(
                "Map Interpretation",
                interpret_officer_map(
                    exact_geo=clustered_exact,
                    fallback_points=fallback_for_map,
                    cluster_summary=cluster_summary,
                    eps_meters=eps_meters,
                    min_samples=min_samples,
                    include_fallback=include_fallback,
                ),
                caveat="DBSCAN finds spatial density, not causation. Blue fallback pins are approximations, not incident coordinates.",
            )

        by_year = (
            officer_deaths.dropna(subset=["year"])
            .groupby("year")
            .size()
            .reset_index(name="officer_deaths")
            .sort_values("year")
        )
        if not by_year.empty:
            chart = (
                alt.Chart(by_year)
                .mark_line(point=True)
                .encode(
                    x=alt.X("year:Q", title="Year"),
                    y=alt.Y("officer_deaths:Q", title="Officer deaths"),
                    tooltip=["year", "officer_deaths"],
                )
                .properties(height=260)
            )
            st.altair_chart(chart, use_container_width=True)
            render_interpretation(
                "Trend Interpretation",
                interpret_officer_trend(by_year),
                caveat="The yearly line is a count of recorded deaths, not a rate adjusted for staffing levels or patrol exposure.",
            )

with tab2:
    st.subheader("Arrest Forecasting by Beat or ZIP")
    st.write(
        "This section forecasts monthly arrest counts by geography using lag history, seasonality, and a shared random-forest model."
    )

    if arrests.empty:
        st.error(f"Arrests dataset not found at `{ARRESTS_PATH}`.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        geography_level = f1.selectbox("Forecast level", ["Beat", "ZIP"], index=0)
        min_history_months = f2.slider("Minimum active months", 24, 120, 36, step=12)
        holdout_months = f3.slider("Backtest months", 3, 18, 12, step=3)
        forecast_horizon = f4.slider("Forecast horizon", 1, 12, 6)

        forecast_data = prepare_arrest_forecast_data(
            str(ARRESTS_PATH),
            geography_level,
            min_history_months,
        )

        if forecast_data["panel_complete"].empty or forecast_data["coverage"].empty:
            st.warning("Not enough geography history is available for forecasting with the current filters.")
        else:
            coverage = forecast_data["coverage"].copy()
            coverage_lookup = coverage.set_index("geography")
            geography_options = coverage["geography"].tolist()
            selected_geo = st.selectbox(
                f"Select {geography_level}",
                geography_options,
                format_func=lambda g: (
                    f"{geography_level} {g} "
                    f"({int(coverage_lookup.loc[g, 'total_arrests']):,} total arrests, "
                    f"{coverage_lookup.loc[g, 'avg_monthly_arrests']:.1f}/month)"
                ),
            )

            with st.spinner("Training forecast model..."):
                forecast_model = train_arrest_forecast_model(
                    str(ARRESTS_PATH),
                    geography_level,
                    min_history_months,
                    holdout_months,
                )

            if forecast_model["pipeline"] is None:
                st.warning("The forecasting model could not be trained with the current settings.")
            else:
                selected_history = (
                    forecast_data["panel_complete"][forecast_data["panel_complete"]["geography"] == selected_geo]
                    .sort_values("month")[["geography", "month", "arrest_count"]]
                    .reset_index(drop=True)
                )
                selected_forecast = forecast_arrest_counts(
                    forecast_data["panel_complete"],
                    forecast_model["pipeline"],
                    forecast_horizon,
                    geographies=[selected_geo],
                )
                next_month_all = (
                    forecast_arrest_counts(
                        forecast_data["panel_complete"],
                        forecast_model["pipeline"],
                        1,
                    )
                    .merge(
                        coverage[["geography", "avg_monthly_arrests", "total_arrests"]],
                        on="geography",
                        how="left",
                    )
                    .sort_values("forecast_count", ascending=False)
                )
                selected_backtest = (
                    forecast_model["test_predictions"][forecast_model["test_predictions"]["geography"] == selected_geo]
                    .sort_values("month")
                    .copy()
                )

                overall_metrics = forecast_model["metrics"]
                selected_mae = (
                    float(mean_absolute_error(selected_backtest["arrest_count"], selected_backtest["prediction"]))
                    if not selected_backtest.empty
                    else overall_metrics["mae"]
                )
                selected_baseline_mae = (
                    float(
                        mean_absolute_error(
                            selected_backtest["arrest_count"],
                            selected_backtest["baseline_prediction"],
                        )
                    )
                    if not selected_backtest.empty
                    else overall_metrics["baseline_mae"]
                )
                next_month_forecast = (
                    float(selected_forecast.iloc[0]["forecast_count"])
                    if not selected_forecast.empty
                    else float("nan")
                )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric(f"Eligible {geography_level.lower()}s", f"{len(coverage):,}")
                c2.metric(
                    "Last complete month",
                    forecast_data["last_complete_month"].strftime("%b %Y")
                    if pd.notna(forecast_data["last_complete_month"])
                    else "N/A",
                )
                c3.metric("Next month forecast", f"{next_month_forecast:.0f}" if pd.notna(next_month_forecast) else "N/A")
                c4.metric(
                    "Holdout MAE",
                    f"{selected_mae:.2f}",
                    delta=f"{selected_baseline_mae - selected_mae:+.2f}",
                )

                if forecast_data["dropped_incomplete_month"]:
                    st.caption("The latest partial month was excluded from training so the forecast is based on complete monthly counts.")

                chart_actual = selected_history.tail(24).copy()
                chart_actual["series"] = "Observed"
                chart_actual["value"] = chart_actual["arrest_count"]
                chart_forecast = selected_forecast.copy()
                chart_forecast["series"] = "Forecast"
                chart_forecast["value"] = chart_forecast["forecast_count"]
                forecast_chart_df = pd.concat(
                    [
                        chart_actual[["month", "series", "value"]],
                        chart_forecast[["month", "series", "value"]],
                    ],
                    ignore_index=True,
                )

                forecast_chart = (
                    alt.Chart(forecast_chart_df)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("month:T", title="Month"),
                        y=alt.Y("value:Q", title="Arrests"),
                        color=alt.Color("series:N", title="Series"),
                        strokeDash=alt.StrokeDash("series:N", title="Series"),
                        tooltip=[
                            alt.Tooltip("month:T", title="Month"),
                            alt.Tooltip("series:N", title="Series"),
                            alt.Tooltip("value:Q", title="Arrests", format=".1f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(forecast_chart, use_container_width=True)

                if not selected_backtest.empty:
                    backtest_chart_df = pd.concat(
                        [
                            selected_backtest[["month", "arrest_count"]]
                            .rename(columns={"arrest_count": "value"})
                            .assign(series="Actual"),
                            selected_backtest[["month", "prediction"]]
                            .rename(columns={"prediction": "value"})
                            .assign(series="Model"),
                            selected_backtest[["month", "baseline_prediction"]]
                            .rename(columns={"baseline_prediction": "value"})
                            .assign(series="Naive lag-1"),
                        ],
                        ignore_index=True,
                    )
                    backtest_chart = (
                        alt.Chart(backtest_chart_df)
                        .mark_line(point=True)
                        .encode(
                            x=alt.X("month:T", title="Holdout month"),
                            y=alt.Y("value:Q", title="Arrests"),
                            color=alt.Color("series:N", title="Series"),
                            strokeDash=alt.StrokeDash("series:N", title="Series"),
                            tooltip=[
                                alt.Tooltip("month:T", title="Month"),
                                alt.Tooltip("series:N", title="Series"),
                                alt.Tooltip("value:Q", title="Arrests", format=".1f"),
                            ],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(backtest_chart, use_container_width=True)

                render_interpretation(
                    "Forecast Interpretation",
                    interpret_forecast_results(
                        geography_level=geography_level,
                        geography=selected_geo,
                        actual_history=selected_history,
                        forecast_df=selected_forecast,
                        selected_backtest=selected_backtest,
                        model_metrics=overall_metrics,
                    ),
                    caveat="These are monthly arrest-count forecasts based on historical patterns. They do not explain causes and should not be treated as a certainty.",
                )

                st.markdown("**Forecast Table**")
                st.dataframe(
                    selected_forecast.assign(forecast_count=lambda df: df["forecast_count"].round(1)),
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown(f"**Top {geography_level}s Forecasted for Next Month**")
                st.dataframe(
                    next_month_all.head(10).assign(
                        forecast_count=lambda df: df["forecast_count"].round(1),
                        avg_monthly_arrests=lambda df: df["avg_monthly_arrests"].round(1),
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

with tab3:
    st.subheader("Arrests ML: Drug Type vs Arrest Action and Age")

    if arrests.empty:
        st.error(f"Arrests dataset not found at `{ARRESTS_PATH}`.")
    else:
        s1, s2, s3, s4 = st.columns(4)
        sample_size = s1.slider("Rows for modeling", 5000, 120000, 40000, step=5000)
        top_drugs = s2.slider("Top drug types kept", 4, 20, 10)
        top_actions = s3.slider("Top actions kept", 3, 15, 8)
        only_drug_related = s4.toggle("Only drug-related arrests", value=True)

        model_df = prepare_arrests_model_frame(
            arrests=arrests,
            sample_size=sample_size,
            top_drugs=top_drugs,
            top_actions=top_actions,
            only_drug_related=only_drug_related,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Rows used", f"{len(model_df):,}")
        m2.metric("Drug categories", f"{model_df['drug_type_model'].nunique():,}")
        m3.metric("Action classes", f"{model_df['action_model'].nunique():,}")

        if len(model_df) < 200 or model_df["action_model"].nunique() < 2:
            st.warning("Not enough usable rows/classes for modeling. Adjust filters and try again.")
        else:
            with st.spinner("Training ML models..."):
                clf_result = fit_action_classifier(model_df)
                reg_result = fit_age_regressor(model_df)

            st.markdown("**Model 1: Predict arrest action from drug type + age**")
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{clf_result['accuracy']:.3f}")
            c2.metric("Macro F1", f"{clf_result['f1_macro']:.3f}")
            render_interpretation(
                "Classifier Interpretation",
                interpret_classifier_results(clf_result, model_df),
                caveat="These scores reflect pattern detection in the filtered sample only; they are not causal findings and may shift when you change the sliders.",
            )

            cm_chart = (
                alt.Chart(clf_result["cm"])
                .mark_rect()
                .encode(
                    x=alt.X("predicted:N", title="Predicted action"),
                    y=alt.Y("actual:N", title="Actual action"),
                    color=alt.Color("rate:Q", title="Rate", scale=alt.Scale(scheme="blues")),
                    tooltip=["actual", "predicted", alt.Tooltip("rate:Q", format=".2f")],
                )
                .properties(height=320)
            )
            st.altair_chart(cm_chart, use_container_width=True)

            imp_chart_1 = (
                alt.Chart(clf_result["importance"])
                .mark_bar(color="#1f77b4")
                .encode(
                    x=alt.X("importance:Q", title="Feature importance"),
                    y=alt.Y("feature:N", sort="-x", title="Feature"),
                    tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
                )
                .properties(height=320)
            )
            st.altair_chart(imp_chart_1, use_container_width=True)

            st.markdown("**Model 2: Predict arrestee age from drug type + arrest action**")
            r1, r2 = st.columns(2)
            r1.metric("MAE (years)", f"{reg_result['mae']:.2f}")
            r2.metric("R²", f"{reg_result['r2']:.3f}")

            scatter_chart = (
                alt.Chart(reg_result["scatter"])
                .mark_circle(size=28, opacity=0.35, color="#ff7f0e")
                .encode(
                    x=alt.X("actual_age:Q", title="Actual age"),
                    y=alt.Y("predicted_age:Q", title="Predicted age"),
                    tooltip=["actual_age", "predicted_age"],
                )
                .properties(height=320)
            )
            st.altair_chart(scatter_chart, use_container_width=True)

            imp_chart_2 = (
                alt.Chart(reg_result["importance"])
                .mark_bar(color="#2ca02c")
                .encode(
                    x=alt.X("importance:Q", title="Feature importance"),
                    y=alt.Y("feature:N", sort="-x", title="Feature"),
                    tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
                )
                .properties(height=320)
            )
            st.altair_chart(imp_chart_2, use_container_width=True)

            age_by_drug = (
                model_df.groupby("drug_type_model")["age"]
                .median()
                .reset_index(name="median_age")
                .sort_values("median_age", ascending=False)
                .head(15)
            )
            render_interpretation(
                "Age Model Interpretation",
                interpret_regressor_results(reg_result, model_df, age_by_drug),
                caveat="R² near zero means drug type and arrest action explain little of the variation in age by themselves.",
            )
            st.markdown("**Observed median age by drug type (sample)**")
            st.dataframe(age_by_drug, use_container_width=True, hide_index=True)

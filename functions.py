
import matplotlib.pyplot as plt
from pathlib import Path
import dataset 

def save_loss_plot(
    history_df,
    save_path,
    dpi=150,
):
    """
    Save the training-versus-validation loss plot.
    """

    save_path = Path(save_path)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        history_df["epoch"],
        history_df["train_loss"],
        color="tab:blue",
        linewidth=2,
        marker="o",
        markersize=3,
        label="Training loss",
    )

    ax.plot(
        history_df["epoch"],
        history_df["val_loss"],
        color="tab:orange",
        linewidth=2,
        marker="o",
        markersize=3,
        label="Validation loss",
    )

    best_row = history_df.loc[
        history_df["val_loss"].idxmin()
    ]

    ax.scatter(
        best_row["epoch"],
        best_row["val_loss"],
        color="red",
        s=70,
        zorder=5,
        label=(
            f"Best validation loss "
            f"(epoch {int(best_row['epoch'])})"
        ),
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Quantile loss")
    ax.set_title("Training and Validation Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(fig)


    import dataset
from torch.utils.data import DataLoader

def create_test_dataloader(
    weather_test,
    features_test,
    normalization_info,
    historical_cols,
    future_query_cols,
    weather_cols,
    batch_size,
    seq_len,
    target_col="Active_Power",
    num_workers=0,  # Use 0 on Windows/Jupyter to avoid multiprocessing errors
    expected_feature_rows_per_day=288,
    expected_weather_rows_per_day=24,
):
    # Helper to apply pre-fitted scaler while keeping excluded columns untouched
    def apply_saved_scaler(df, norm_dict):
        df_scaled = df.copy()
        scaler = norm_dict["scaler"]
        excluded = set(norm_dict["excluded_columns"])
        
        # Match the exact column order the scaler was fitted on
        if hasattr(scaler, "feature_names_in_"):
            cols_to_scale = list(scaler.feature_names_in_)
        else:
            cols_to_scale = [c for c in df.columns if c not in excluded]
            
        df_scaled[cols_to_scale] = scaler.transform(df[cols_to_scale])
        return df_scaled

    # 1. Transform weather and feature test DataFrames using saved scalers
    weather_test_scaled = apply_saved_scaler(weather_test, normalization_info["weather"])
    features_test_scaled = apply_saved_scaler(features_test, normalization_info["features"])

    # 2. Construct the PVDailyForecastDataset
    test_dataset = dataset.PVDailyForecastDataset(
        data_query_features=features_test_scaled,
        filtered_weather_data=weather_test_scaled,
        historical_cols=historical_cols,
        future_query_cols=future_query_cols,
        target_col=target_col,
        time_col="timestamp",
        weather_time_col="time",
        weather_cols=weather_cols,
        seq_len=seq_len,
        expected_historical_rows_per_day=expected_feature_rows_per_day,
        expected_future_rows_per_day=expected_feature_rows_per_day,
        expected_weather_rows_per_day=expected_weather_rows_per_day,
    )

    # 3. Return the DataLoader
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )




##################################################################################################
# FOR DEPLOYMENT
##################################################################################################

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

def plot(df, cols, band=False):
    fig = go.Figure()
    if band:
        fig.add_scatter(x=df.index, y=df["q90"], line_width=0, showlegend=False)
        fig.add_scatter(x=df.index, y=df["q10"], line_width=0, fill="tonexty", name="q10-q90")
    for c in cols:
        fig.add_scatter(x=df.index, y=df[c], name=c)
    st.plotly_chart(fig)

def show_results(results_df):
    s = results_df.set_index("timestamp")
    prev = s["actual"].reindex(s.index - pd.Timedelta("24h")).values
    d = s.assign(prev=prev).dropna()
    d = d[d["actual"] > 0]  # PV daylight only
    err = (d["q50"] - d["actual"]).abs()

    c = st.columns(4)
    c[0].metric("MAE", f"{err.mean():.3f}")
    c[1].metric("RMSE", f"{((d.q50 - d.actual) ** 2).mean() ** 0.5:.3f}")
    c[2].metric("Skill score", f"{1 - err.mean() / (d.prev - d.actual).abs().mean():.2f}")
    c[3].metric("Coverage (ideal 80%)", f"{d.actual.between(d.q10, d.q90).mean():.0%}")

    st.subheader("Full year (daily average)")
    plot(s[["actual", "q50"]].resample("D").mean(), ["actual", "q50"])

    st.subheader("MAE by month")
    st.bar_chart(err.resample("MS").mean())

    st.subheader("7-day view")
    weekly = err.resample("W").mean().dropna().sort_values()
    choice = st.radio("Week", ["Best", "Typical", "Worst", "Pick date"], horizontal=True)
    if choice == "Pick date":
        start = pd.Timestamp(st.date_input("Start", s.index.min()))
    else:
        i = {"Best": 0, "Typical": len(weekly) // 2, "Worst": -1}[choice]
        start = weekly.index[i] - pd.Timedelta("6D")
    week = s[(s.index >= start) & (s.index < start + pd.Timedelta("7D"))]
    plot(week, ["actual", "q50"], band=True)
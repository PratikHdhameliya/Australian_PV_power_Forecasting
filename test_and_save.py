from pathlib import Path
from contextlib import redirect_stdout
import io

import numpy as np
import pandas as pd
import torch

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)





def plot_and_save_every_7_available_days(
    results_df,
    save_dir,
    normalization_info,
    target_col="Active_Power",
    dpi=150,
    include_incomplete_group=False,
):
    """
    Plot each group of 7 available days with no visual gaps
    for missing calendar days.

    The values are converted back to the original target scale
    using the training min/max stored in normalization_info.

    Required columns:
        timestamp, actual, q10, q50, q90
    """

    required_cols = {
        "timestamp",
        "actual",
        "q10",
        "q50",
        "q90",
    }

    missing_cols = required_cols - set(results_df.columns)

    if missing_cols:
        raise KeyError(
            f"Missing required columns: {sorted(missing_cols)}"
        )

    # ---------------------------------------------------------
    # Get training min/max for the target
    # ---------------------------------------------------------
    try:
        target_info = (
            normalization_info["features"]
            ["min_max"]
            [target_col]
        )

        target_min = float(target_info["min"])
        target_max = float(target_info["max"])

    except KeyError as error:
        raise KeyError(
            f"Could not find min/max information for "
            f"'{target_col}' in normalization_info."
        ) from error

    target_range = target_max - target_min

    if target_range == 0:
        raise ValueError(
            f"Training min and max for '{target_col}' are equal: "
            f"{target_min}."
        )

    # ---------------------------------------------------------
    # Prepare output directory and data
    # ---------------------------------------------------------
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    plot_df = results_df.copy()

    plot_df["timestamp"] = pd.to_datetime(
        plot_df["timestamp"]
    )

    plot_df = (
        plot_df
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    plot_df["_date"] = (
        plot_df["timestamp"]
        .dt.normalize()
    )

    available_dates = (
        plot_df["_date"]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    if not available_dates:
        raise ValueError("No available dates were found.")

    # ---------------------------------------------------------
    # Denormalize once before plotting
    # ---------------------------------------------------------
    value_cols = ["actual", "q10", "q50", "q90"]

    for col in value_cols:
        plot_df[col] = (
            plot_df[col] * target_range
            + target_min
        )

    # Split available dates into groups of 7
    date_groups = [
        available_dates[i:i + 7]
        for i in range(0, len(available_dates), 7)
    ]

    if not include_incomplete_group:
        date_groups = [
            group for group in date_groups
            if len(group) == 7
        ]

    saved_files = []

    # ---------------------------------------------------------
    # Plot each group
    # ---------------------------------------------------------
    for group_number, group_dates in enumerate(
        date_groups,
        start=1,
    ):
        group_df = plot_df[
            plot_df["_date"].isin(group_dates)
        ].copy()

        group_df = (
            group_df
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        if group_df.empty:
            continue

        # Continuous x-axis with no calendar gaps
        x = np.arange(len(group_df))

        actual = group_df["actual"].to_numpy()
        q10 = group_df["q10"].to_numpy()
        q50 = group_df["q50"].to_numpy()
        q90 = group_df["q90"].to_numpy()

        fig, ax = plt.subplots(figsize=(16, 6))

        ax.plot(
            x,
            actual,
            color="black",
            linewidth=2.0,
            label="Actual",
        )

        ax.plot(
            x,
            q10,
            color="tab:orange",
            linestyle="--",
            linewidth=1.3,
            label="q=0.1",
        )

        ax.plot(
            x,
            q50,
            color="tab:blue",
            linewidth=1.8,
            label="q=0.5 median",
        )

        ax.plot(
            x,
            q90,
            color="tab:green",
            linestyle="--",
            linewidth=1.3,
            label="q=0.9",
        )

        ax.fill_between(
            x,
            q10,
            q90,
            color="tab:blue",
            alpha=0.15,
            label="q=0.1 to q=0.9 interval",
        )

        # -----------------------------------------------------
        # Put one date label at the center of each available day
        # -----------------------------------------------------
        day_tick_positions = []
        day_tick_labels = []

        for available_date, day_df in group_df.groupby(
            "_date",
            sort=True,
        ):
            indices = day_df.index.to_numpy()

            # Tick in the center of the day's observations
            center_position = (
                indices[0] + indices[-1]
            ) / 2

            day_tick_positions.append(center_position)
            day_tick_labels.append(
                available_date.strftime("%Y-%m-%d")
            )

            # Add a vertical separator after each day
            if available_date != group_dates[-1]:
                ax.axvline(
                    indices[-1] + 0.5,
                    color="gray",
                    linestyle=":",
                    linewidth=0.8,
                    alpha=0.5,
                )

        ax.set_xticks(day_tick_positions)
        ax.set_xticklabels(
            day_tick_labels,
            rotation=35,
            ha="right",
        )

        first_date = group_dates[0]
        last_date = group_dates[-1]

        ax.set_title(
            f"PV Forecast: 7 Available Days\n"
            f"{first_date:%Y-%m-%d} to "
            f"{last_date:%Y-%m-%d}"
        )

        ax.set_xlabel(
            "Available days, missing calendar days removed"
        )
        ax.set_ylabel(f"{target_col} (original scale)")

        ax.set_xlim(0, len(group_df) - 1)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()

        file_name = (
            f"pv_forecast_group_{group_number:03d}_"
            f"{first_date:%Y-%m-%d}_to_"
            f"{last_date:%Y-%m-%d}.png"
        )

        file_path = save_dir / file_name

        fig.savefig(
            file_path,
            dpi=dpi,
            bbox_inches="tight",
        )

        plt.close(fig)

        saved_files.append(str(file_path))

    remaining_days = len(available_dates) % 7

    print(f"Target minimum: {target_min}")
    print(f"Target maximum: {target_max}")
    print(f"Total available days: {len(available_dates)}")
    print(f"Plots saved: {len(saved_files)}")

    if remaining_days and not include_incomplete_group:
        print(
            f"Skipped the final {remaining_days} available day(s) "
            "because the group did not contain 7 days."
        )

    print(f"Save directory:\n{save_dir.resolve()}")

    return saved_files





def evaluate_test_set(
    model,
    test_loader,
    test_df,
    criterion,
    device,
    time_col="timestamp",
):
    model.eval()

    test_loss_sum = 0.0
    test_samples = 0

    all_actual = []
    all_q10 = []
    all_q50 = []
    all_q90 = []

    with torch.no_grad():

        for batch in test_loader:
            historical_inputs = batch[
                "historical_inputs"
            ].to(device)

            future_weather_hourly = batch[
                "future_weather_hourly"
            ].to(device)

            future_query_features = batch[
                "future_query_features"
            ].to(device)

            future_target = batch[
                "future_target"
            ].to(device)

            # [batch, historical_days, rows_per_day, features]
            B, D, T, F = historical_inputs.shape

            # [batch, total_historical_steps, features]
            historical_inputs = historical_inputs.reshape(
                B,
                D * T,
                F,
            )

            predictions, _ = model(
                historical_inputs=historical_inputs,
                future_weather_hourly=future_weather_hourly,
                future_query_features=future_query_features,
            )

            batch_loss = criterion(
                predictions=predictions,
                target=future_target,
                daylight_mask=None,
            )

            current_batch_size = historical_inputs.size(0)

            test_loss_sum += (
                batch_loss.item() * current_batch_size
            )
            test_samples += current_batch_size

            predictions_cpu = predictions.detach().cpu()
            targets_cpu = future_target.detach().cpu()

            # Target:
            # [batch, future_steps, 1]
            # or [batch, future_steps]
            if targets_cpu.ndim == 3:
                targets_cpu = targets_cpu.squeeze(-1)

            # Predictions:
            # [batch, future_steps, 3]
            all_actual.append(
                targets_cpu.reshape(-1).numpy()
            )

            all_q10.append(
                predictions_cpu[..., 0].reshape(-1).numpy()
            )

            all_q50.append(
                predictions_cpu[..., 1].reshape(-1).numpy()
            )

            all_q90.append(
                predictions_cpu[..., 2].reshape(-1).numpy()
            )

    if test_samples == 0:
        raise ValueError("The test_loader produced no samples.")

    average_test_loss = test_loss_sum / test_samples

    # Combine all test batches
    actual = np.concatenate(all_actual)
    q10 = np.concatenate(all_q10)
    q50 = np.concatenate(all_q50)
    q90 = np.concatenate(all_q90)

    number_of_predictions = len(actual)

    # Check lengths
    lengths = {
        "actual": len(actual),
        "q10": len(q10),
        "q50": len(q50),
        "q90": len(q90),
    }

    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"Prediction lengths do not match: {lengths}"
        )

    # Remove invalid values before calculating metrics
    valid_mask = (
        np.isfinite(actual)
        & np.isfinite(q10)
        & np.isfinite(q50)
        & np.isfinite(q90)
    )

    invalid_count = int((~valid_mask).sum())

    actual_valid = actual[valid_mask]
    q10_valid = q10[valid_mask]
    q50_valid = q50[valid_mask]
    q90_valid = q90[valid_mask]

    if len(actual_valid) == 0:
        raise ValueError(
            "No valid prediction points remain after removing "
            "NaN and infinite values."
        )

    # ---------------------------------------------------------
    # Calculate metrics for every quantile
    # ---------------------------------------------------------
    metric_rows = []

    quantile_predictions = {
        "q10": q10_valid,
        "q50": q50_valid,
        "q90": q90_valid,
    }

    for quantile_name, predicted in quantile_predictions.items():
        mse = mean_squared_error(
            actual_valid,
            predicted,
        )

        rmse = np.sqrt(mse)

        mae = mean_absolute_error(
            actual_valid,
            predicted,
        )

        r2 = r2_score(
            actual_valid,
            predicted,
        )

        metric_rows.append({
            "quantile": quantile_name,
            "sample_size": len(actual_valid),
            "MSE": float(mse),
            "RMSE": float(rmse),
            "MAE": float(mae),
            "R2": float(r2),
        })

    test_metrics_df = pd.DataFrame(metric_rows)

    # ---------------------------------------------------------
    # Prepare timestamps
    # ---------------------------------------------------------
    if time_col not in test_df.columns:
        raise KeyError(
            f"Column '{time_col}' was not found in test_df."
        )

    sorted_test_df = (
        test_df
        .copy()
        .sort_values(time_col)
        .reset_index(drop=True)
    )

    sorted_test_df[time_col] = pd.to_datetime(
        sorted_test_df[time_col]
    )

    if number_of_predictions > len(sorted_test_df):
        raise ValueError(
            f"There are {number_of_predictions} predictions, "
            f"but test_df contains only "
            f"{len(sorted_test_df)} rows."
        )

    # Assumption: only initial historical rows/days are skipped
    prediction_timestamps = (
        sorted_test_df[time_col]
        .tail(number_of_predictions)
        .reset_index(drop=True)
    )

    results_df = pd.DataFrame({
        "timestamp": prediction_timestamps,
        "actual": actual,
        "q10": q10,
        "q50": q50,
        "q90": q90,
    })

    iso_calendar = (
        results_df["timestamp"]
        .dt.isocalendar()
    )

    results_df["iso_year"] = (
        iso_calendar["year"].astype(int)
    )

    results_df["iso_week"] = (
        iso_calendar["week"].astype(int)
    )

    # ---------------------------------------------------------
    # Print complete test evaluation
    # ---------------------------------------------------------
    # print("=" * 72)
    # print("TEST SET EVALUATION")
    # print("=" * 72)

    # print(f"Forecast samples       : {test_samples:,}")
    # print(f"Prediction points      : {number_of_predictions:,}")
    # print(f"Valid metric points    : {len(actual_valid):,}")
    # print(f"Invalid points removed : {invalid_count:,}")
    # print(f"Average quantile loss  : {average_test_loss:.6f}")

    # print("\nMetrics on normalized target scale:")
    # print(
    #     test_metrics_df.to_string(
    #         index=False,
    #         formatters={
    #             "MSE": "{:.6f}".format,
    #             "RMSE": "{:.6f}".format,
    #             "MAE": "{:.6f}".format,
    #             "R2": "{:.6f}".format,
    #         },
    #     )
    # )

    return (
        average_test_loss,
        results_df,
        test_metrics_df,
    )





















def run_final_test_evaluation(
    model,
    test_loader,
    test_df,
    criterion,
    device,
    normalization_info,
    save_dir,
    target_col="Active_Power",
    time_col="timestamp",
    dpi=150,
):
    """
    Run complete test evaluation, save metrics, and save plots.
    """

    # Create output directory
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Capture printed evaluation from evaluate_test_set()
    output_buffer = io.StringIO()

    with redirect_stdout(output_buffer):
        (
            average_test_loss,
            test_predictions_df,
            test_metrics_df,
        ) = evaluate_test_set(
            model=model,
            test_loader=test_loader,
            test_df=test_df,
            criterion=criterion,
            device=device,
            time_col=time_col,
        )

    evaluation_output = output_buffer.getvalue()

    # Also print evaluation in notebook
    # print(evaluation_output)

    # ---------------------------------------------------------
    # Retrieve target normalization information
    # ---------------------------------------------------------
    target_info = (
        normalization_info["features"]
        ["min_max"]
        [target_col]
    )

    target_min = float(target_info["min"])
    target_max = float(target_info["max"])

    # ---------------------------------------------------------
    # Save evaluation to a text file
    # ---------------------------------------------------------
    evaluation_file = save_dir / "test_evaluation.txt"

    with open(evaluation_file, "w", encoding="utf-8") as file:
        file.write("PV FORECAST TEST RESULTS\n")
        file.write("=" * 72 + "\n\n")

        file.write(f"Target column       : {target_col}\n")
        file.write(f"Training target min : {target_min:.6f}\n")
        file.write(f"Training target max : {target_max:.6f}\n\n")

        file.write(evaluation_output)

    # ---------------------------------------------------------
    # Save metrics as CSV
    # ---------------------------------------------------------
    metrics_file = save_dir / "test_metrics.csv"

    test_metrics_df.to_csv(
        metrics_file,
        index=False,
    )

    # ---------------------------------------------------------
    # Save all predictions as CSV
    # ---------------------------------------------------------
    predictions_file = save_dir / "test_predictions.csv"

    test_predictions_df.to_csv(
        predictions_file,
        index=False,
    )

    # ---------------------------------------------------------
    # Save denormalized plots
    # ---------------------------------------------------------
    plots_dir = save_dir / "plots"

    saved_plot_files = (
        plot_and_save_every_7_available_days(
            results_df=test_predictions_df,
            save_dir=plots_dir,
            normalization_info=normalization_info,
            target_col=target_col,
            dpi=dpi,

            # Never skip the final incomplete group
            include_incomplete_group=True,
        )
    )

    # ---------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------
    print("=" * 72)
    print("FILES SAVED")
    print("=" * 72)
    print(f"Evaluation : {evaluation_file}")
    print(f"Metrics    : {metrics_file}")
    print(f"Predictions: {predictions_file}")
    print(f"Plots      : {plots_dir}")
    print(f"Plot count : {len(saved_plot_files)}")

    return {
        "average_test_loss": average_test_loss,
        "predictions_df": test_predictions_df,
        "metrics_df": test_metrics_df,
        "plot_files": saved_plot_files,
        "evaluation_file": str(evaluation_file),
        "metrics_file": str(metrics_file),
        "predictions_file": str(predictions_file),
        "plots_dir": str(plots_dir),
    }
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class PVDailyForecastDataset(Dataset):
    """
    Create daily PV-forecasting samples.

    For a forecast day D:

        historical_inputs:
            Data from D-seq_len through D-1.

        future_weather_hourly:
            Hourly Open-Meteo weather for day D.

        future_query_features:
            Time and solar-geometry features for day D.

        future_target:
            Measured PV power for day D.

    If one of the required historical calendar days is missing, the forecast
    sample is skipped.

    Example with seq_len=1:
        historical_inputs       -> day D
        future weather/query/y  -> day D+1

    Example with seq_len=2:
        historical_inputs       -> days D-1 and D
        future weather/query/y  -> day D+1
    """

    def __init__(
        self,
        data_query_features,
        filtered_weather_data,
        historical_cols,
        future_query_cols,
        target_col,
        time_col="time",
        weather_time_col="time",
        weather_cols=None,
        seq_len=1,
        expected_historical_rows_per_day=None,
        expected_future_rows_per_day=None,
        expected_weather_rows_per_day=24,
    ):
        super().__init__()

        self.seq_len = int(seq_len)
        self.time_col = time_col
        self.weather_time_col = weather_time_col

        if self.seq_len < 1:
            raise ValueError("seq_len must be at least 1 day.")

        # Make copies to avoid changing the original DataFrames.
        query_df = data_query_features.copy()
        weather_df = filtered_weather_data.copy()

        # Convert time columns to pandas datetime.
        query_df[time_col] = pd.to_datetime(query_df[time_col])
        weather_df[weather_time_col] = pd.to_datetime(
            weather_df[weather_time_col]
        )

        # Sort before grouping.
        query_df = query_df.sort_values(time_col).reset_index(drop=True)
        weather_df = (
            weather_df
            .sort_values(weather_time_col)
            .reset_index(drop=True)
        )

        # Create normalized calendar-day columns.
        query_df["_date"] = query_df[time_col].dt.normalize()
        weather_df["_date"] = (
            weather_df[weather_time_col].dt.normalize()
        )

        self.historical_cols = list(historical_cols)
        self.future_query_cols = list(future_query_cols)

        if weather_cols is None:
            weather_cols = [
                col
                for col in weather_df.columns
                if col not in {weather_time_col, "_date"}
            ]

        self.weather_cols = list(weather_cols)

        if isinstance(target_col, str):
            self.target_cols = [target_col]
        else:
            self.target_cols = list(target_col)

        # Validate requested columns.
        required_query_cols = (
            self.historical_cols
            + self.future_query_cols
            + self.target_cols
        )

        missing_query_cols = [
            col
            for col in required_query_cols
            if col not in query_df.columns
        ]

        if missing_query_cols:
            raise KeyError(
                "Missing columns in data_query_features: "
                f"{missing_query_cols}"
            )

        missing_weather_cols = [
            col
            for col in self.weather_cols
            if col not in weather_df.columns
        ]

        if missing_weather_cols:
            raise KeyError(
                "Missing columns in filtered_weather_data: "
                f"{missing_weather_cols}"
            )

        # Store each day separately.
        self.query_by_day = {
            day: day_df.copy()
            for day, day_df in query_df.groupby("_date", sort=True)
        }

        self.weather_by_day = {
            day: day_df.copy()
            for day, day_df in weather_df.groupby("_date", sort=True)
        }

        query_days = set(self.query_by_day)
        weather_days = set(self.weather_by_day)

        # Forecast days must exist in both DataFrames.
        possible_forecast_days = sorted(query_days & weather_days)

        # If row counts are not provided, use the most common daily count.
        if expected_historical_rows_per_day is None:
            expected_historical_rows_per_day = self._most_common_day_length(
                self.query_by_day
            )

        if expected_future_rows_per_day is None:
            expected_future_rows_per_day = (
                expected_historical_rows_per_day
            )

        self.expected_historical_rows_per_day = (
            expected_historical_rows_per_day
        )
        self.expected_future_rows_per_day = (
            expected_future_rows_per_day
        )
        self.expected_weather_rows_per_day = (
            expected_weather_rows_per_day
        )

        self.samples = []
        self.skipped_days = []

        for forecast_day in possible_forecast_days:

            # Required historical days:
            # seq_len=1 -> forecast_day - 1 day
            # seq_len=2 -> forecast_day - 2 days and forecast_day - 1 day
            historical_days = [
                forecast_day - pd.Timedelta(days=offset)
                for offset in range(self.seq_len, 0, -1)
            ]

            # All historical calendar days must exist.
            if not all(day in query_days for day in historical_days):
                self.skipped_days.append(
                    {
                        "forecast_day": forecast_day,
                        "reason": "missing historical calendar day",
                    }
                )
                continue

            # Check historical daily row counts.
            valid_history = all(
                len(self.query_by_day[day])
                == self.expected_historical_rows_per_day
                for day in historical_days
            )

            if not valid_history:
                self.skipped_days.append(
                    {
                        "forecast_day": forecast_day,
                        "reason": "incomplete historical day",
                    }
                )
                continue

            forecast_query_df = self.query_by_day[forecast_day]
            forecast_weather_df = self.weather_by_day[forecast_day]

            # Check forecast-day query and target row count.
            if (
                len(forecast_query_df)
                != self.expected_future_rows_per_day
            ):
                self.skipped_days.append(
                    {
                        "forecast_day": forecast_day,
                        "reason": "incomplete future query/target day",
                    }
                )
                continue

            # Check hourly weather count.
            if (
                self.expected_weather_rows_per_day is not None
                and len(forecast_weather_df)
                != self.expected_weather_rows_per_day
            ):
                self.skipped_days.append(
                    {
                        "forecast_day": forecast_day,
                        "reason": "incomplete hourly weather day",
                    }
                )
                continue

            # Reject samples containing missing values.
            history_has_nan = any(
                self.query_by_day[day][self.historical_cols]
                .isna()
                .any()
                .any()
                for day in historical_days
            )

            future_query_has_nan = (
                forecast_query_df[self.future_query_cols]
                .isna()
                .any()
                .any()
            )

            target_has_nan = (
                forecast_query_df[self.target_cols]
                .isna()
                .any()
                .any()
            )

            weather_has_nan = (
                forecast_weather_df[self.weather_cols]
                .isna()
                .any()
                .any()
            )

            if (
                history_has_nan
                or future_query_has_nan
                or target_has_nan
                or weather_has_nan
            ):
                self.skipped_days.append(
                    {
                        "forecast_day": forecast_day,
                        "reason": "NaN values",
                    }
                )
                continue

            self.samples.append(
                {
                    "historical_days": historical_days,
                    "forecast_day": forecast_day,
                }
            )

        if not self.samples:
            raise ValueError(
                "No valid daily sequences were found. Check dates, "
                "daily row counts, timestamps, and missing values."
            )

    @staticmethod
    def _most_common_day_length(grouped_days):
        """Return the most common number of rows per calendar day."""
        lengths = [len(day_df) for day_df in grouped_days.values()]

        if not lengths:
            raise ValueError("The input DataFrame contains no daily data.")

        return pd.Series(lengths).mode().iloc[0]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        historical_days = sample["historical_days"]
        forecast_day = sample["forecast_day"]

        # Historical input contains seq_len complete calendar days.
        historical_inputs = np.stack(
            [
                self.query_by_day[day][self.historical_cols]
                .to_numpy(dtype=np.float32)
                for day in historical_days
            ],
            axis=0,
        )

        # Hourly Open-Meteo weather for the forecast day.
        future_weather_hourly = (
            self.weather_by_day[forecast_day][self.weather_cols]
            .to_numpy(dtype=np.float32)
        )

        # Time and solar-geometry features for the forecast day.
        future_query_features = (
            self.query_by_day[forecast_day][self.future_query_cols]
            .to_numpy(dtype=np.float32)
        )

        # Measured PV target for the forecast day.
        future_target = (
            self.query_by_day[forecast_day][self.target_cols]
            .to_numpy(dtype=np.float32)
        )

        # Remove the final dimension for one target column.
        if len(self.target_cols) == 1:
            future_target = future_target[:, 0]

        return {
            "historical_inputs": torch.from_numpy(
                historical_inputs
            ),
            "future_weather_hourly": torch.from_numpy(
                future_weather_hourly
            ),
            "future_query_features": torch.from_numpy(
                future_query_features
            ),
            "future_target": torch.from_numpy(
                future_target
            ),
            # Integer timestamp works with the default DataLoader collate.
            "forecast_day": torch.tensor(
                forecast_day.value,
                dtype=torch.int64,
            ),
        }
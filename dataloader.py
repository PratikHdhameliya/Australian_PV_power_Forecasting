from torch.utils.data import Dataset, DataLoader
import dataset
from sklearn.preprocessing import MinMaxScaler


def minmax_normalize(
    train_df,
    val_df,
    test_df,
    exclude_norm_cols=None
):
    """
    Fit MinMaxScaler on training data only.
    Apply the same scaler to train, validation, and test.

    Excluded, datetime, and non-numeric columns remain unchanged.
    """

    exclude_norm_cols = exclude_norm_cols or []

    # Select numeric columns from training data
    scale_cols = train_df.select_dtypes(include="number").columns.tolist()

    # Remove exclusions only when they exist
    scale_cols = [
        col for col in scale_cols
        if col not in exclude_norm_cols
    ]

    # Keep only columns available in all three datasets
    scale_cols = [
        col for col in scale_cols
        if col in val_df.columns and col in test_df.columns
    ]

    # Keep original data, index, column order, and excluded columns
    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    scaler = MinMaxScaler()

    if scale_cols:
        # Convert destination columns to float before assignment
        train_scaled[scale_cols] = train_scaled[scale_cols].astype("float64")
        val_scaled[scale_cols] = val_scaled[scale_cols].astype("float64")
        test_scaled[scale_cols] = test_scaled[scale_cols].astype("float64")

        # Fit only on training data
        scaler.fit(train_df[scale_cols])

        # Use the same fitted scaler for every split
        train_scaled[scale_cols] = scaler.transform(
            train_df[scale_cols]
        )

        val_scaled[scale_cols] = scaler.transform(
            val_df[scale_cols]
        )

        test_scaled[scale_cols] = scaler.transform(
            test_df[scale_cols]
        )

    # Original min/max values learned from training data
    min_max_dict = {
        col: {
            "min": float(data_min),
            "max": float(data_max)
        }
        for col, data_min, data_max in zip(
            scale_cols,
            scaler.data_min_,
            scaler.data_max_
        )
    } if scale_cols else {}

    return (
        train_scaled,
        val_scaled,
        test_scaled,
        scaler,
        min_max_dict
    )
    
    

def PVforecast_dataloader(
    weather_train,
    weather_val,
    weather_test,
    weather_exclude_norm_cols,
    features_train,
    features_val,
    features_test,
    feature_exclude_norm_cols,
    historical_cols,
    future_query_cols,
    weather_cols,
    batch_size,
    seq_len,
    target_col="Active_Power",
    train_shuffle=False,
    num_workers=2,
    expected_feature_rows_per_day=288,
    expected_weather_rows_per_day=24,
):
    """
    Creates train, validation, and test DataLoaders.

    Normalization:
    - Scalers are fitted only on training data.
    - The same fitted scalers are applied to validation and test.
    - Excluded columns remain unchanged.
    """

    # ---------------------------------------------------------
    # 1. Normalize weather data
    # ---------------------------------------------------------
    (
        weather_train_scaled,
        weather_val_scaled,
        weather_test_scaled,
        weather_scaler,
        weather_min_max_dict,
    ) = minmax_normalize(
        train_df=weather_train,
        val_df=weather_val,
        test_df=weather_test,
        exclude_norm_cols=weather_exclude_norm_cols,
    )

    # ---------------------------------------------------------
    # 2. Normalize PV/query feature data
    # ---------------------------------------------------------
    (
        features_train_scaled,
        features_val_scaled,
        features_test_scaled,
        features_scaler,
        features_min_max_dict,
    ) = minmax_normalize(
        train_df=features_train,
        val_df=features_val,
        test_df=features_test,
        exclude_norm_cols=feature_exclude_norm_cols,
    )

    # ---------------------------------------------------------
    # 3. Helper for dataset construction
    # ---------------------------------------------------------
    def create_dataset(feature_df, weather_df):
        return dataset.PVDailyForecastDataset(
            data_query_features=feature_df,
            filtered_weather_data=weather_df,
            historical_cols=historical_cols,
            future_query_cols=future_query_cols,
            target_col=target_col,
            time_col="timestamp",
            weather_time_col="time",
            weather_cols=weather_cols,
            seq_len=seq_len,

            # 288 rows means 5-minute data:
            # 24 * 60 / 5 = 288
            expected_historical_rows_per_day=(
                expected_feature_rows_per_day
            ),
            expected_future_rows_per_day=(
                expected_feature_rows_per_day
            ),

            # 24 rows means hourly weather data
            expected_weather_rows_per_day=(
                expected_weather_rows_per_day
            ),
        )

    # ---------------------------------------------------------
    # 4. Create datasets
    # ---------------------------------------------------------
    train_dataset = create_dataset(
        feature_df=features_train_scaled,
        weather_df=weather_train_scaled,
    )

    val_dataset = create_dataset(
        feature_df=features_val_scaled,
        weather_df=weather_val_scaled,
    )

    test_dataset = create_dataset(
        feature_df=features_test_scaled,
        weather_df=weather_test_scaled,
    )

    # ---------------------------------------------------------
    # 5. Create DataLoaders
    # ---------------------------------------------------------
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    # Keep normalization information together
    normalization_info = {
        "weather": {
            "scaler": weather_scaler,
            "min_max": weather_min_max_dict,
            "excluded_columns": weather_exclude_norm_cols,
        },
        "features": {
            "scaler": features_scaler,
            "min_max": features_min_max_dict,
            "excluded_columns": feature_exclude_norm_cols,
        },
    }

    return (
        train_loader,
        val_loader,
        test_loader,
        normalization_info,
    )
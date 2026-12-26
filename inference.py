# import pandas as pd
# import torch
# import loss
# import model as model_module
# from pathlib import Path
# from test_and_save import evaluate_test_set
# from functions import create_test_dataloader
# from functions import show_results




# # 1. Define base path and file paths
# BASE = Path.cwd()  # Or use Path(__file__).parent if running inside a .py script

# weights_path = BASE / "model" / "model.pt"
# weather_test_file_path = BASE / "data" / "weather_test.csv"
# features_test_file_path = BASE / "data" / "features_test.csv"

# # 2. Load the model checkpoint
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

# # 3. Load the test datasets
# weather_test_df = pd.read_csv(weather_test_file_path)
# features_test_df = pd.read_csv(features_test_file_path)


# # # 1. Load the saved checkpoint
# # path = r'C:\Users\prati\Desktop\Australian dataset\Australian PV data Forecsting app\model\model.pt'
# # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # checkpoint = torch.load(path, map_location=device, weights_only=False)

# # 2. Initialize the model using the exact hyperparameters stored in the file
# pv_model = model_module.DualEncoderPVTransformer(
#     historical_feature_count=checkpoint['historical_feature_count'],
#     future_weather_feature_count=checkpoint['future_weather_feature_count'],
#     future_query_feature_count=checkpoint['future_query_feature_count'],
#     d_model=checkpoint['d_model'],
#     n_heads=checkpoint['n_heads'],
#     historical_encoder_layers=checkpoint['historical_encoder_layers'],
#     weather_encoder_layers=checkpoint['weather_encoder_layers'],
#     decoder_layers=checkpoint['decoder_layers'],
#     feedforward_dim=checkpoint['feedforward_dim'],
#     dropout=checkpoint['dropout'],
#     quantiles=checkpoint['quantiles'],
#     enforce_non_negative=True,
# )

# # 3. Load the trained weights and move model to your device
# pv_model.load_state_dict(checkpoint['model_state_dict'])
# pv_model.to(device)
# pv_model.eval()  # Set to evaluation mode for inference




# weather_exclude_norm_cols = [
#     "time",
#     "_date"
# ]


# feature_exclude_norm_cols = [
#     "timestamp",
#     "_date",
#     'solar_elevation_normalized'
#     'daylight_mask',
    
#     'hour_sin',
#     'hour_cos',
#     'day_of_year_sin',
#     'day_of_year_cos',
#     'solar_azimuth_sin',
#     'solar_azimuth_cos',
    
#     'hour_of_day',
#     'day_of_year',        
#     'Solar_elevation_deg',
#     'solar_azimuth',
# ]


# historical_cols = [
#     # Historical measured PV
#     'Active_Power',
    
#     'Current_Phase_Average_Mean', 'Wind_Speed',
#     'Weather_Temperature_Celsius', 'Global_Horizontal_Radiation',
#     'Wind_Direction', 'Weather_Daily_Rainfall', 'Max_Wind_Speed',
#     'Air_Pressure', 'Pyranometer_1', 'Temperature_Probe_1',
#     'Temperature_Probe_2', 
# ]

# future_query_cols = [
#     # Time features for day D+1
#     'hour_sin',
#     'hour_cos',
#     'day_of_year_sin',
#     'day_of_year_cos',

#     # Solar geometry for day D+1
#     'solar_azimuth_sin',
#     'solar_azimuth_cos',
#     'solar_elevation_normalized',
#     'daylight_mask',
# ]
# weather_cols = [
#     # Open-Meteo hourly forecast for day D+1
#     'temperature_2m (°C)', 
#     # 'shortwave_radiation (W/m²)',
#     'wind_speed_10m (km/h)', 
#     'wind_direction_10m (°)',
#     'cloud_cover (%)', 
#     # 'cloud_cover_low (%)', 
#     # 'cloud_cover_mid (%)', 
#     # 'cloud_cover_high (%)',
#     # 'relative_humidity_2m (%)',
#     # 'surface_pressure (hPa)',
#     # 'precipitation (mm)', 
#     'shortwave_radiation_instant (W/m²)',
#     'direct_radiation_instant (W/m²)', 
#     'diffuse_radiation_instant (W/m²)',
#     # 'global_tilted_irradiance_instant (W/m²)',
#     # 'direct_normal_irradiance_instant (W/m²)'
# ]





# test_loader = create_test_dataloader(
#     weather_test=weather_test_df,
#     features_test=features_test_df,
#     normalization_info=checkpoint["normalization_info"],
#     historical_cols=historical_cols,
#     future_query_cols=future_query_cols,
#     weather_cols=weather_cols,
#     batch_size=32,
#     seq_len=1,
#     target_col=checkpoint["target_col"],
# )



# criterion = loss.QuantileLoss(
#         quantiles=(0.1, 0.5, 0.9)
#     )

# (average_test_loss,
# results_df,
# test_metrics_df,
# ) = evaluate_test_set(
#     pv_model,
#     test_loader,
#     features_test_df,
#     criterion,
#     device,
#     time_col="timestamp",
# )


# show_results(results_df)









from pathlib import Path
import pandas as pd
import torch
import loss
import model as model_module
from test_and_save import evaluate_test_set
from functions import create_test_dataloader

BASE = Path(__file__).parent

historical_cols = [
    "Active_Power", "Current_Phase_Average_Mean", "Wind_Speed",
    "Weather_Temperature_Celsius", "Global_Horizontal_Radiation",
    "Wind_Direction", "Weather_Daily_Rainfall", "Max_Wind_Speed",
    "Air_Pressure", "Pyranometer_1", "Temperature_Probe_1",
    "Temperature_Probe_2",
]

future_query_cols = [
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
    "solar_azimuth_sin", "solar_azimuth_cos",
    "solar_elevation_normalized", "daylight_mask",
]

weather_cols = [
    "temperature_2m (°C)", "wind_speed_10m (km/h)",
    "wind_direction_10m (°)", "cloud_cover (%)",
    "shortwave_radiation_instant (W/m²)",
    "direct_radiation_instant (W/m²)",
    "diffuse_radiation_instant (W/m²)",
]

MODEL_KEYS = [
    "historical_feature_count", "future_weather_feature_count",
    "future_query_feature_count", "d_model", "n_heads",
    "historical_encoder_layers", "weather_encoder_layers",
    "decoder_layers", "feedforward_dim", "dropout", "quantiles",
]

def run_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(BASE / "model" / "model.pt",
                            map_location=device, weights_only=False)

    pv_model = model_module.DualEncoderPVTransformer(
        **{k: checkpoint[k] for k in MODEL_KEYS},
        enforce_non_negative=True,
    )
    pv_model.load_state_dict(checkpoint["model_state_dict"])
    pv_model.to(device).eval()

    weather_df = pd.read_csv(BASE / "data" / "weather_test.csv")
    features_df = pd.read_csv(BASE / "data" / "features_test.csv")

    test_loader = create_test_dataloader(
        weather_test=weather_df,
        features_test=features_df,
        normalization_info=checkpoint["normalization_info"],
        historical_cols=historical_cols,
        future_query_cols=future_query_cols,
        weather_cols=weather_cols,
        batch_size=32,
        seq_len=1,
        target_col=checkpoint["target_col"],
    )

    _, results_df, _ = evaluate_test_set(
        pv_model, test_loader, features_df,
        loss.QuantileLoss(quantiles=(0.1, 0.5, 0.9)),
        device, time_col="timestamp",
    )
    return results_df
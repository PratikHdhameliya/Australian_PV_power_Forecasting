import math
import torch
import torch.nn as nn
# import torch.nn.functional as F
import torch.nn.functional as functional


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        """
        x: [batch, sequence_length, d_model]
        """
        return x + self.pe[:, :x.size(1)]


class GatedResidualNetwork(nn.Module):
    """
    Lightweight gated residual block inspired by the TFT architecture.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

        self.gate = nn.Linear(output_dim, output_dim)
        self.skip = (
            nn.Linear(input_dim, output_dim)
            if input_dim != output_dim
            else nn.Identity()
        )

        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        residual = self.skip(x)

        hidden = functional.gelu(self.fc1(x))
        hidden = self.dropout(self.fc2(hidden))

        gate = torch.sigmoid(self.gate(hidden))
        output = gate * hidden + (1.0 - gate) * residual

        return self.norm(output)


class DualEncoderPVTransformer(nn.Module):
    """
    Day-ahead PV forecasting model.

    Inputs
    ------
    historical_inputs:
        [batch, 288, historical_feature_count]

        Contains:
        - measured PV for day d
        - measured weather for day d
        - historical time features

    future_weather_hourly:
        [batch, 24, future_weather_feature_count]

        Contains:
        - weather forecasts for day d+1

    future_query_features:
        [batch, 288, future_query_feature_count]

        Contains:
        - time features
        - solar position
        - clear-sky irradiance
        - optional interpolated forecast weather

    Output
    ------
    If quantiles=(0.1, 0.5, 0.9):
        [batch, 288, 3]

    Otherwise:
        [batch, 288, 1]
    """

    def __init__(
        self,
        historical_feature_count,
        future_weather_feature_count,
        future_query_feature_count,
        d_model=128,
        n_heads=8,
        historical_encoder_layers=3,
        weather_encoder_layers=2,
        decoder_layers=2,
        feedforward_dim=256,
        dropout=0.1,
        quantiles=(0.1, 0.5, 0.9),
        enforce_non_negative=True
    ):
        super().__init__()

        self.quantiles = quantiles
        self.enforce_non_negative = enforce_non_negative

        # Input projections
        self.historical_projection = GatedResidualNetwork(
            input_dim=historical_feature_count,
            hidden_dim=feedforward_dim,
            output_dim=d_model,
            dropout=dropout
        )

        self.weather_projection = GatedResidualNetwork(
            input_dim=future_weather_feature_count,
            hidden_dim=feedforward_dim,
            output_dim=d_model,
            dropout=dropout
        )

        self.query_projection = GatedResidualNetwork(
            input_dim=future_query_feature_count,
            hidden_dim=feedforward_dim,
            output_dim=d_model,
            dropout=dropout
        )

        # Separate positional encodings because the streams have
        # different temporal resolutions.
        self.historical_position = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=288
        )

        self.weather_position = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=24
        )

        self.query_position = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=288
        )

        historical_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.historical_encoder = nn.TransformerEncoder(
            historical_layer,
            num_layers=historical_encoder_layers,
            enable_nested_tensor=False,
        )

        weather_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.weather_encoder = nn.TransformerEncoder(
            weather_layer,
            num_layers=weather_encoder_layers,
            enable_nested_tensor=False
        )

        # Future five-minute queries first attend to the hourly
        # weather-forecast representation.
        self.weather_cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.weather_attention_norm = nn.LayerNorm(d_model)

        # Then the future representation attends to historical
        # measured PV and weather.
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.historical_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=decoder_layers
        )

        self.fusion = GatedResidualNetwork(
            input_dim=2 * d_model,
            hidden_dim=feedforward_dim,
            output_dim=d_model,
            dropout=dropout
        )

        output_count = len(quantiles) if quantiles else 1

        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_count)
        )

    def forward(
        self,
        historical_inputs,
        future_weather_hourly,
        future_query_features,
        historical_padding_mask=None,
        weather_padding_mask=None
    ):
        # Historical stream: [B, 288, F_hist] -> [B, 288, D]
        historical_embedding = self.historical_projection(
            historical_inputs
        )
        historical_embedding = self.historical_position(
            historical_embedding
        )

        historical_memory = self.historical_encoder(
            historical_embedding,
            src_key_padding_mask=historical_padding_mask
        )

        # Hourly future weather: [B, 24, F_weather] -> [B, 24, D]
        weather_embedding = self.weather_projection(
            future_weather_hourly
        )
        weather_embedding = self.weather_position(
            weather_embedding
        )

        weather_memory = self.weather_encoder(
            weather_embedding,
            src_key_padding_mask=weather_padding_mask
        )

        # Five-minute future queries: [B, 288, F_query] -> [B, 288, D]
        future_queries = self.query_projection(
            future_query_features
        )
        future_queries = self.query_position(future_queries)

        # Each five-minute query selects relevant information from
        # the 24 hourly forecast-weather embeddings.
        weather_context, weather_attention_weights = (
            self.weather_cross_attention(
                query=future_queries,
                key=weather_memory,
                value=weather_memory,
                key_padding_mask=weather_padding_mask,
                need_weights=True,
                average_attn_weights=False
            )
        )

        weather_conditioned_queries = self.weather_attention_norm(
            future_queries + weather_context
        )

        # Future queries then attend to the previous day's measured
        # PV and measured weather sequence.
        decoded = self.historical_decoder(
            tgt=weather_conditioned_queries,
            memory=historical_memory,
            memory_key_padding_mask=historical_padding_mask
        )

        # Preserve both the historical response and future-weather context.
        fused = torch.cat(
            [decoded, weather_conditioned_queries],
            dim=-1
        )
        fused = self.fusion(fused)

        predictions = self.output_head(fused)

        if self.enforce_non_negative:
            predictions = functional.softplus(predictions)

        return predictions, weather_attention_weights
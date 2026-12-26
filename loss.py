import torch.nn as nn
import torch 


class QuantileLoss(nn.Module):
    def __init__(self, quantiles=(0.1, 0.5, 0.9)):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, predictions, target, daylight_mask=None):
        """
        predictions: [batch, 288, number_of_quantiles]
        target:      [batch, 288] or [batch, 288, 1]
        daylight_mask: optional [batch, 288]
        """

        if target.ndim == 2:
            target = target.unsqueeze(-1)

        losses = []

        for index, quantile in enumerate(self.quantiles):
            error = target[..., 0] - predictions[..., index]

            quantile_loss = torch.maximum(
                quantile * error,
                (quantile - 1.0) * error
            )

            losses.append(quantile_loss)

        loss = torch.stack(losses, dim=-1).mean(dim=-1)

        if daylight_mask is not None:
            loss = (
                loss * daylight_mask
            ).sum() / daylight_mask.sum().clamp_min(1.0)

        return loss.mean()
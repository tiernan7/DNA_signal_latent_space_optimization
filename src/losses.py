import torch
import torch.nn.functional as F


def pairwise_difference_loss(
    prediction,
    target,
    beta=0.05,
    min_target_gap=0.03,
):
    # Prevent accidental [B, 1] versus [B] broadcasting
    prediction = prediction.reshape(-1)
    target = target.reshape(-1)

    batch_size = target.shape[0]

    # Every unique pair i < j
    i, j = torch.triu_indices(
        batch_size,
        batch_size,
        offset=1,
        device=target.device,
    )

    true_difference = target[i] - target[j]
    predicted_difference = prediction[i] - prediction[j]

    # Ignore pairs whose target values are nearly indistinguishable
    keep = true_difference.abs() >= min_target_gap

    if not keep.any():
        # Zero that remains connected to the computation graph
        return prediction.sum() * 0.0

    return F.smooth_l1_loss(
        predicted_difference[keep],
        true_difference[keep],
        beta=beta,
    )
import torch
import copy
from dataclasses import dataclass

@dataclass
class ExperimentConfig:
    latent_dim: int
    seed: int = 42

    learning_rate: float = 1e-4
    batch_size: int = 32
    lambda_pair: float = 1.0
    max_epochs: int = int(1e4)
    stop_tolerance: float = 1e-3
    stop_patience: int = 10
    num_tasks: int = 1   # Number of scalar prediction tasks



def train_epoch(model, train_loader, optimizer, device, reconstruction_loss, prediction_loss, LAMBDA_PAIR):
    model.train()

    epoch_losses = []
    recon_epoch_losses = []
    pred_epoch_losses = []
    total_samples = 0
    for seq, oh, pairs in train_loader:
        oh = oh.to(device)
        pairs = pairs.to(device)

        optimizer.zero_grad()

        recon, pred = model(oh)

        target_bases = oh.argmax(dim=-1)

        recon_loss = reconstruction_loss(
            recon.transpose(1, 2),
            target_bases
        )
        diag = pairs.diagonal(dim1=-2, dim2=-1)
        unpaired = diag.mean(dim=-1)
        pred_loss = prediction_loss(pred, unpaired.unsqueeze(-1))

        loss = recon_loss + LAMBDA_PAIR * pred_loss


        loss.backward()
        optimizer.step()
        total_samples += oh.shape[0]

        epoch_losses.append(loss.item() * oh.shape[0])
        recon_epoch_losses.append(recon_loss.item() * oh.shape[0])
        pred_epoch_losses.append(pred_loss.item() * oh.shape[0])
    metrics = {
        "loss": sum(epoch_losses) / total_samples,
        "recon_loss": sum(recon_epoch_losses) / total_samples,
        "pred_loss": sum(pred_epoch_losses) / total_samples
    }
    return metrics

def validate_epoch(model, val_loader, device, reconstruction_loss, prediction_loss, LAMBDA_PAIR):
    model.eval()
    val_epoch_losses = []
    recon_val_epoch_losses = []
    pred_val_epoch_losses = []
    total_samples = 0
    with torch.no_grad():
        for seq, oh, pairs in val_loader:
            oh = oh.to(device)
            pairs = pairs.to(device)

            recon, pred = model(oh)

            target_bases = oh.argmax(dim=-1)

            recon_loss = reconstruction_loss(
                recon.transpose(1, 2),
                target_bases
            )
            diag = pairs.diagonal(dim1=-2, dim2=-1)
            unpaired = diag.mean(dim=-1)
            pred_loss = prediction_loss(pred, unpaired.unsqueeze(-1))

            loss = (recon_loss + LAMBDA_PAIR * pred_loss)
            total_samples += oh.shape[0]

            val_epoch_losses.append(loss.item()  * oh.shape[0])
            recon_val_epoch_losses.append(recon_loss.item() * oh.shape[0])
            pred_val_epoch_losses.append(pred_loss.item() * oh.shape[0])

    metrics = {
        "loss": sum(val_epoch_losses) / total_samples,
        "recon_loss": sum(recon_val_epoch_losses) / total_samples,
        "pred_loss": sum(pred_val_epoch_losses) / total_samples
    }
    return metrics

def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    reconstruction_loss,
    prediction_loss,
    model_config: ExperimentConfig
):
    metrics = {
        "train": {
            "loss": [],
            "recon_loss": [],
            "pred_loss": []
        },
        "val": {
            "loss": [],
            "recon_loss": [],
            "pred_loss": []
        }
    }

    best_eval = None
    best_state = None
    stop_iterations = 0

    for epoch in range(model_config.max_epochs):

        train_metrics = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            reconstruction_loss=reconstruction_loss,
            prediction_loss=prediction_loss,
            LAMBDA_PAIR=model_config.lambda_pair
        )

        val_metrics = validate_epoch(
            model=model,
            val_loader=val_loader,
            device=device,
            reconstruction_loss=reconstruction_loss,
            prediction_loss=prediction_loss,
            LAMBDA_PAIR=model_config.lambda_pair
        )

        # Record current epoch
        for key in train_metrics:
            metrics["train"][key].append(train_metrics[key])

        for key in val_metrics:
            metrics["val"][key].append(val_metrics[key])

        current_eval = val_metrics["loss"]

        # Save best model in memory
        if best_eval is None or current_eval - best_eval > model_config.stop_tolerance:
            best_eval = current_eval
            best_state = copy.deepcopy(model.state_dict())
            stop_iterations = 0


        # Stop if validation has degraded sufficiently from the best
        elif current_eval > best_eval + model_config.epsilon_stop and stop_iterations >= model_config.stop_patience:
            model.load_state_dict(best_state)

            true_epochs = epoch + 1

            print(
                f"Early stopping at epoch {true_epochs}. "
                f"Best validation loss: {best_eval:.4f}"
            )

            return model, metrics, true_epochs

        else:

            stop_iterations += 1

        if (epoch + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{model_config.max_epochs}, "
                f"Train Loss: {train_metrics['loss']:.4f}, "
                f"Validation Loss: {val_metrics['loss']:.4f}"
            )

    # Reached max epochs: restore best model before returning
    model.load_state_dict(best_state)

    true_epochs = model_config.max_epochs

    print(
        f"Training completed. "
        f"Best validation loss: {best_eval:.4f}"
    )

    return model, metrics, true_epochs
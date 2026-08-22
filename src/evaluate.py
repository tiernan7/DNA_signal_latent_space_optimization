from matplotlib import pyplot as plt
import torch
import numpy as np
from src.utils import hamming_distance
from src.data import reconstruct_sequence

def visualize_training(results):

    model, metrics, true_epochs = results
    train_losses = metrics["train"]["loss"]
    recon_train_losses = metrics["train"]["recon_loss"]
    pred_train_losses = metrics["train"]["pred_loss"]
    val_losses = metrics["val"]["loss"]
    recon_val_losses = metrics["val"]["recon_loss"]
    pred_val_losses = metrics["val"]["pred_loss"]

    epochs = np.arange(1, true_epochs + 1)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    colors = ["Blue", "Orange"]

    ax[0].plot(epochs, recon_train_losses, color = colors[0])
    ax[0].plot(epochs, recon_val_losses, color = colors[1])
    ax[1].plot(epochs, pred_train_losses, color = colors[0])
    ax[1].plot(epochs, pred_val_losses, color = colors[1])
    ax[2].plot(epochs, train_losses, color = colors[0])
    ax[2].plot(epochs, val_losses, color = colors[1])
    for a in ax:
        a.set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].set_title("Reconstruction Loss")
    ax[1].set_title("Prediction Loss")
    ax[2].set_title("Total Loss")
    ax[0].legend(["Training", "Validation"])
    plt.show()



def test_model(model, test_loader, device, reconstruction_loss, prediction_loss, config):
    pred_binding = []
    true_binding = []
    hamming_distances = []

    LAMBDA_PAIR = config.lambda_pair
    model.eval()
    with torch.no_grad():
        for seq, oh, pairs in test_loader:
            print("-" * 50)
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



            for s, o, sp, t, r, pr in zip(seq, oh, unpaired, target_bases, recon, pred):
                r = r.argmax(dim=-1).detach().cpu()
                pr = pr.item()
                pred_binding.append(pr)
                true_binding.append(sp)
                reconstructed_seq = reconstruct_sequence(r.detach().cpu().numpy())
                hamming_distances.append(hamming_distance(s, reconstructed_seq))
            
                print(f"Original Sequence: {s}")
                print(f"Reconstructed Sequence: {reconstructed_seq}")

                print(f"True Fraction Unpaired Bases: {sp.item()}")
                print(f"Predicted Fraction Unpaired Bases: {pr}")
                print()
            print(f"Reconstruction Loss: {recon_loss:.4f}")
            print(f"Prediction Loss: {pred_loss:.4f}")
            print(f"Test Loss: {recon_loss + LAMBDA_PAIR * pred_loss:.4f}")
            print("-" * 50)


        metrics = {
            "pred_binding": pred_binding,
            "true_binding": true_binding,
            "hamming_distances": hamming_distances
        }
        return metrics

def visualize_testing(metrics):
    pred_binding = metrics["pred_binding"]
    true_binding = metrics["true_binding"]
    hamming_distances = metrics["hamming_distances"]

    fig, ax = plt.subplots(1, 2, figsize=(15, 5), sharey=True)

    ax[0].hist(pred_binding, bins=20, color='blue', alpha=0.5, label='Predicted')
    ax[0].hist(true_binding, bins=20, color='red', alpha=0.5, label='True')
    ax[0].set_title("Distribution of Total Self-Pairs")
    ax[0].set_xlabel("Fraction Unpaired Bases")
    ax[0].set_ylabel("Frequency")
    ax[0].set_xlim([0, 1.01])
    ax[0].legend()

    ax[1].hist(hamming_distances, bins=20, color='green', alpha=0.5, label='Hamming Distance')
    ax[1].set_title("Distribution of Hamming Distances")
    ax[1].set_xlabel("Hamming Distance")
    ax[1].set_ylabel("Frequency")
    ax[1].set_xlim([0, 21])
    ax[1].legend()
    plt.show()
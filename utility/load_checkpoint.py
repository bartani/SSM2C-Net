import torch

def load_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    device
):

    checkpoint = torch.load(
        path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    epoch = checkpoint["epoch"]

    print(
        f"Loaded checkpoint from epoch {epoch}"
    )

    return model, optimizer, scaler, epoch
import torch


# ============================================================
# 9. Checkpoint function
# ============================================================

def save_checkpoint(
    epoch,
    model,
    optimizer,
    scaler,
    path
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scaler_state_dict":
            scaler.state_dict()
    }

    torch.save(
        checkpoint,
        path
    )
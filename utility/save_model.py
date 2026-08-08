from ckp import save_checkpoint

def save_models(model, opt, path):
    save_checkpoint(model, opt, path)
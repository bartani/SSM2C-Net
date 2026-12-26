from models.anatomyencoder import AnatomyEncoder
from models.decoder import Decoder
from models.modalityencoder import ModalityEncoder
import torch.optim as optim


def init_dis(DEVICE, LEARNING_RATE):
    Enc_a = AnatomyEncoder().to(DEVICE)
    Enc_m = ModalityEncoder().to(DEVICE)
    dec = Decoder().to(DEVICE)

    opt = optim.Adam(
        list(Enc_a.parameters())
        +list(Enc_m.parameters())
        +list(dec.parameters()),
        lr=LEARNING_RATE,
        betas=(0.5, 0.999),
    )
    return Enc_a, Enc_m, dec, opt
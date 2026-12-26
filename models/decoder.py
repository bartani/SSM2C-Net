import torch.nn as nn
from block import Up
from film import FiLM

class Decoder(nn.Module):
    def __init__(self, out_chanale=1, base_ch=32, latent_dim=512, n_down=4):
        super().__init__()
        in_ch = base_ch * (2 ** n_down) #512
        out_ch = in_ch//2
        self.up1 = Up(in_ch, out_ch)
        self.film_1= FiLM(latent_dim, out_ch)

        in_ch=out_ch; out_ch=in_ch//2
        self.up2 = Up(in_ch, out_ch)
        self.film_2= FiLM(latent_dim, out_ch)

        in_ch=out_ch; out_ch=in_ch//2
        self.up3 = Up(in_ch, out_ch)
        self.film_3= FiLM(latent_dim, out_ch)

        in_ch=out_ch; out_ch=in_ch//2
        self.up4 = Up(in_ch, out_ch)
        self.film_4= FiLM(latent_dim, out_ch)
        
        self.final_conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_chanale, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, bottleneck, z):
        x = self.up1(bottleneck); x = self.film_1(x, z) 
        x = self.up2(x); x = self.film_2(x, z)
        x = self.up3(x); x = self.film_3(x, z)
        x = self.up4(x); x = self.film_4(x, z)

        return self.final_conv(x)

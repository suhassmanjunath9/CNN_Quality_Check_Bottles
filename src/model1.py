import torch
import torch.nn as nn

class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()


        # The encoder

        self.encoder= nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                padding=1,
                stride=2,
                kernel_size=3
            ),
            nn.ReLU()
            ,
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                padding=1,
                stride=2,
                kernel_size=3
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                stride=2,
                padding=1,
                kernel_size=3
            ),
            nn.ReLU()
        )
        # The decoder
        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                in_channels=64,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                in_channels=32,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                in_channels=16,
                out_channels=3,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),

            nn.Sigmoid()
        )

    def forward(self, x):

        encoded = self.encoder(x)

        decoded = self.decoder(encoded)

        return decoded
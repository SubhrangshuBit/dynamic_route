import torch
from monai.networks.nets import SwinUNETR
from omegaconf import OmegaConf

class SwinUNETRBase(torch.nn.Module):
    def __init__(self,
                cfg: OmegaConf,
                ) -> None:
        super().__init__()
        self.swinunetr = SwinUNETR(
                    in_channels=len(cfg.modal),
                    img_size=(cfg.img_size, cfg.img_size, cfg.img_size),
                    **cfg.params
                )
        if cfg.ckpt_path:
            print(f"Loading SwinUNETR weights from {cfg.ckpt_path}")
            self.swinunetr.load_from(torch.load(cfg.ckpt_path, map_location='cpu'))

        dummy_input = torch.randn(1, 1, cfg.img_size, cfg.img_size, cfg.img_size)
        feats = self.forward(dummy_input)
        self.in_features = list(torch.squeeze(feats).size())
        self.modal = cfg.modal

    def forward(self, x_in, mask=None, features_only=True):
        ic(x_in.size(), x_in.min(), x_in.max(), torch.isnan(x_in).any())
        if len(x_in.size()) > 5:
            x_in = x_in.squeeze(2)
        hidden_states_out = self.swinunetr.swinViT(x_in, normalize=self.swinunetr.normalize)
        ic(h.size() for h in hidden_states_out)
        enc0 = self.swinunetr.encoder1(x_in)
        enc1 = self.swinunetr.encoder2(hidden_states_out[0])
        enc2 = self.swinunetr.encoder3(hidden_states_out[1])
        enc3 = self.swinunetr.encoder4(hidden_states_out[2])
        dec4 = self.swinunetr.encoder10(hidden_states_out[4])
        ic(enc0.size(), enc1.size(), enc2.size(), enc3.size(), dec4.size())
        ic(dec4.min(), dec4.max(), torch.isnan(dec4).any())
        return dec4

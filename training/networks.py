"""
Phase 4: CNN network jo board ko "image" ki tarah dekhta hai.
MLP har cell ko alag number samajhta hai, lekin CNN aas paas ke cells ka
pattern (jaise 1-2-1) seedha pehchan sakta hai - bilkul Minesweeper ke rules jaisa.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def encode_board(obs):
    """
    (batch, rows, cols) observation ko 11 channels mein badlo:
      channel 0     : band cell
      channel 1..9  : khula number 0..8 (one-hot)
      channel 10    : board ke andar (1) - border pehchanne ke liye
    """
    unknown = (obs < 0).float()
    numbers = torch.round(obs.clamp(min=0) * 8).long()
    one_hot = nn.functional.one_hot(numbers, 9).permute(0, 3, 1, 2).float()
    one_hot = one_hot * (1 - unknown).unsqueeze(1)
    inside = torch.ones_like(unknown)
    return torch.cat([unknown.unsqueeze(1), one_hot, inside.unsqueeze(1)], dim=1)


class MinesweeperCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, channels=32, layers=3):
        rows, cols = observation_space.shape
        super().__init__(observation_space, features_dim=channels * rows * cols)
        blocks, in_ch = [], 11
        for _ in range(layers):
            blocks += [nn.Conv2d(in_ch, channels, kernel_size=3, padding=1), nn.ReLU()]
            in_ch = channels
        self.cnn = nn.Sequential(*blocks, nn.Flatten())

    def forward(self, obs):
        return self.cnn(encode_board(obs))


class MineProbabilityNet(nn.Module):
    """
    Phase 4 (Deep Learning): har cell ke liye "mine hone ka chance" predict karta hai.
    Input : observation (batch, rows, cols)
    Output: logits (batch, rows, cols)  ->  sigmoid lagane par 0..1 probability
    Sirf convolution layers hain, is liye ye kisi bhi board size par chal sakta hai.
    """

    def __init__(self, channels=64, layers=6, use_density=False):
        super().__init__()
        # use_density=True: ek extra channel jo batata hai ke band cells mein mines kitni ghani hain
        # (mines / band cells). Is se ek hi model 9x9, 16x16 aur 16x30 sab par sahi andaza lagata hai.
        self.use_density = use_density
        blocks, in_ch = [], 12 if use_density else 11
        for _ in range(layers):
            blocks += [nn.Conv2d(in_ch, channels, kernel_size=3, padding=1), nn.ReLU()]
            in_ch = channels
        blocks.append(nn.Conv2d(channels, 1, kernel_size=1))
        self.net = nn.Sequential(*blocks)

    def forward(self, obs, density=None):
        x = encode_board(obs)
        if self.use_density:
            d = torch.as_tensor(density, dtype=x.dtype).reshape(-1, 1, 1, 1)
            x = torch.cat([x, d.expand(-1, 1, x.shape[2], x.shape[3])], dim=1)
        return self.net(x).squeeze(1)


def load_mine_model(path):
    """Purana (11 channel) aur naya (density wala) dono model files load karta hai."""
    data = torch.load(path)
    if "state_dict" in data:
        model = MineProbabilityNet(use_density=data["use_density"])
        model.load_state_dict(data["state_dict"])
    else:
        model = MineProbabilityNet()
        model.load_state_dict(data)
    model.eval()
    return model

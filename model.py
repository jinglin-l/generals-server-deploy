import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD_CHANNELS = 5           # terrain, ownership, troops, fog, discovered
H = W = 32
BOARD_FLAT = BOARD_CHANNELS * H * W   # 5120
SCALAR_SIZE = 1 + 16                  # turn + 8 tiles + 8 troops
INPUT_SIZE = BOARD_FLAT + SCALAR_SIZE # 5137
ACTION_CHANNELS = 8                   # 4 directions * 2 split
NUM_CLASSES = ACTION_CHANNELS * H * W # 8192


class FeedForwardNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(in_features=5137, out_features=8000)
        self.fc2 = nn.Linear(in_features=8000, out_features=5137)
        self.fc3 = nn.Linear(in_features=5137, out_features=5137)
        self.fc4 = nn.Linear(in_features=5137, out_features=5137)
        self.fc5 = nn.Linear(in_features=5137, out_features=8192)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        r = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + r)


class ConvResNet(nn.Module):
    """
    AlphaZero-style policy net for generals.io.

    Input  (B, 5137) — same flat layout the dataset already produces.
    Output (B, 8192) — logits over (action_channel, row, col), matching
                       class_index = channel * 1024 + row * 32 + col.
    """

    def __init__(self, hidden=128, num_blocks=10):
        super().__init__()
        in_channels = BOARD_CHANNELS + SCALAR_SIZE  # scalars tiled as constant channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(num_blocks)])
        self.policy_head = nn.Conv2d(hidden, ACTION_CHANNELS, 1)

    def forward(self, x):
        B = x.shape[0]
        board = x[:, :BOARD_FLAT].view(B, BOARD_CHANNELS, H, W)
        scalars = x[:, BOARD_FLAT:].view(B, SCALAR_SIZE, 1, 1).expand(-1, -1, H, W)
        x = torch.cat([board, scalars], dim=1)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.policy_head(x)
        return x.reshape(B, NUM_CLASSES)

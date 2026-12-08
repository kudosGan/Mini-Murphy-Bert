"""Step 07: feed-forward + residuals + LayerNorm = one encoder block."""
import torch
from torch import nn

from attention import MultiHeadAttention
from config import BertConfig


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.hidden, config.ff_size),   # 256 -> 1024
            nn.GELU(),
            nn.Linear(config.ff_size, config.hidden),   # 1024 -> 256
        )

    def forward(self, x):
        return self.net(x)                              # (batch, seq_len, hidden)


class EncoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.norm1 = nn.LayerNorm(config.hidden)
        self.feed_forward = FeedForward(config)
        self.norm2 = nn.LayerNorm(config.hidden)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, padding_mask=None):
        # x: (batch, seq_len, hidden)
        attended, _ = self.attention(x, padding_mask)
        x = self.norm1(x + self.dropout(attended))                  # residual + norm
        x = self.norm2(x + self.dropout(self.feed_forward(x)))      # residual + norm
        return x                                                    # same shape as input


# ---- tiny test ----
if __name__ == "__main__":
    # the hand example: residual, then LayerNorm
    summed = torch.tensor([1.0, 2.0]) + torch.tensor([0.5, -1.0])
    print("residual :", summed.tolist())
    print("layernorm:", [round(a, 2) for a in nn.LayerNorm(2)(summed).tolist()])
    print("GELU of [-2,-1,0,1,2]:", [round(a, 3) for a in nn.GELU()(torch.arange(-2.0, 3.0)).tolist()])

    torch.manual_seed(0)
    block = EncoderBlock(BertConfig()).eval()
    x = torch.randn(2, 5, 256)
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    out = block(x, mask)
    print("\ninput :", tuple(x.shape))
    print("output:", tuple(out.shape))

    for name, part in block.named_children():
        n = sum(p.numel() for p in part.parameters())
        if n:
            print(f"{name:13s} {n:>8,}")
    print(f"{'block total':13s} {sum(p.numel() for p in block.parameters()):>8,}")

    assert out.shape == x.shape

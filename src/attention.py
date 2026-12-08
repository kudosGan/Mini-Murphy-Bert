"""Step 06: self-attention, one head and multi-head."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from config import BertConfig


def attention(q, k, v, mask=None, dropout=None):
    """softmax(q . k / sqrt(size)) . v   -> returns (output, weights)."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))   # (..., seq_len, seq_len)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))      # -inf becomes weight 0
    weights = scores.softmax(dim=-1)                           # each row adds up to 1
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights                                # (..., seq_len, size)


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.hidden % config.num_heads == 0
        self.num_heads = config.num_heads
        self.head_size = config.hidden // config.num_heads      # 256 / 4 = 64
        self.query = nn.Linear(config.hidden, config.hidden)
        self.key = nn.Linear(config.hidden, config.hidden)
        self.value = nn.Linear(config.hidden, config.hidden)
        self.out = nn.Linear(config.hidden, config.hidden)      # mixes the heads together
        self.dropout = nn.Dropout(config.dropout)

    def split_heads(self, x):
        # (batch, seq_len, hidden) -> (batch, heads, seq_len, head_size)
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, self.num_heads, self.head_size).transpose(1, 2)

    def forward(self, x, padding_mask=None):
        # x: (batch, seq_len, hidden); padding_mask: (batch, seq_len), True = real token
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        mask = None
        if padding_mask is not None:
            mask = padding_mask[:, None, None, :]               # (batch, 1, 1, seq_len)

        out, weights = attention(q, k, v, mask, self.dropout)   # (batch, heads, seq_len, head_size)
        out = out.transpose(1, 2).reshape(x.shape)              # glue heads: (batch, seq_len, hidden)
        return self.out(out), weights


# ---- tiny test ----
if __name__ == "__main__":
    # 1) the hand example for "bank" in "the river bank"
    q = torch.tensor([[1., 1.]])
    k = torch.tensor([[0., 1.], [2., 0.], [1., 1.]])
    v = torch.tensor([[1., 0.], [0., 4.], [2., 2.]])
    out, w = attention(q, k, v)
    print("weights :", [round(a, 2) for a in w[0].tolist()])
    print("new bank:", [round(a, 2) for a in out[0].tolist()])
    print("matches PyTorch built-in:", torch.allclose(out, F.scaled_dot_product_attention(q, k, v)))

    # 2) multi-head shapes with a padded input
    torch.manual_seed(0)
    layer = MultiHeadAttention(BertConfig()).eval()
    x = torch.randn(2, 5, 256)
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    out, w = layer(x, mask)
    print("\ninput  :", tuple(x.shape))
    print("output :", tuple(out.shape))
    print("weights:", tuple(w.shape))
    print("row 2, head 1, first word:", [round(a, 2) for a in w[1, 0, 0].tolist()])
    print("parameters:", f"{sum(p.numel() for p in layer.parameters()):,}")

    assert out.shape == x.shape
    assert torch.all(w[1, :, :, 3:] == 0)

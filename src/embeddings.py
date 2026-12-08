"""Step 05: token + position + segment embeddings."""
import torch
from torch import nn

from config import BertConfig


class BertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        # three lookup tables: one row of `hidden` numbers per entry
        self.token = nn.Embedding(config.vocab_size, config.hidden, padding_idx=config.pad_id)
        self.position = nn.Embedding(config.max_len, config.hidden)
        self.segment = nn.Embedding(config.num_segments, config.hidden)
        self.norm = nn.LayerNorm(config.hidden)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids, segment_ids=None):
        # input_ids: (batch, seq_len)
        seq_len = input_ids.size(1)
        positions = torch.arange(seq_len, device=input_ids.device)   # (seq_len,)
        if segment_ids is None:
            segment_ids = torch.zeros_like(input_ids)                # all sentence A

        x = self.token(input_ids)              # (batch, seq_len, hidden)
        x = x + self.position(positions)       # (seq_len, hidden) is added to every batch item
        x = x + self.segment(segment_ids)      # (batch, seq_len, hidden)
        return self.dropout(self.norm(x))      # (batch, seq_len, hidden)


# ---- tiny test: shapes and parameter count ----
if __name__ == "__main__":
    torch.manual_seed(0)
    config = BertConfig()
    layer = BertEmbeddings(config).eval()      # eval() turns dropout off

    ids = torch.tensor([[2, 527, 3373, 314, 3],
                        [2, 527, 3,    0,   0]])   # second row is padded
    out = layer(ids)
    print("input :", tuple(ids.shape))
    print("output:", tuple(out.shape))
    print("first 4 numbers of token 0:", [round(v, 3) for v in out[0, 0, :4].tolist()])
    print("mean / std of token 0:", round(out[0, 0].mean().item(), 3), round(out[0, 0].std().item(), 3))
    print("same word, different place gives same vector?", torch.equal(
        layer(torch.tensor([[527, 527]]))[0, 0], layer(torch.tensor([[527, 527]]))[0, 1]))

    for name, p in layer.named_parameters():
        print(f"{name:18s} {str(tuple(p.shape)):12s} {p.numel():>10,}")
    print("total parameters:", f"{sum(p.numel() for p in layer.parameters()):,}")

    assert out.shape == (2, 5, config.hidden)

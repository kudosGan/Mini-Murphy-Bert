"""Step 08: the full Mini-BERT and its Masked Language Modeling head."""
import torch
from torch import nn

from config import BertConfig
from embeddings import BertEmbeddings
from encoder import EncoderBlock


def init_weights(module):
    """BERT style start: small random numbers (std 0.02), zero biases."""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)
    if isinstance(module, nn.Embedding) and module.padding_idx is not None:
        with torch.no_grad():
            module.weight[module.padding_idx].zero_()


class MiniBert(nn.Module):
    """Embeddings + a stack of encoder blocks."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = BertEmbeddings(config)
        self.blocks = nn.ModuleList([EncoderBlock(config) for _ in range(config.num_layers)])
        self.apply(init_weights)

    def forward(self, input_ids, segment_ids=None):
        padding_mask = input_ids != self.config.pad_id     # (batch, seq_len), True = real token
        x = self.embeddings(input_ids, segment_ids)        # (batch, seq_len, hidden)
        for block in self.blocks:
            x = block(x, padding_mask)                     # same shape
        return x


class MiniBertForMLM(nn.Module):
    """Mini-BERT plus a head that guesses a token at every position."""

    def __init__(self, config):
        super().__init__()
        self.bert = MiniBert(config)
        self.dense = nn.Linear(config.hidden, config.hidden)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(config.hidden)
        self.decoder = nn.Linear(config.hidden, config.vocab_size)
        init_weights(self.dense)
        init_weights(self.decoder)
        self.decoder.weight = self.bert.embeddings.token.weight   # weight tying

    def forward(self, input_ids, segment_ids=None):
        x = self.bert(input_ids, segment_ids)              # (batch, seq_len, hidden)
        x = self.norm(self.act(self.dense(x)))             # (batch, seq_len, hidden)
        return self.decoder(x)                             # (batch, seq_len, vocab_size)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())      # shared weights count once


# ---- tiny test ----
if __name__ == "__main__":
    torch.manual_seed(0)
    config = BertConfig()
    model = MiniBertForMLM(config).eval()

    ids = torch.tensor([[2, 527, 4, 314, 3],
                        [2, 527, 3,   0, 0]])      # 4 = [MASK], 0 = [PAD]
    with torch.no_grad():
        logits = model(ids)
    print("input :", tuple(ids.shape))
    print("hidden:", tuple(model.bert(ids).shape))
    print("logits:", tuple(logits.shape))

    print("\nembeddings :", f"{count_parameters(model.bert.embeddings):>10,}")
    print("6 blocks   :", f"{count_parameters(model.bert.blocks):>10,}")
    print("MLM head   :", f"{count_parameters(model) - count_parameters(model.bert):>10,}")
    print("TOTAL      :", f"{count_parameters(model):>10,}")
    print("weights tied:", model.decoder.weight is model.bert.embeddings.token.weight)

    # untrained model: loss should be close to ln(8000)
    labels = torch.randint(5, config.vocab_size, ids.shape)
    loss = nn.functional.cross_entropy(logits.view(-1, config.vocab_size), labels.view(-1))
    print("\nuntrained loss:", round(loss.item(), 2), "| ln(8000) =", round(torch.log(torch.tensor(8000.)).item(), 2))

    # does it run on the GPU too?
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("GPU run:", tuple(model.to(device)(ids.to(device)).shape), "on", device)

    assert logits.shape == (2, 5, config.vocab_size)

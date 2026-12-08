"""All the size settings of Mini-BERT in one place."""
from dataclasses import dataclass


@dataclass
class BertConfig:
    vocab_size: int = 8_000     # tokens in the tokenizer
    hidden: int = 256           # numbers per token
    max_len: int = 128          # longest input, in tokens
    num_segments: int = 2       # sentence A or B
    num_layers: int = 6         # encoder blocks (Step 07/08)
    num_heads: int = 4          # attention heads (Step 06)
    ff_size: int = 1024         # feed-forward width (Step 07)
    dropout: float = 0.1
    pad_id: int = 0             # ID of [PAD]


if __name__ == "__main__":
    print(BertConfig())

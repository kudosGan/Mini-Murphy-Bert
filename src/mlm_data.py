"""Step 09: cut text into chunks, hide tokens (MLM), build the DataLoader."""
import torch
from torch.utils.data import DataLoader

from config import BertConfig
from data import DATA_DIR, is_useful, load_wikitext
from tokenizer import SPECIAL_TOKENS, load_tokenizer

IGNORE = -100                                  # "do not grade this position"
PAD, UNK, CLS, SEP, MASK = range(len(SPECIAL_TOKENS))


def build_chunks(split, num_lines=None, max_len=128):
    """Return a tensor (num_chunks, max_len): [CLS] + 126 tokens + [SEP]."""
    path = DATA_DIR / f"chunks_{split}_{num_lines or 'all'}_{max_len}.pt"
    if path.exists():
        return torch.load(path)

    tok = load_tokenizer()
    data = load_wikitext()[split]
    texts = data["text"][:num_lines]
    texts = [t for t in texts if is_useful(t)]

    stream = []                                # all token IDs in one long list
    for encoded in tok.encode_batch(texts, add_special_tokens=False):
        stream.extend(encoded.ids)

    body = max_len - 2                         # room for [CLS] and [SEP]
    n = len(stream) // body                    # drop the unfinished last piece
    chunks = torch.tensor(stream[: n * body]).view(n, body)
    chunks = torch.cat([torch.full((n, 1), CLS), chunks, torch.full((n, 1), SEP)], dim=1)
    torch.save(chunks, path)
    return chunks


def mask_tokens(input_ids, vocab_size, mlm_prob=0.15):
    """Return (masked inputs, labels). Both have the same shape as input_ids."""
    inputs, labels = input_ids.clone(), input_ids.clone()
    special = (input_ids == PAD) | (input_ids == CLS) | (input_ids == SEP)

    chosen = (torch.rand(input_ids.shape) < mlm_prob) & ~special   # pick about 15%
    labels[~chosen] = IGNORE                                       # grade only the chosen

    roll = torch.rand(input_ids.shape)                             # decide what to do
    to_mask = chosen & (roll < 0.8)                                # 80%: [MASK]
    to_random = chosen & (roll >= 0.8) & (roll < 0.9)              # 10%: random token
    inputs[to_mask] = MASK                                         # last 10%: unchanged
    inputs[to_random] = torch.randint(len(SPECIAL_TOKENS), vocab_size, (int(to_random.sum()),))
    return inputs, labels


def make_loader(chunks, batch_size=64, shuffle=True, vocab_size=BertConfig.vocab_size):
    """Batches of (inputs, labels); tokens are hidden freshly every time."""
    def collate(rows):
        return mask_tokens(torch.stack(rows), vocab_size)

    return DataLoader(list(chunks), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


# ---- tiny test ----
if __name__ == "__main__":
    torch.manual_seed(0)
    train = build_chunks("train", num_lines=200_000)
    valid = build_chunks("validation")
    print("train chunks:", tuple(train.shape))
    print("valid chunks:", tuple(valid.shape))

    loader = make_loader(train)
    inputs, labels = next(iter(loader))
    print("one batch   :", tuple(inputs.shape), tuple(labels.shape))
    print("batches per epoch:", len(loader))

    tok = load_tokenizer()
    original = torch.where(labels == IGNORE, inputs, labels)
    print("\n  original  -> input     label")
    for i in range(20):
        o, x, y = original[0, i].item(), inputs[0, i].item(), labels[0, i].item()
        print(f"  {tok.id_to_token(o):10s} {tok.id_to_token(x):10s} {'-100' if y == IGNORE else tok.id_to_token(y)}")

    # check the percentages on many tokens
    big = train[:2000]
    x, y = mask_tokens(big, BertConfig.vocab_size)
    chosen = y != IGNORE
    maskable = ((big != CLS) & (big != SEP)).sum().item()
    total = chosen.sum().item()
    print(f"\nchosen     : {100 * total / maskable:.1f}%")
    print(f"-> [MASK]  : {100 * (x[chosen] == MASK).sum().item() / total:.1f}%")
    print(f"-> same    : {100 * (x[chosen] == y[chosen]).sum().item() / total:.1f}%")
    print(f"-> random  : {100 * ((x[chosen] != MASK) & (x[chosen] != y[chosen])).sum().item() / total:.1f}%")

    assert inputs.shape == labels.shape == (64, 128)
    assert torch.all(y[:, 0] == IGNORE) and torch.all(y[:, -1] == IGNORE)

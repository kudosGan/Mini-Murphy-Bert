"""Type a sentence with [MASK] and see what Mini-BERT guesses."""
import torch

from config import BertConfig
from model import MiniBertForMLM
from tokenizer import load_tokenizer
from train import CKPT_DIR

tok = load_tokenizer()
model = MiniBertForMLM(BertConfig())

# use the full training if it exists, else the short test, else random weights
for name in ["mlm.pt", "mlm_test.pt"]:
    if (CKPT_DIR / name).exists():
        ckpt = torch.load(CKPT_DIR / name, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        print(f"loaded {name} (trained {ckpt['step']} steps)")
        break
else:
    print("no checkpoint found: the model is untrained")
model.eval()

print('Type a sentence with [MASK], for example:  the capital of france is [MASK] .')
print("Press Enter on an empty line to quit.")

while True:
    try:
        text = input("\n> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not text:
        break

    enc = tok.encode(text)
    ids = torch.tensor([enc.ids[:128]])                 # (1, seq_len)
    print("tokens:", enc.tokens)

    with torch.no_grad():
        probs = model(ids)[0].softmax(dim=-1)           # (seq_len, vocab_size)

    for pos in (ids[0] == tok.token_to_id("[MASK]")).nonzero().flatten().tolist():
        top = probs[pos].topk(5)
        print("guesses:", ", ".join(f"{tok.id_to_token(i)} ({p:.1%})"
                                    for p, i in zip(top.values.tolist(), top.indices.tolist())))

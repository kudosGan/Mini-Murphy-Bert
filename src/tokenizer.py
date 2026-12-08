"""Step 04: build a WordPiece tokenizer from WikiText."""
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

from data import DATA_DIR, is_useful, load_wikitext

TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
VOCAB_SIZE = 8_000
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]   # IDs 0,1,2,3,4


def train_tokenizer():
    """Learn the vocabulary from the training text and save it."""
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)   # "The" -> "the"
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()         # split on spaces and punctuation

    trainer = trainers.WordPieceTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        limit_alphabet=300,   # keep rare characters from filling the vocabulary
    )
    train = load_wikitext()["train"]
    lines = (text for text in train["text"] if is_useful(text))
    tok.train_from_iterator(lines, trainer)

    # add [CLS] ... [SEP] automatically around every input
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
    )
    tok.decoder = decoders.WordPiece(prefix="##")
    tok.save(str(TOKENIZER_PATH))
    return tok


def load_tokenizer():
    """Load the saved tokenizer, building it first if it does not exist."""
    if TOKENIZER_PATH.exists():
        return Tokenizer.from_file(str(TOKENIZER_PATH))
    return train_tokenizer()


# ---- tiny test: encode and decode one sentence ----
if __name__ == "__main__":
    tok = load_tokenizer()
    print("vocab size:", tok.get_vocab_size())
    print("special IDs:", {t: tok.token_to_id(t) for t in SPECIAL_TOKENS})

    out = tok.encode("The cats were playing happily in Tokyo.")
    print("tokens :", out.tokens)
    print("ids    :", out.ids)
    print("decoded:", tok.decode(out.ids))

    pair = tok.encode("I am here.", "So are you.")
    print("pair    :", pair.tokens)
    print("segments:", pair.type_ids)

    assert tok.get_vocab_size() == VOCAB_SIZE
    assert out.tokens[0] == "[CLS]" and out.tokens[-1] == "[SEP]"

"""Step 03: download WikiText-103 and look at it."""
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_wikitext():
    """Return the train / validation / test splits (downloads only the first time)."""
    return load_dataset(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1",
        cache_dir=str(DATA_DIR),
    )


def is_useful(text):
    """Keep real sentences: drop empty lines and headings like ' = Title = '."""
    text = text.strip()
    return len(text) > 0 and not text.startswith("=")


# ---- tiny test: load the data and inspect it ----
if __name__ == "__main__":
    data = load_wikitext()
    print(data)

    train = data["train"]
    print("\nFirst 6 lines:")
    for i in range(6):
        print(i, repr(train[i]["text"][:80]))

    sample = train[:10_000]["text"]
    useful = [t for t in sample if is_useful(t)]
    words = sum(len(t.split()) for t in useful)
    print("\nIn the first 10,000 lines:")
    print("useful lines       :", len(useful))
    print("empty or headings  :", len(sample) - len(useful))
    print("avg words per line :", round(words / len(useful), 1))

    assert len(useful) > 0
    assert not is_useful("") and not is_useful(" = Title = \n")

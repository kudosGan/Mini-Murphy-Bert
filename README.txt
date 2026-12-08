MINI-BERT
=========
A small BERT (about 6.9M parameters) written from scratch in PyTorch, for learning.
Pretrained with Masked Language Modeling on part of WikiText-103.
Hugging Face libraries are used only for the data and tokenizer.

STATUS
Steps 1-10 of 15 done. Loss after 5 epochs: 5.35 (still weak, but learning).
Next: evaluation, then fine-tuning on IMDb sentiment. See PROGRESS.txt.

SETUP (Windows, Python 3.12, NVIDIA GPU)
  py -3.12 -m venv .venv
  .venv\Scripts\activate
  pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
  pip install -r requirements.txt

RUN
  python src\train.py --test    short training run
  python src\train.py           full training
  python src\try_it.py          type a sentence with [MASK] and see guesses

FOLDERS
  src/       code (most files have a small test: python src\model.py)
  notes/     one study note per step
  prompts/   one prompt per step, to resume later

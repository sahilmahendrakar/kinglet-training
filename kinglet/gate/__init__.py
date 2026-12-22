"""The gate decision model: a small bi-encoder that ranks the whole screen at every word.

  python -m kinglet.gate.run --config configs/gate.yaml --out runs/gate [--device cpu|mps|cuda]
  python -m kinglet.evaluate --set data/test --models bienc@runs/gate --query heard

  biencoder.py  the model: words and options as embeddings, similarity x a learned temperature
  losses.py     the loss (softmax over [candidates, not yet, hand off, none], any acceptable answer counts)
  data.py       train/dev split, leakage report, batches grouped by screen, augmentation
  trainer.py    the training loop
"""

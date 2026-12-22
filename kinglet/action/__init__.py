"""Training the action decision model: LoRA on a d1 decision model, over the gate's shortlist.

model.py: the trainable wrapper (the model's own prompt and readout with gradients, LoRA, saving and
loading an adapter, the evaluation picker `<base>@<path>`). train.py: the training loop and its config.
"""

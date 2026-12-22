# Kinglet training

The code that trained [Kinglet](https://huggingface.co/sahilmahendrakar/Kinglet-2B), a small computer-use model
that acts while you are still talking. After every word, Kinglet looks at what has been said so far and what is on
the screen, and answers with an action, "not yet" or "hand off". It runs inside
[OpenDive](https://github.com/sahilmahendrakar/opendive).

The write-up is [on my blog](https://www.sahilmahendrakar.com/writings/kinglet). This repo has the data
generation, the training loops and losses for both models, the configs of the released models, and the evaluation.

**The data is not included.** The training and test sets were built from captures of my own Mac's screens. You can
run everything on the small made-up set in `examples/`, or generate your own data from your own screens. You won't
be able to reproduce the numbers in the post exactly.

## Try it

```bash
git clone https://github.com/sahilmahendrakar/kinglet-training && cd kinglet-training
uv venv --python 3.12 && source .venv/bin/activate && uv pip install -e ".[test]"
SMOKE=1 DEVICE=cpu scripts/train_all.sh     # every step, with tiny random models on examples/
python -m pytest
```

This takes a minute or two on a laptop CPU and downloads no models. The scores mean nothing, because the models
are tiny and random. It shows that the pipeline works from end to end.

## From the post to the code

| Section of the post | Code |
|---|---|
| Requirements: What Kinglet has to do | [`kinglet/schema.py`](kinglet/schema.py): screens, commands, and one example per word. The format is in [`docs/data-format.md`](docs/data-format.md) |
| How Kinglet works | [`kinglet/streaming.py`](kinglet/streaming.py): both models, word by word. [`kinglet/system.py`](kinglet/system.py): the decision rule and its thresholds |
| Starting from off-the-shelf models | [`kinglet/models/`](kinglet/models): one adapter per model. [`kinglet/evaluate.py`](kinglet/evaluate.py): scores them on every word. [`kinglet/prefilter.py`](kinglet/prefilter.py): the shortlist they are shown |
| Generating synthetic training data | [`kinglet/datagen/`](kinglet/datagen): see [below](#1-generate-the-data) |
| The gate decision model | [`kinglet/gate/`](kinglet/gate), [`configs/gate.yaml`](configs/gate.yaml). Loss: [`losses.py`](kinglet/gate/losses.py). Loop: [`trainer.py`](kinglet/gate/trainer.py) |
| The action decision model | [`kinglet/action/`](kinglet/action), [`configs/action.yaml`](configs/action.yaml). Loss and LoRA: [`model.py`](kinglet/action/model.py). Loop: [`train.py`](kinglet/action/train.py) |
| Teaching it to act mid-sentence | `not_yet: train` in `configs/action.yaml`, and [`scripts/action_examples.py`](scripts/action_examples.py), which picks the words it learns to wait on |
| Results on one-step commands | [`kinglet/end_to_end.py`](kinglet/end_to_end.py): whole commands, used for the blind set. `kinglet/system.py`: strict scoring of the first test set. [`kinglet/earliness.py`](kinglet/earliness.py): how early it acts |
| Training Kinglet for multi-step tasks | [`kinglet/multistep/`](kinglet/multistep), [`configs/multistep.yaml`](configs/multistep.yaml), [`scripts/multistep_rows.py`](scripts/multistep_rows.py) |
| What didn't work | `distill` in [`kinglet/gate/config.py`](kinglet/gate/config.py), and `goal.thought` in `kinglet/action/train.py` for short thoughts |

The reinforcement learning experiment is not here. Neither are the scripts that ran practice tasks on rented Macs,
since they only drive OpenDive on machines you would have to set up yourself.

## Train it on your own data

### 1. Generate the data

You need one captured screen per app in `data/screens/contexts.jsonl`, and a test set you wrote yourself in
`data/test`. Anything too close to a test command is kept out of the training data.

The models that write and check the commands are a setting. Any models on Amazon Bedrock will do. Pick a second
checker from a different model family than the writer.

```bash
uv pip install -e ".[datagen]"
export KINGLET_DATAGEN_MODELS="writer=<model id>,checker=<model id>,checker2=<model id>,complete=<model id>,confirm=<model id>"
export KINGLET_DATAGEN_PRICES='{"<model id>": [<input>, <output>], ...}'     # dollars per million tokens
```

The data is made in three passes, and each one builds on the last. The released models are trained on the result of
the third.

| Pass | What it adds | Run |
|---|---|---|
| Round 1 | Several ways to ask for every action on the main screens, each checked by a second model that has to pick the action without seeing the intended one | `inventory`, `write`, `check train`, `assemble` |
| Round 2 | Hard cases written on purpose, for example requests that nothing on the screen can do, and a second checker | `round2 write`, `check`, `base`, `check2`, `complete`, `assemble` |
| Round 3 | Every remaining screen, casual wordings that avoid the item's name, and filler like "um thanks" | `round3 inventory`, `base`, `write`, `check`, `check2`, `complete`, `assemble` |

Each one is a module, for example `python -m kinglet.datagen.write` or `python -m kinglet.datagen.round3 write`.
Every call is cached, so you can stop and rerun a stage. `python -m tests.datagen_dry_run OUT` runs all three
rounds on the example screens with a scripted stand-in for the models, at no cost.

### 2. Train both models

```bash
scripts/train_all.sh
```

It trains the gate, picks the action model's examples with it, trains the action model on the gate's shortlists,
fits the thresholds on held-out commands and scores the test set. You can also run each step on its own; the
commands are in the script. The released models were trained on one GPU with 48 GB of memory. If you run out of
memory, halve `micro_batch` and double `grad_accum` in the config.

### 3. Multi-step tasks

`kinglet/multistep/loop.py` runs a goal as a loop: read the screen, pick an action, do it, read again. You give it
two functions, one that captures the screen and one that performs an action. With `TeacherChooser` a large model
does the task. With `DaggerChooser` Kinglet does it and the teacher writes down the right answer at every step,
which is how the released multi-step adapter was trained (round 2 in the post). The teacher is a setting too:
`KINGLET_TEACHER_MODEL`.

```bash
python scripts/multistep_rows.py --runs runs/practice/* --out runs/multistep-data
python -m kinglet.action.train --config configs/multistep.yaml --out runs/multistep --device cuda
```

## Evaluate a model

```bash
# an off-the-shelf model, one decision per word
python -m kinglet.evaluate --set data/test --models d1-2b --device cuda --prefilter hybrid:32 --query heard

# your trained pair, every command from its first word to its end
python -m kinglet.end_to_end --set data/test --gate runs/gate --action runs/action \
    --settings runs/thresholds.json --device cuda
```

## License

The code is [MIT](LICENSE). The base models have their own licenses.
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is Apache 2.0.
[d1-2B](https://huggingface.co/LiquidAI/d1-2B) is under the LFM Open License v1.0, which limits commercial use to
organizations with less than $10M in annual revenue. An adapter you train on d1-2B falls under it as well.

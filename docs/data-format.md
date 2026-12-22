# Data format

A data set is a folder with two files. `examples/train` and `examples/test` are complete, made-up examples.
The dataclasses and the validation are in [`kinglet/schema.py`](../kinglet/schema.py).

## contexts.jsonl: the screens

One screen per line, as a list of everything the computer could do there.

```json
{"id": "finder", "front_app": "Finder", "window_title": "Documents", "focused": "",
 "candidates": [
   {"id": "app:Notes", "kind": "app", "text": "Notes", "tier": "look"},
   {"id": "menu:finder.file.new_folder", "kind": "menu", "text": "File > New Folder", "app": "Finder", "tier": "change"},
   {"id": "route:finder.search", "kind": "route", "text": "Search files", "app": "Finder", "slots": ["query"]}]}
```

| Field | Meaning |
|---|---|
| `kind` | `app`, `system`, `menu`, `route` (an action the app offers), `element` (on screen), `tab` or `key` |
| `text`, `app`, `detail` | what the models read, through `Candidate.render()` |
| `tier` | `look` changes nothing, `change` can be undone, `final` cannot: the system asks before a `final` action |
| `slots` | the free text the action takes, for example what to search for |

On a Mac the list comes from the Accessibility API. [OpenDive](https://github.com/sahilmahendrakar/opendive)
has the code that reads it.

## commands.jsonl: what people say

One command per line, cut into steps. Each step has its own screen and its own right answer.

```json
{"id": "ex-001", "utterance": "make a new folder",
 "steps": [{"text": "make a new folder", "context_id": "finder", "fire_at": 0,
            "gold": {"type": "candidate", "candidate_ids": ["menu:finder.file.new_folder"], "slots": {}}}]}
```

- `gold.type` is `candidate`, `none` (nothing on the screen does it) or `handoff` (it needs a bigger model).
  Any id in `candidate_ids` is right.
- `fire_at` is the first word at which acting is already right. In "export this to pdf for me" it is 4.
  0 means only at the step's last word.

`schema.expand` turns a command into one example per word: "not yet" before `fire_at`, the action or "not yet"
from there on, and only the action at the last word.

## boundary_alternatives.jsonl (optional)

Words where another action is also fine before the step is complete. After "open notes" in "open notes
settings", opening Notes is as right as waiting.

## Multi-step practice runs

`kinglet/multistep/record.py` describes `episodes.jsonl` (one task per line, with every step) and the
`contexts.jsonl` beside it. `scripts/multistep_rows.py` turns run folders into training rows.

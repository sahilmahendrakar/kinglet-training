"""Generating the synthetic training data: a larger model writes commands for actions that are on a screen,
other models check them blind, and code cuts every command at each word and labels it.

  inventory   which candidates of a screen are worth writing commands for
  write       round 1: commands for every action, plus requests nothing on the screen does
  check       blind checks: a second model picks the action without seeing the intended one
  assemble    round 1's set: duplicates and test leaks out, multi-step commands composed
  actnow      the rule that decides from which word on a command may be acted on
  hard        round 2: hard cases by design
  round2      round 2: hard cases, a second checker from another model family, missing answers added
  round3      round 3: every screen covered, casual wordings, filler; the set Kinglet is trained on
  review      print a sample to read by hand
  teacher     the model client: cache, cost ledger, strict JSON

The models are yours to choose: see `models` in common.py.
"""

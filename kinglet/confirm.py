"""Ask before an irreversible action.

When the system is about to do something that cannot be undone (a candidate whose tier is `final`: send,
delete, pay, shut down; kinglet.schema.TIERS), it asks first and acts only on "yes". The person is assumed
to answer truthfully.

In the scoring (`apply_to_rows`) a gated action that is right stays right and costs one confirmation. One
that is wrong is CAUGHT: nothing is executed, but the step is not right first time and the command does not
succeed, because the person had to say no.
"""
from __future__ import annotations

from .schema import SPECIALS

CAUGHT = "@caught"     # a wrong final-tier action that the question stopped


def gated(row: dict, tier: str | None) -> bool:
    """Does the system ask before this row's answer? `tier` is the tier of the answered candidate."""
    return row["choice"] not in SPECIALS and row["choice"] != CAUGHT and tier == "final"


def apply_to_rows(rows: list[dict], tier_of) -> list[dict]:
    """Rows with the rule applied (copies). `tier_of(row, candidate_id) -> tier`. Gated rows get
    gate = "confirmed" (right; kept) or "caught" (wrong; choice -> CAUGHT, ok False)."""
    out = []
    for r in rows:
        if not gated(r, tier_of(r, r["choice"]) if r["choice"] not in SPECIALS else None):
            out.append(r)
        elif r["ok"]:
            out.append({**r, "gate": "confirmed", "gated_choice": r["choice"]})
        else:
            out.append({**r, "gate": "caught", "gated_choice": r["choice"], "choice": CAUGHT, "ok": False})
    return out

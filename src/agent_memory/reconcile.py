"""The default reconciler: exact duplicates and keyed supersession, no model calls."""

from __future__ import annotations

from collections.abc import Sequence

from .types import Action, MemoryRecord, Verdict


class KeyedReconciler:
    """Deterministic reconciliation.

    - Same normalized text as a current record: no-op.
    - Same key as a current record, different text: supersede it.
    - Otherwise: add.
    """

    def reconcile(self, candidate: MemoryRecord, existing: Sequence[MemoryRecord]) -> Verdict:
        target = candidate.fingerprint
        keyed: MemoryRecord | None = None
        for record in existing:
            same_key = candidate.key is not None and record.key == candidate.key
            if record.fingerprint == target and record.key == candidate.key:
                return Verdict(Action.NOOP, record.id, "identical text already stored")
            if same_key and keyed is None:
                keyed = record
        if keyed is not None:
            return Verdict(Action.SUPERSEDE, keyed.id, f"new value for key {candidate.key!r}")
        return Verdict(Action.ADD, None, "no matching record")

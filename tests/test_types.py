from __future__ import annotations

import pytest

from agent_memory import Scope, ScopeError
from agent_memory.types import fingerprint


def test_scope_needs_a_field() -> None:
    with pytest.raises(ScopeError):
        Scope()
    with pytest.raises(ScopeError):
        Scope(user="  ")


def test_scope_visibility() -> None:
    reader = Scope(tenant="t", user="alice", agent="coder", session="s1")
    assert reader.can_see(Scope(tenant="t", user="alice"))
    assert reader.can_see(Scope(tenant="t", user="alice", agent="coder"))
    assert reader.can_see(Scope(tenant="t", user="alice", session="s1"))
    assert not reader.can_see(Scope(tenant="t", user="alice", session="s2"))
    assert not reader.can_see(Scope(tenant="t", user="alice", agent="writer"))
    assert not reader.can_see(Scope(tenant="t", user="bob"))
    assert not reader.can_see(Scope(tenant="other", user="alice"))
    assert not reader.can_see(Scope(tenant="t"))
    assert not Scope(user="alice").can_see(Scope(user="alice", session="s1"))


def test_scope_contains() -> None:
    assert Scope(user="alice").contains(Scope(user="alice", session="s1"))
    assert Scope(user="alice", session="s1").contains(Scope(user="alice", session="s1"))
    assert not Scope(user="alice", session="s1").contains(Scope(user="alice"))
    assert not Scope(user="alice").contains(Scope(user="bob"))
    assert not Scope(user="alice").contains(Scope(tenant="t", user="alice"))


def test_fingerprint_ignores_case_and_spacing() -> None:
    assert fingerprint("Prefers  PNPM\n") == fingerprint("prefers pnpm")
    assert fingerprint("prefers pnpm") != fingerprint("prefers npm")

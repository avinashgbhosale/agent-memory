# Using it in an agent

The library does not call a model. You add two steps to your own loop: recall before the model call, remember when something is worth keeping.

## Recall before each call

```python
from agent_memory import Memory, Scope, SQLiteStore

memory = Memory(SQLiteStore("memory.db"))


def run_turn(user_id: str, session_id: str, user_message: str) -> str:
    scope = Scope(user=user_id, session=session_id)
    recalled = memory.recall(user_message, scope=scope, max_tokens=500)

    system = BASE_PROMPT
    if recalled.context:
        system += "\n\n" + recalled.context
    return call_model(system=system, user=user_message)
```

Take `user_id` from your authenticated session.

## Remember: let the model decide

Give the model tools and let it choose what to keep. This is the most common setup.

```python
def save_memory(text: str, key: str | None = None, kind: str = "semantic") -> str:
    """Save something worth remembering about the user for future conversations."""
    result = memory.remember(
        text,
        scope=Scope(user=current_user_id()),
        key=key,
        kind=kind,
        trust="agent_inferred",
        writer="agent",
    )
    return f"{result.action.value}: {result.record.id}"


def search_memory(query: str) -> str:
    """Search what is remembered about the user."""
    return memory.recall(query, scope=Scope(user=current_user_id())).context or "Nothing found."


def forget_memory(record_id: str) -> str:
    """Delete a memory the user asked to be forgotten."""
    memory.forget(record_id, scope=Scope(user=current_user_id()), reason="user request")
    return "Deleted."
```

Register these with your framework's tool mechanism. Tell the model in its system prompt to use a `key` for facts that can change, so that a new value replaces the old one.

The scope is fixed by your code, not passed by the model. A model must never be able to choose whose memory it reads or writes.

## Remember: do it in code

When you already know what matters, write it directly.

```python
memory.remember(
    f"Order {order.id} was refunded on {today}",
    scope=Scope(user=user_id),
    kind="episodic",
    trust="tool_output",
    sources=[order.id],
)
```

## Session notes and lasting facts

```python
user = Scope(user=user_id)
session = Scope(user=user_id, session=session_id)

memory.remember("Prefers short answers", scope=user)  # every future session
memory.remember("Currently debugging the login page", scope=session)  # this session only

memory.recall("login", scope=session)  # sees both
memory.forget_all(scope=session)  # clear the session notes when it ends
```

## Async code

The API is synchronous. In an async application run calls in a thread:

```python
import asyncio

recalled = await asyncio.to_thread(memory.recall, user_message, scope=scope)
```

A native async API is planned in phase 2.

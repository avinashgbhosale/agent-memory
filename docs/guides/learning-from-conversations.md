# Learning from conversations

Use `observe` when you have conversation turns rather than prewritten memories.
Pass it a batch of dictionaries with a `role` and `content`. The extractor finds
candidate memories, then `Memory` remembers them in order and returns a
`RememberResult` for each. It does not save the transcript itself.

```python
from agent_memory import LLMExtractor, Memory, Scope


def complete(prompt: str) -> str:
    # Stand-in for a model so this example runs without credentials.
    return """[{"text": "Prefers pnpm", "kind": "semantic",
                "key": "preference.package_manager", "sources": [0]}]"""


scope = Scope(user="alice")
memory = Memory(extractor=LLMExtractor(complete))
(result,) = memory.observe(
    [{"role": "user", "content": "I prefer pnpm.", "id": "turn-42"}],
    scope=scope,
)
print(result.record.text)  # Prefers pnpm
print(result.record.provenance.sources)  # ('turn-42',)
```

`LLMExtractor` asks for JSON and stable keys so a new value can update the same
fact. It ignores invalid items and accepts JSON surrounded by prose or fenced
code. Memories default to `agent_inferred`. Override trust with
`observe(..., trust=...)` only if you know how the information was obtained.
The extractor maps source indices to message IDs or labels such as `msg:0`;
if it supplies none, `observe` records references to all input turns.

To use rules or a different output format, implement
`extract(messages) -> list[CandidateMemory]` and supply the object to
`Memory(extractor=...)` or `observe(..., extractor=...)`. See the
[protocol reference](../reference/protocols.md).

## Reconcile unkeyed updates

With a stable key, the default reconciler handles updates without a model.
Add `LLMReconciler` when unkeyed statements might contradict earlier memories:

```python
import json

from agent_memory import LLMReconciler, Memory, Scope


def compare(prompt: str) -> str:
    payload = json.loads(prompt.split("\n\n", 1)[1])
    return json.dumps(
        {
            "action": "supersede",
            "target_id": payload["current"][0]["id"],
            "reason": "employment changed",
        }
    )


scope = Scope(user="alice")
memory = Memory(reconciler=LLMReconciler(compare))
memory.remember("Works at Acme", scope=scope)
result = memory.remember("Moved to Globex", scope=scope)
assert result.action.value == "supersede"
assert memory.decisions(scope=scope)[-1].reason == "employment changed"
```

The model sees current records from the exact same scope and kind. Candidates
include keyword matches, or recent records if nothing matches an unkeyed write.
Set `similar_limit` to bound these extra candidates, or to zero to disable them.
Exact duplicates and stable-key updates do not call the model. An invalid response
adds the new record without changing any existing one.

## Consolidate periodically

```python
from datetime import timedelta

from agent_memory import Memory, Scope

scope = Scope(user="alice")
memory = Memory()
memory.remember("Alice prefers pnpm for all new projects", scope=scope)
memory.remember("Alice prefers pnpm for new projects", scope=scope)
result = memory.consolidate(scope=scope, retire_unused_older_than=timedelta(days=90))
(merge,) = result.merged
print(merge.record.text)  # Alice prefers pnpm for new projects
memory.revert(merge.record.id, scope=scope)  # Restores both originals
```

Consolidation compares normalized text and token overlap within the exact
scope, kind, key and trust level. It keeps the newest text by default, unions
source references and keeps the originals in history. A lower
`similarity_threshold` merges more aggressively; use caution, since token
overlap cannot tell whether two statements actually mean the same thing.
Pass `complete=...` to generate the merged text instead. An empty or invalid
text response retains the deterministic text.

Retirement is off unless you set `retire_unused_older_than`; it marks old
unmerged records with no recorded recalls as invalid without deleting them.
The entries in `result.retired` can be restored with
`memory.revert(record.id, scope=scope)`. Both merges and retirements leave
decision entries.

## Connect a model

Any callable taking a prompt and returning generated text works with extraction,
reconciliation and consolidation. The library does not install a model SDK.
Use the client and credentials already configured in your application:

=== "OpenAI-compatible client"

    ```python
    from functools import partial

    create = partial(client.chat.completions.create, model=model)


    def complete(prompt: str) -> str:
        response = create(messages=[{"role": "user", "content": prompt}])
        return response.choices[0].message.content or ""
    ```

=== "Anthropic client"

    ```python
    from functools import partial

    create = partial(client.messages.create, model=model, max_tokens=1024)


    def complete(prompt: str) -> str:
        response = create(messages=[{"role": "user", "content": prompt}])
        return "".join(block.text for block in response.content if block.type == "text")
    ```

=== "Local llama-cpp-python model"

    ```python
    def complete(prompt: str) -> str:
        response = local_model.create_chat_completion(messages=[{"role": "user", "content": prompt}])
        return response["choices"][0]["message"]["content"] or ""
    ```

The callable receives conversation or memory text. Only send data to a provider
you trust, and review model-written decisions when sensitive data is involved:
decision reasons survive a forget. Completion exceptions, such as connection
errors, propagate to the caller; handle retries and timeouts in your callable.

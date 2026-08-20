"""
memory.py – Conversation memory for multi-turn RAG sessions.
"""
from collections import deque


class ConversationMemory:
    """
    Stores the last *max_turns* (user_question, assistant_answer) pairs.

    Internally uses a deque capped at ``max_turns * 2`` messages so that
    the oldest turns are automatically evicted when the limit is reached.
    """

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self._history: deque[dict] = deque(maxlen=max_turns * 2)

    # ── Mutation ──────────────────────────────────────────────────

    def add_turn(self, question: str, answer: str) -> None:
        """Append a user / assistant turn pair."""
        self._history.append({"role": "user",      "content": question})
        self._history.append({"role": "assistant",  "content": answer})

    def restore(self, messages: list[dict]) -> None:
        """Restore persisted messages into the bounded context window."""
        for message in messages:
            self._history.append({"role": message["role"], "content": message["content"]})

    def clear(self) -> None:
        """Remove all stored turns."""
        self._history.clear()

    # ── Queries ───────────────────────────────────────────────────

    def get_history(self) -> list[dict]:
        """Return all stored messages as a list."""
        return list(self._history)

    def format_for_prompt(self) -> str:
        """Return history as a plain-text block suitable for an LLM prompt."""
        if not self._history:
            return ""
        lines = []
        for msg in self._history:
            prefix = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{prefix}: {msg['content']}")
        return "\n".join(lines)

    # ── Dunder ────────────────────────────────────────────────────

    def __len__(self) -> int:
        """Return the number of complete (user + assistant) turns stored."""
        return len(self._history) // 2

    def __repr__(self) -> str:
        return f"ConversationMemory(turns={len(self)}, max_turns={self.max_turns})"

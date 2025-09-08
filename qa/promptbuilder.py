from typing import List, Dict
from collections import defaultdict


class ChatPromptBuilder:
    """
    Utility class for building structured chat prompts
    """

    def __init__(self, allow_system: bool = True):
        self.allow_system = allow_system
        self._message_buckets: Dict[str, List[str]] = defaultdict(list)

    def system(self, content: str) -> "ChatPromptBuilder":
        """Add a message from the system (for setting behavior or context)."""
        if self.allow_system:
            self._message_buckets["system"].append(content)
        else:
            # optionally log or silently skip
            pass
        return self

    def user(self, content: str) -> "ChatPromptBuilder":
        """Add a message from the user (usually input queries)."""
        self._message_buckets["user"].append(content)
        return self

    def assistant(self, content: str) -> "ChatPromptBuilder":
        """Add a message from the assistant (model's prior response, for ICL)."""
        self._message_buckets["assistant"].append(content)
        return self

    def build(self) -> List[Dict[str, str]]:
        """
        Build and return the chat messages in the expected OpenAI format.

        Returns:
            List[Dict[str, str]]: A list of message dictionaries with "role" and "content".
        """
        messages: List[Dict[str, str]] = []
        for role in ["system", "user", "assistant"]:
            for content in self._message_buckets[role]:
                messages.append({"role": role, "content": content})
        return messages

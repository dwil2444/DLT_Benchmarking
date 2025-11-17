# qa/plain_promptbuilder.py
from typing import List


class PlainPromptBuilder:
    """
    Utility class for constructing plain-text prompts for *base* (non-instruct) models.
    No system/user roles, no chat templates.
    """

    def __init__(self):
        self._segments: List[str] = []

    def add_instruction(self, instruction: str) -> "PlainPromptBuilder":
        if instruction:
            self._segments.append(instruction.strip())
        return self

    def add_context(self, context: str) -> "PlainPromptBuilder":
        if context:
            self._segments.append(f"Context:\n{context.strip()}")
        return self

    def add_question(self, question: str) -> "PlainPromptBuilder":
        if question:
            self._segments.append(f"Question:\n{question.strip()}")
        return self

    def add_answer_tag(self) -> "PlainPromptBuilder":
        self._segments.append("Answer:")
        return self

    def add_raw_text(self, text: str) -> "PlainPromptBuilder":
        """
        Append any arbitrary text chunk.
        Useful for custom datasets or preambles.
        """
        if text:
            self._segments.append(text.strip())
        return self

    def build(self) -> str:
        """
        Build and return the final plain-text prompt as a single string.
        """
        return "\n\n".join(self._segments).strip()

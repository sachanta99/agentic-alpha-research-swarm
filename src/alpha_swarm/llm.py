"""The only place a language model is called. Agents ask for typed (Pydantic) output."""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    name: str

    def structured(self, system: str, prompt: str, schema: type[T]) -> T: ...


class AnthropicLLM:
    """Claude via langchain-anthropic, temperature 0, schema-constrained output."""

    def __init__(self, api_key: str, model: str, max_tokens: int = 4096) -> None:
        from langchain_anthropic import ChatAnthropic
        from pydantic import SecretStr

        self.name = model
        self._chat = ChatAnthropic(  # type: ignore[call-arg]
            model=model,
            api_key=SecretStr(api_key),
            temperature=0,
            max_tokens=max_tokens,
            max_retries=2,
        )

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        runnable = self._chat.with_structured_output(schema)
        out = runnable.invoke([("system", system), ("human", prompt)])
        if isinstance(out, schema):
            return out
        return schema.model_validate(out)


SHARED_RULES = """\
Rules you must follow:
- Use only the figures listed in the input, written exactly as they are formatted there.
- Do not compute new numbers, round differently, or bring in outside knowledge of the company.
- Cite every figure inline with its id in square brackets, e.g. [M3] or [E12]. A sentence that
  states a figure without a citation will be rejected.
- If a figure is missing, say it is missing rather than estimating it.
"""

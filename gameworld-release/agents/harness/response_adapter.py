"""Explicit response injection into the original General parser."""

import copy
import dataclasses
import pathlib
from typing import Any


@dataclasses.dataclass(frozen=True)
class ResponseAdapter:
    """Supplies an already generated reply while preserving native recording."""

    payload: dict[str, Any]
    text: str
    finish_reason: str
    native_memory: bool = True

    def prepare(
        self, client: Any, screenshot: pathlib.Path
    ) -> tuple[str | None, str, list[Any], dict[str, Any]]:
        """Builds and verifies the exact native parser request."""
        if not self.native_memory:
            return (
                client.config.system_prompt,
                "Game screen:\n",
                [],
                copy.deepcopy(self.payload),
            )
        system, user, entries = client.prepare_prompt(screenshot)
        request = client.build_request_payload(
            system_prompt=system,
            user_prompt=user,
            memory_entries=entries,
            tools=client.action_tools(),
            screenshot_path=screenshot,
        )
        if request != self.payload:
            raise ValueError("Native parser request differs from generation")
        return system, user, entries, request

    def respond(self, request: dict[str, Any]) -> dict[str, Any]:
        """Returns the OpenAI response shape consumed by the original parser."""
        if request != self.payload:
            raise ValueError("Response does not belong to this request")
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": self.text},
                    "finish_reason": self.finish_reason,
                }
            ]
        }

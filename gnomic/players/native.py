"""Saved-model native player with the same prompt and parser as teacher export."""

from __future__ import annotations

import os
import time
from typing import Any

from gnomic.llm_transport import complete_native, current_window
from gnomic.protocol import parse_reply_text

from .posttrain_prompt import messages_for
from .sdk import GameView, Policy, main_for


def proposal_schema(view: GameView) -> dict:
    variants = []
    for kind in ("enact", "amend", "repeal", "transmute"):
        fields = {"kind": {"type": "string", "enum": [kind]}}
        if kind != "enact":
            targets = [rule["id"] for rule in view.rules if rule.get("active", True)]
            if not targets:
                continue
            fields["rule_id"] = {"type": "integer", "enum": targets}
        if kind in {"enact", "amend"}:
            fields["text"] = {"type": "string"}
        variants.append(
            {
                "type": "object",
                "properties": {**fields, "rationale": {"type": "string"}},
                "required": list(fields),
                "additionalProperties": False,
            }
        )
    return {
        "type": "object",
        "properties": {"proposal": {"anyOf": variants}},
        "required": ["proposal"],
        "additionalProperties": False,
    }


class NativePolicy(Policy):
    async def reply(self, view: GameView) -> dict[str, Any]:
        window = current_window.get()
        messages = messages_for(view)
        text = (
            await complete_native(
                {
                    "system": messages[0]["content"],
                    "messages": messages[1:],
                    "max_tokens": int(
                        os.environ.get("GNOMIC_LEARNER_MAX_TOKENS", "1024")
                    ),
                },
                os.environ.get("COWORLD_LLM_MODEL", "anthropic/claude-opus-4.7"),
                purpose="learner",
                reply_schema=proposal_schema(view)
                if view.request["type"] == "proposal_request"
                else None,
                slot=window.seat,
                timeout=window.deadline - time.monotonic(),
            )
        ).text
        result = parse_reply_text(text)
        if result.kind == "invalid":
            raise ValueError(f"Model reply is invalid: {result.error}")
        reply = result.value
        assert reply is not None
        return reply


if __name__ == "__main__":
    main_for(NativePolicy)

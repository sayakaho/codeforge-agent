"""Multi-signal stuck, loop, and edit-oscillation detector."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass

from codeforge.types import ToolCallRequest, ToolCallResult


@dataclass(frozen=True)
class StuckSignal:
    kind: str
    reason: str
    signature: str


class StuckDetector:
    """Detects repetitive tool loops, stagnant error hashes, and A->B->A file oscillations."""

    def __init__(self, repeat_threshold: int = 3, window_size: int = 12) -> None:
        self.repeat_threshold = repeat_threshold
        self._call_sigs: deque[str] = deque(maxlen=window_size)
        self._error_sigs: deque[str] = deque(maxlen=window_size)
        self._file_hashes: dict[str, list[str]] = {}

    def record_tool_step(
        self,
        call: ToolCallRequest,
        result: ToolCallResult,
        *,
        file_content_after: str | None = None,
    ) -> StuckSignal | None:
        call_sig = self._hash_payload({"name": call.name, "args": call.arguments})
        self._call_sigs.append(call_sig)

        if len(self._call_sigs) >= self.repeat_threshold:
            tail = list(self._call_sigs)[-self.repeat_threshold :]
            if len(set(tail)) == 1:
                return StuckSignal(
                    kind="identical_tool_loop",
                    reason=f"Tool '{call.name}' invoked {self.repeat_threshold} consecutive times with identical arguments.",
                    signature=call_sig,
                )

        if not result.ok:
            err_sig = self._hash_payload(
                {
                    "tool": call.name,
                    "category": result.error_category,
                    "snippet": result.output[:240],
                }
            )
            self._error_sigs.append(err_sig)
            if len(self._error_sigs) >= self.repeat_threshold:
                tail_err = list(self._error_sigs)[-self.repeat_threshold :]
                if len(set(tail_err)) == 1:
                    return StuckSignal(
                        kind="repeated_failure_signature",
                        reason=f"Identical failure pattern ({result.error_category}) repeated {self.repeat_threshold} times.",
                        signature=err_sig,
                    )
        else:
            self._error_sigs.clear()

        # Detect A -> B -> A oscillation on the same mutated file.
        target_path = call.arguments.get("path")
        if file_content_after is not None and isinstance(target_path, str):
            digest = hashlib.sha256(file_content_after.encode("utf-8", errors="ignore")).hexdigest()[:16]
            seq = self._file_hashes.setdefault(target_path, [])
            if len(seq) >= 2 and seq[-2] == digest and seq[-1] != digest:
                seq.append(digest)
                return StuckSignal(
                    kind="edit_oscillation",
                    reason=f"File '{target_path}' oscillated back to a prior content state (A -> B -> A).",
                    signature=digest,
                )
            seq.append(digest)

        return None

    def reset_after_recovery(self) -> None:
        self._call_sigs.clear()
        self._error_sigs.clear()

    @staticmethod
    def _hash_payload(payload: dict[str, object]) -> str:
        raw = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

"""
Zero-dependency Python RLVR / GRPO Formal Verification & Hardware Reward Bridge for NOEMA.

Connects HuggingFace TRL (`GRPOTrainer`), Unsloth, Axolotl, or veRL directly to a persistent
`noema score-batch` worker process with zero process-spawn overhead:

    from noema.rlvr import NoemaRlvrScorer, generate_dataset

    generate_dataset("artifacts/noema_sft.jsonl", count=5000)

    with NoemaRlvrScorer() as scorer:
        res = scorer.score(
            contract="contract mb\\nkind scalar(3)\\nspec (a & ~c) | (b & c)\\nverify sat",
            candidate="<nma>a3; v0; v1; v2; xor 1 0; andn 2 3; xor 1 4</nma>",
        )
        assert res["sat_proved"] is True
        print("Reward:", res["total_reward"], "x86 bytes:", res["x86_bytes"])
"""

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import _find_noema_bin


def generate_dataset(
    out_path: str,
    count: int = 5000,
    seed: int = 0x202607000001,
    noema_bin: Optional[str] = None,
) -> str:
    """Generate a Merkle-deduplicated, 64-bit CDCL SAT-verified ChatML JSONL dataset."""
    bin_path = _find_noema_bin(noema_bin)
    proc = subprocess.run(
        [
            str(bin_path),
            "dataset-gen",
            "-o",
            str(out_path),
            "-n",
            str(count),
            "--seed",
            str(seed),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.stdout


class NoemaRlvrScorer:
    """Persistent stdio client for `noema score-batch` (RLVR / GRPO formal + hardware rewards)."""

    def __init__(self, noema_bin: Optional[str] = None):
        self._bin_path = _find_noema_bin(noema_bin)
        self._proc = subprocess.Popen(
            [str(self._bin_path), "score-batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def __enter__(self) -> "NoemaRlvrScorer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()

    def score(
        self,
        contract: str,
        candidate: str,
        bounds: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Dict[str, Any]:
        """Score one candidate NOEMA Token IR (or hex .nma) against a .nmac contract."""
        assert self._proc.stdin is not None and self._proc.stdout is not None
        payload: Dict[str, Any] = {"contract": contract, "candidate": candidate}
        if bounds is not None:
            payload["bounds"] = [[int(lo), int(hi)] for lo, hi in bounds]
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"noema score-batch worker exited unexpectedly: {err}")
        return json.loads(line)

    def score_batch(
        self,
        contracts: Sequence[str],
        candidates: Sequence[str],
        bounds_list: Optional[Sequence[Optional[Sequence[Tuple[int, int]]]]] = None,
    ) -> List[Dict[str, Any]]:
        """Score a batch of (contract, candidate) rollouts in PARALLEL across all CPU cores!"""
        if len(contracts) != len(candidates):
            raise ValueError("contracts and candidates must have equal length")
        if not contracts:
            return []
        assert self._proc.stdin is not None and self._proc.stdout is not None
        batch: List[Dict[str, Any]] = []
        for idx, (c, cand) in enumerate(zip(contracts, candidates)):
            item: Dict[str, Any] = {"contract": c, "candidate": cand}
            if bounds_list is not None and bounds_list[idx] is not None:
                item["bounds"] = [[int(lo), int(hi)] for lo, hi in bounds_list[idx]]  # type: ignore[union-attr]
            batch.append(item)
        self._proc.stdin.write(json.dumps(batch, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"noema score-batch worker exited unexpectedly: {err}")
        return json.loads(line)

    def grpo_reward_fn(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        contract: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> List[float]:
        """
        Drop-in parallel reward callback compatible with HuggingFace TRL `GRPOTrainer` & Unsloth.

        Extracts the `.nmac` contract from `contract` dataset column (or the last user message
        in `prompts`) and scores the entire GRPO batch in parallel across all host CPU cores!
        """
        c_list: List[str] = []
        cand_list: List[str] = []
        for i, comp in enumerate(completions):
            if contract is not None:
                c_list.append(contract[i])
            else:
                p = prompts[i]
                c_list.append(str(p[-1].get("content", "")) if isinstance(p, list) and p else str(p))
            cand_list.append(str(comp[-1].get("content", "")) if isinstance(comp, list) and comp else str(comp))

        results = self.score_batch(c_list, cand_list)
        return [float(r.get("total_reward", 0.0)) for r in results]


__all__ = ["NoemaRlvrScorer", "generate_dataset"]

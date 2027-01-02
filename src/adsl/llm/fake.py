"""Deterministic backend for --offline runs and tests. It never leaves the process."""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping

from adsl.llm.base import BackendRequest, BackendResponse

DEMO_REPLIES: dict[str, list[dict]] = {
    "triage": [
        {
            "category": "exploration",
            "analysis_type": "supervised regression on synthetic data",
            "missing_information": [],
            "risks": ["results on synthetic data do not transfer to real data"],
            "confidence": 0.9,
        }
    ],
    "queries": [{"queries": ["gradient boosting underfitting", "holdout validation regression"]}],
    "papers": [
        {
            "summary": "Canned offline summary of invented papers.",
            "findings": [{"text": "More trees reduce underfitting.", "papers": ["paper-1"]}],
            "pitfalls": [{"text": "Choosing on the holdout is optimistic.", "papers": ["paper-2"]}],
        }
    ],
    "explore": [
        {
            "findings": [
                {
                    "text": "Canned offline finding: some inputs follow the target.",
                    "evidence": "Canned: see the relations measured by ADSL.",
                    "use": "Try them alone and with their past.",
                }
            ],
            "questions": [{"kind": "target_by", "column": "hour", "why": "Canned: a daily cycle?"}],
        }
    ],
    "doubts": [{"doubts": ["Canned offline doubt: correlation is not cause."]}],
    "brief": [
        {
            "summary": "Canned offline agreement of the team.",
            "cleaning": ["Canned: drop long flat runs."],
            "relations": ["Canned: some inputs follow the target."],
            "features": ["Canned: calendar and lags."],
            "models": ["Canned: boosting, with a grid."],
        }
    ],
    "features": [
        {
            "summary": "Canned offline feature plan: the inputs as they are.",
            "base": [],
            "risks": ["Canned: no model looked at the findings."],
        }
    ],
    "design": [
        {
            "hypothesis": "A very small boosted ensemble explains at least 80% of the variance.",
            "rationale": "Canned offline proposal: deliberately too weak, so the loop has work to do.",
            "job_type": "synthetic_regression",
            "parameters": {"n_samples": 1000, "n_estimators": 5, "max_depth": 2},
            "objective_metric": "r2",
            "acceptance_criteria": [{"metric": "r2", "op": ">=", "threshold": 0.8}],
        }
    ],
    "redesign": [
        {
            "hypothesis": "More and deeper trees remove the underfitting.",
            "rationale": "Canned offline proposal: capacity was the limiting factor.",
            "parameters": {"n_samples": 1000, "n_estimators": 200, "max_depth": 5},
        }
    ],
    "plan": [
        {
            "rationale": "Canned offline plan: three capacities, all too weak on purpose.",
            "job_type": "synthetic_regression",
            "objective_metric": "r2",
            "acceptance_criteria": [{"metric": "r2", "op": ">=", "threshold": 0.8}],
            "tracks": [
                {
                    "track": track,
                    "hypothesis": f"{track} explains at least 80% of the variance.",
                    "rationale": "Canned offline proposal.",
                    "parameters": {"n_samples": 1000} | parameters,
                }
                for track, parameters in {
                    "Small boosting": {"n_estimators": 5, "max_depth": 2},
                    "Shallow forest": {"model": "random_forest", "n_estimators": 20, "max_depth": 2},
                    "Slow boosting": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.02},
                }.items()
            ],
        }
    ],
    "help": [
        {
            "question": "I learn too slowly to get anywhere; what gave you signal so soon?",
            "answer": "Canned offline reply: every tree counts in full; take larger steps.",
            "hypothesis": "Larger steps remove part of the underfitting.",
            "parameters": {"n_samples": 1000, "n_estimators": 30, "max_depth": 3, "learning_rate": 0.05},
        }
    ],
    "discuss": [
        {
            "finding": "Canned offline note: my model underfits.",
            "lesson": "Canned: capacity matters here.",
            "reply": "Canned: I doubt that fewer trees are enough.",
            "proposal": "Canned: try more capacity.",
            "search": "ensemble capacity underfitting",
        }
    ],
    "expert": [
        {
            "summary": "Canned offline review: every track underfits.",
            "lessons": ["Low capacity underfits this target."],
            "decision": "continue",
            "stopped": [{"track": "Shallow forest", "reason": "Canned: weakest family."}],
            "next_steps": [
                {
                    "track": "Small boosting",
                    "hypothesis": "More and deeper trees remove the underfitting.",
                    "rationale": "Canned offline proposal.",
                    "parameters": {"n_samples": 1000, "n_estimators": 200, "max_depth": 5},
                },
                {
                    "track": "Slow boosting",
                    "hypothesis": "A slow learning rate needs many more trees.",
                    "rationale": "Canned offline proposal.",
                    "parameters": {"n_samples": 1000, "n_estimators": 60, "learning_rate": 0.02},
                },
            ],
        },
        {
            "summary": "Canned offline review: the larger ensemble meets the criteria.",
            "lessons": ["Capacity was the limiting factor."],
            "decision": "finish",
            "chosen_iteration": 5,
        },
    ],
    "objections": [{"agrees": True, "objections": ["Canned offline objection: compare periods."]}],
    "focus": [{"focus": "Canned offline focus for the next cycle.", "look_first": ["Canned: periods."]}],
    "retrospective": [
        {
            "learned": ["Canned offline lesson for the next cycle."],
            "refuted": ["Canned: small models are not enough."],
            "open_questions": ["Canned: does it hold in other periods?"],
            "next_directions": ["Canned: try more capacity."],
        }
    ],
    "critic": [
        {
            "summary": "Canned offline review: no actual model examined this evidence.",
            "concerns": [{"kind": "validation", "severity": "minor", "detail": "A single split was used."}],
            "next_steps": ["Repeat with several seeds."],
        }
    ],
}


class FakeBackend:
    """Replays replies per stage. The last one repeats; an Exception in the script is raised."""

    name = "fake"

    def __init__(
        self,
        script: Mapping[str, Iterable[dict | str | Exception]] | None = None,
        seconds_per_reply: float = 0,
    ) -> None:
        self._pace = seconds_per_reply  # slow enough to watch in the dashboard
        self._script = defaultdict(deque)
        for stage, replies in {**DEMO_REPLIES, **(script or {})}.items():
            self._script[stage] = deque(replies)
        self.requests: list[BackendRequest] = []

    def check_ready(self) -> None:
        return None

    def complete(self, request: BackendRequest) -> BackendResponse:
        self.requests.append(request)
        time.sleep(self._pace)
        queue = self._script[request.stage]
        reply = queue.popleft() if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return BackendResponse(text=text, model=f"fake:{request.model}")

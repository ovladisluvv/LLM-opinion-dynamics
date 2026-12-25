"""Replay a verified prefix of a previous run before issuing any new requests."""
import csv
import json
from collections import deque
from pathlib import Path

import yaml

from utils import Logger


def matches_legacy_config(saved: dict, current: dict) -> bool:
    """Compare old coursework snapshots with their migrated, equivalent request settings."""
    roles = saved.get("llm", {})
    if not isinstance(roles, dict) or set(roles) != {"participant", "judge"}:
        return False
    if any(not isinstance(role, dict) or role.get("provider") != "openrouter_free" for role in roles.values()):
        return False
    saved = saved.copy()
    saved["llm"] = {name: dict(role, provider="openai_compatible", reasoning=False) for name, role in roles.items()}
    for key in ("request_interval", "stop_on_error", "experiment_name", "results_dir"):
        if key in current:
            saved[key] = current[key]
    return saved == current


def validate_checkpoint(directory: Path, config: Path, prompts: Path):
    template = directory / prompts.name
    snapshot = directory / config.name
    if not template.is_file() or template.read_bytes() != prompts.read_bytes():
        raise ValueError(f"Missing or changed checkpoint prompts: {template}")
    if not snapshot.is_file():
        raise ValueError(f"Missing checkpoint config: {snapshot}")
    if snapshot.read_bytes() != config.read_bytes():
        try:
            saved = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid checkpoint config: {snapshot}") from error
        current = yaml.safe_load(config.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or not matches_legacy_config(saved, current):
            raise ValueError(f"Changed checkpoint config: {config}")


class ReplayClient:
    def __init__(self, agent, rows, role):
        self.client = agent.client
        self.model_name = agent.model_name
        self.rows = rows
        self.role = role

    def generate(self, prompt, params):
        if not self.rows:
            return self.client.generate(prompt, params)
        row = self.rows.popleft()
        temperature = f"{params.temperature:.4f}" if isinstance(params.temperature, float) else str(params.temperature)
        if (row["event_type"] != self.role + "_response" or row["prompt"] != prompt
                or row["model_name"] != self.model_name or row["temperature"] != temperature):
            raise ValueError("Checkpoint does not match the current request")
        value = row["response" if self.role == "participant" else "judge_raw_response"]
        if not value:
            raise ValueError("Incomplete checkpoint record")
        return value


def expected_events(config):
    for agent in config.agents:
        if agent.initial_opinion_score is None:
            yield "0", str(agent.agent_id), "judge_response"
    for step in range(1, config.max_steps + 1):
        for agent in config.agents:
            for role in ("participant_response", "judge_response"):
                yield str(step), str(agent.agent_id), role


def replay_events(run_dir: Path, config, participants, judge):
    path = run_dir / "events.csv"
    if not path.is_file():
        metadata = run_dir / "metadata.json"
        if metadata.is_file():
            steps = json.loads(metadata.read_text()).get("llm_total_steps")
            if steps != 0 or any(a.initial_opinion_score is None for a in config.agents):
                raise ValueError(f"Missing checkpoint log: {path}")
        return None

    expected = expected_events(config)
    rows = deque()
    try:
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file, strict=True)
            if reader.fieldnames != Logger.FIELDNAMES:
                raise ValueError(f"Invalid checkpoint log header: {path}")
            for row in reader:
                key = (row.get("step"), row.get("agent_id"), row.get("event_type"))
                if row["run_id"] != run_dir.name or key != next(expected, None) or None in row or None in row.values():
                    raise ValueError(f"Invalid event in {path} at row {len(rows) + 2}")
                rows.append(row)
    except csv.Error as error:
        raise ValueError(f"Invalid checkpoint log: {path}") from error

    print(f"Replaying {len(rows)} responses from {path}")
    for agent in participants.values():
        agent.client = ReplayClient(agent, rows, "participant")
    judge.client = ReplayClient(judge, rows, "judge")
    return rows

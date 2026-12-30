import csv
import json
from collections import deque
from pathlib import Path

from utils import Logger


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
        if (row["event_type"] != self.role + "_response"
            or row["prompt"] != prompt
            or row["model_name"] != self.model_name
            or row["temperature"] != Logger.format_value(params.temperature)
        ):
            raise ValueError("Checkpoint does not match the current request")

        value = row["response" if self.role == "participant" else "judge_raw_response"]

        if not value:
            raise ValueError("Incomplete checkpoint record")

        return value


def validate_checkpoint(directory: Path, config: Path, prompts: Path):
    for label, source in (("config", config), ("prompts", prompts)):
        snapshot = directory / source.name

        if not snapshot.is_file() or snapshot.read_bytes() != source.read_bytes():
            raise ValueError(f"Missing or changed checkpoint {label}: {snapshot}")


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

            for index, row in enumerate(reader, start=2):
                if None in row or None in row.values():
                    raise ValueError(f"Wrong column count in {path} at row {index}")
                
                if row["run_id"] != run_dir.name:
                    raise ValueError(f"Unexpected run ID in {path} at row {index}")

                key = (row["step"], row["agent_id"], row["event_type"])

                if key != next(expected, None):
                    raise ValueError(f"Unexpected event in {path} at row {index}")

                rows.append(row)

    except csv.Error as error:
        raise ValueError(f"Invalid checkpoint log: {path}") from error

    print(f"Replaying {len(rows)} responses from {path}")

    for agent in participants.values():
        agent.client = ReplayClient(agent, rows, "participant")

    judge.client = ReplayClient(judge, rows, "judge")

    return rows

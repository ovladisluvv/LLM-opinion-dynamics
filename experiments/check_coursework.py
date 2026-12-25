"""Small OpenRouter smoke test and two passes over the six starting opinions."""
import argparse
import csv
from datetime import datetime

import numpy as np

from config import AgentPromptBuilder, load_experiment_config
from experiments.experiment_runner import build_agents, build_network
from utils import create_experiment_dir, load_env_file, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["smoke", "calibration"])
    parser.add_argument("--config", default="config/coursework/full.yaml")
    args = parser.parse_args()
    load_env_file()
    config = load_experiment_config(args.config)
    builder = AgentPromptBuilder()
    agents, judge = build_agents(config, config.random_seed, builder)
    out = create_experiment_dir(config.results_dir, datetime.now().strftime("check_%Y-%m-%d_%H-%M-%S"))
    print(out)
    if args.only != "calibration":
        network = build_network(config)
        first = network.agents[0]
        participant = agents[first.agent_id]
        text = participant.process_neighbors_opinions(
            config.thesis, first.current_opinion_text, network.get_neighbors(first.agent_id),
            first.self_trust, config.math_model_name,
        ).response
        score = judge.extract_opinion_score(config.thesis, text)
        save_json(out / "smoke.json", {"opinion": text, "score": score.opinion_score,
                                       "participant": participant.model_name, "judge": judge.model_name,
                                       "participant_provider": participant.client.last_provider,
                                       "judge_provider": judge.client.last_provider})
        print(text, score.opinion_score)
    if args.only == "smoke":
        return
    scores = []
    with (out / "calibration.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "agent_id", "target", "score", "text"])
        for seed in (config.random_seed, config.random_seed + 1):
            judge.params.seed = seed
            for agent in config.agents:
                result = judge.extract_opinion_score(config.thesis, agent.initial_opinion_text)
                row = [seed, agent.agent_id, agent.initial_opinion_score, result.opinion_score]
                scores.append(result.opinion_score)
                writer.writerow(row + [agent.initial_opinion_text])
                file.flush()
                print(row)

    pairs = np.asarray(scores).reshape(2, -1)
    errors = pairs - [a.initial_opinion_score for a in config.agents]
    save_json(out / "calibration_metrics.json", {
        "n_texts": len(config.agents),
        "n_calls": len(scores),
        "mae": float(np.abs(errors).mean()),
        "max_error": float(np.abs(errors).max()),
        "bias": float(errors.mean()),
        "mean_between_seeds": float(np.abs(pairs[0] - pairs[1]).mean()),
        "same_count": int((pairs[0] == pairs[1]).sum()),
    })


if __name__ == "__main__":
    main()

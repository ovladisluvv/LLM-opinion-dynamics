# LLM-opinion-dynamics
## Modeling opinion dynamics in social networks with LLM-based agents

A Python framework for comparing discussions between LLM agents with the DeGroot and Friedkin-Johnsen models on the same weighted social network. Participants express their opinions in text, and a separate judge scores how strongly each participant agrees with the thesis

## Features

* **Weighted social networks** - Set each agent's initial opinion, self-trust and influence weights for their neighbors. At each step, all agents read opinions from the previous round before the network updates
* **Opinion scoring** - The judge assigns a score from `0.0` (completely disagrees) to `1.0` (completely agrees). You can provide initial scores or let the judge evaluate the starting opinions
* **Mathematical models** - Both models start from the same scores as the LLM agents
  * **DeGroot** - Each agent takes a weighted average of current opinions. The model checks for consensus by measuring the gap between the highest and lowest scores
  * **Friedkin-Johnsen** - Each agent balances social influence with their initial opinion. The model checks how much each score changes between consecutive steps
* **Configurable experiments** - Choose the provider, model and temperature separately for participants and the judge. Run several trials with different seeds and stop at convergence or after a fixed number of steps
* **Results and visualization**
  * Plot each agent's LLM scores and mathematical predictions on the same graph
  * Compare the two trajectories using mean absolute error (MAE) and root mean squared error (RMSE) over their shared steps
  * Inspect prompts, responses, opinion texts and scores for each run
* **Resuming experiments** - Replay saved responses from an interrupted experiment and continue from the first missing response

## Project Structure

* **[`main.py`](main.py)** - cmd entry point for running and resuming experiments
* **[`agents/`](agents/)** - agent states, network weights, participant and judge logic, API clients
* **[`config/`](config/)** - experiment settings, YAML examples and [prompt templates](config/agent_prompt_config.yaml)
* **[`math_models/`](math_models/)** - DeGroot and Friedkin-Johnsen update rules and convergence criteria
* **[`simulations/`](simulations/)** - synchronous opinion updates, trajectory comparison and statistics across runs
* **[`experiments/`](experiments/)** - experiment runner and replay of saved responses
* **[`utils/`](utils/)** - environment variables, event logs and plots

## Requirements

* Python 3.11+
* NumPy, PyYAML and Matplotlib, listed in [`requirements.txt`](requirements.txt)
* For LLM discussions, access to an OpenAI-compatible chat completions API. Supported providers are `openai`, `openai_compatible`, `ollama` and `vllm`

## How to run

1. Clone the repository and open the project directory

   ```bash
   git clone https://github.com/ovladisluvv/LLM-opinion-dynamics.git
   cd LLM-opinion-dynamics
   ```

2. Create a virtual environment and install the dependencies

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

### Option 1 - Run a mathematical model

Both models run locally without API keys. Each command prints the agents' scores at every step and the final convergence status

```bash
python -m math_models.degroot
python -m math_models.friedkin_johnsen
```

### Option 2 - Run an experiment with LLM agents

1. Copy [`.env.example`](.env.example) to `.env` and set `OPENAI_LLM_TOKEN` for the supplied examples
2. Choose an experiment and run it from the project directory

   * [**DeGroot**](config/example_experiment_config_degroot.yaml) example uses OpenAI's `gpt-4o-mini` for both participants and the judge

     ```bash
     python main.py --config config/example_experiment_config_degroot.yaml
     ```

   * [**Friedkin-Johnsen**](config/example_experiment_config_fj.yaml) example uses `llama3.1:8b` for participants and `gpt-4o-mini` for the judge. Start Ollama with the participant model available locally

     ```bash
     python main.py --config config/example_experiment_config_fj.yaml
     ```

3. Open `results/<experiment_name>_<timestamp>/`. The `summary.json` file contains statistics across runs. Each run has its own directory, starting with `run_000/`. Open `opinion_trajectories.png` to compare LLM scores (solid lines) with the mathematical model (dashed lines)

To run your own experiment, edit a copy of either YAML file. Set `EXPERIMENT_CONFIG` in `.env` to its path and run `python main.py`

To resume an interrupted experiment, keep the same configuration and prompt templates. Pass the experiment directory containing the YAML snapshots to `--resume-from`. The runner saves the results in a new directory

```bash
python main.py --config config/example_experiment_config_degroot.yaml \
  --resume-from results/degroot_demo_2026-06-01_12-00-00
```

## Licence

LLM-opinion-dynamics is distributed under the [MIT licence](LICENCE)

## Author

Vladislav Ogai ([ovladisluvv](https://github.com/ovladisluvv)), 2026

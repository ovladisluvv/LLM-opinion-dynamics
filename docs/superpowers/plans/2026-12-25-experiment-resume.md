# Resumable experiments implementation plan

The user-approved scope covers provider-independent recovery, HTTP retries, request pacing, optional reasoning and strict DeGroot consensus. Keep Python 3.11 compatibility, use existing dependencies and run all checks offline. Keep the working tree open for review.

- [x] Pin boundary cases in tests/test_behavior.py. Update math_models/common.py, degroot.py and factory.py to make strict consensus the default and preserve an inclusive option.
- [x] Test retries, metadata and pacing in tests/test_coursework.py. Update agents/llm_client.py and config/config_loader.py. Share one clock per serial experiment across both roles and retries.
- [x] Test incomplete logs, mismatches and mixed providers. Wire main.py and experiments/experiment_runner.py to experiments/checkpoint.py only during recovery. Snapshot both inputs before requests. Keep separate outputs and configurable stop_on_error.
- [x] Migrate config/coursework YAML and experiments/paired_nemotron.py. Document defaults in both READMEs. Verify historical logs without issuing requests.
- [x] Run python -m unittest discover -s tests -v, CLI help and git diff --check. Compare failures against the original baseline.

Offline verification covered all four providers and 1,104 historical responses. The full suite passed 23 of 24 tests. The remaining test has the same five record identity failures as the baseline.

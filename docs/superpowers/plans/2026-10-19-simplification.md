# Behavior-preserving simplification Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Reduce repetitive code without changing the experiment protocol or public interfaces.
**Architecture:** Use standard-library dataclasses for passive records, preserving identity equality and object representation. Reuse existing mathematical step functions; retain the network, transport, validation and orchestration boundaries.
**Tech Stack:** Python 3.11+, dataclasses, unittest, existing NumPy/PyYAML/Matplotlib.
**Spec:** User request and [audit.md](../../../audit.md).

## Global Constraints

- Preserve constructors, mutable state, defaults, prompts, CSV/JSON schemas and error handling.
- No new dependencies, live API calls or unrelated fixes from the audit.
- Work in the requested checkout; leave existing user files intact and changes uncommitted for review.

## Review Focus

Identity/hash/repr compatibility; synchronous updates; manual initial-score bypass; mathematical boundary cases; failed-run continuation and output schemas.

## Task 1: Characterize behavior and simplify

- [x] Add `tests/test_behavior.py` using unittest: record compatibility, known mathematical values, judge parsing and offline complete experiments (both models, successful and failed runs).
- [x] Run `python -m unittest discover -s tests -v` against the original code; all checks must pass before refactoring.
- [x] Replace handwritten record constructors in `agents/agent_state.py` and `simulations/simulation_state.py` with dataclasses using `eq=False, repr=False`; preserve field order/defaults and mutable references. Run checks.
- [x] Reuse `degroot_step` / `friedkin_johnsen_step` inside model methods. Return result records directly in `agents/llm_agents.py`. Run checks again.
- [x] Review the complete diff independently, update audit.md with the limited scope and verified results, and run final checks.

## Execution notes

This is a refactor: characterization tests must pass before and after, rather than introduce a failing requirement for new behavior. Existing audit defects remain separate work. Native execution follows the user's explicit authorization to make safe simplifications.

Completed: four test methods passed before changes, after record conversion, and after formula reuse/direct returns. Independent reviewer found no blocking issues and reran all four checks successfully. Audit section 14 records scope and remaining limitations.

## Follow-up: deeper cleanup requested by the user

- [x] Replace wrapper-based math calls with formulas in model methods; remove the duplicate functional API and migrate all repository callers.
- [x] Remove unused imports, `role_metadata`, and the redundant judge tolerance; preserve polymorphic model parameters.
- [x] Replace manual constructor-parameter validation with `inspect.signature().bind()`.
- [x] Verify five regression tests, both mathematical demos, syntax/import checks, and an independent review.
- [x] Document deliberate Python API changes and remaining common-interface arguments in README and audit section 15.

The follow-up supersedes the first pass's decision to retain the duplicate functional API. Existing experiment behavior and output formats remain covered by the offline regression checks.

## Follow-up: explicit arguments requested by the user

- [x] Replace inspect-based construction with explicit branches for the two models.
- [x] Replace argument/dictionary unpacking in config, metadata, prompts and tests; preserve arithmetic operators.
- [x] Keep explicit unknown/missing-field validation and original configuration defaults.
- [x] Verify seven regression tests including configuration roundtrips and prompt substitution; update README and audit section 16.

This supersedes the previous choice of signature introspection. Readability for the user takes precedence over minimizing the length of constructor calls.

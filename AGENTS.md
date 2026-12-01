# Project instructions

Before work, read [constitution](docs/constitution.md), [plan](docs/PLAN.md), [checklist](docs/TODO.md) and [progress](docs/PROGRESS.md). The user's portability and initial-session instructions override machine-specific constitution assumptions; do not change the constitution without explicit approval. The user approved implementation under the plan on 2026-12-01.

Resume from progress and select the highest-priority unblocked task consistent with the plan. Preserve existing work and avoid scope expansion; keep the project runnable and portable across Windows/Linux and CPU, with optional detected or explicitly selected accelerators. Use video and timing alone for inference, never reference telemetry. Keep route-based splits and scientific conventions explicit.

Run appropriate tests before marking work validated. Record actual environments, results and blockers in [validation](docs/VALIDATION.md), update checklist and progress counts after milestones, and record material choices in [decisions](docs/DECISIONS.md). Never invent results. Ask before large dataset downloads or expensive training. Keep optional work behind the essential end-to-end pipeline.
# User training preference

The user will run real dataset training personally after the project is finalized. Do not start real-data training during development; small synthetic tests are permitted. Continue implementation and document scientific validation that depends on the later user-run experiments.

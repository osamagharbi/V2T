# V2T task checklist

Status: `[ ]` not started; `[~]` in progress; `[x]` completed and validated; `[!]` blocked; `[-]` deferred. P0 essential, P1 reliability/usability/scientific validation, P2 optional. IDs are permanent; do not reuse. Scope changes must be recorded in PROGRESS.md. Every task inherits its phase objective, dependencies, acceptance criteria, validation and deliverable from PLAN.md; details below specify task-level checks. Never mark complete without recorded evidence.

## Framework-first tasks

The user requested a reusable framework with one or multiple models per pipeline, before model-specific scientific work. Synthetic tests are permitted; real-data training is reserved for the user.

- [x] PF-T01 - P0 - Select and reload registered flow-window models via training, evaluation and prediction, with an explicit trusted extension mechanism
- [x] PF-T02 - P0 - Support distinct pipeline input/preprocessing adapters, including a direct RGB pipeline without RAFT (synthetic CPU/CUDA checks)
- [x] PF-T03 - P0 - Validate model/pipeline selection end to end across common commands, checkpoints and supported devices (synthetic CPU/CUDA and explicit multi-stage plugin checks on Windows; other platforms remain untested)
- [x] PF-T04 - P0 - Document pipeline extension and implement framework setup, export and viewer workflows (synthetic tests; real-recording and Linux validation remain separate tasks)

## Phase 0

Dependency: None. Acceptance/tests and expected output: Evidence: reviewed source and requirement trace; output: planning documents and approval.

- [x] P0-T01 - P0 - Inspect constitution, repository and available environment
- [x] P0-T02 - P0 - Verify official dataset, RAFT, PyTorch and research sources; record unresolved terms
- [x] P0-T03 - P0 - Write and cross-check roadmap, trackers and agent instructions
- [x] P0-T04 - P0 - Obtain user approval of implementation plan

## Phase 1

Dependency: approved phase 0. Acceptance/tests and expected output: Evidence: deterministic data/timing tests and inspected sample; output: auditable frame records and route manifest.

- [x] P1-T01 - P0 - Inspect sample layout and acquire smallest official sample with storage check
- [~] P1-T02 - P0 - Preserve route identity and implement safe cross-platform extraction/import
- [x] P1-T03 - P0 - Decode HEVC RGB and reconcile frame counts and actual frame timestamps (official sample and corruption/count fixtures; concealed decoder errors cannot always be detected)
- [x] P1-T04 - P0 - Load and preserve raw speed, IMU and timestamps with provenance
- [~] P1-T05 - P0 - Verify units, specific-force convention, gyro bias and mounting/calibration (exploratory sample speed/acceleration correlation added; convention and mounting still unverified)
- [~] P1-T06 - P0 - Synchronize by timestamp with gap, filter, validity and delay policies (calibrated label command and synthetic tests; actual clock offsets and conventions remain unverified)
- [~] P1-T07 - P0 - Create route-first split manifest and training-only normalization (connected manifest workflow and synthetic checks; independent real-route audit remains)
- [x] P1-T08 - P1 - Plot aligned labels and inspect timing and physical plausibility (official sample inspected; this does not verify units, mounting or timing offsets)

## Phase 2

Dependency: P1-T03 and P1-T06. Acceptance/tests and expected output: Evidence: compatibility/terms and actual flow shape and visual checks; output: flow and provenance.

- [!] P2-T01 - P0 - Verify compatible environment and pretrained weight terms and identity
- [~] P2-T02 - P0 - Extract frozen RAFT-Small flow with consistent resize and timing
- [~] P2-T03 - P1 - Inspect optical flow and implement optional measured, provenance-keyed cache

## Phase 3

Dependency: P1-T06, P1-T07 and P2-T02. Acceptance/tests and expected output: Evidence: finite gradients, tiny overfit, baseline and checkpoint/resume tests; output: reproducible checkpoint.

- [x] P3-T01 - P0 - Implement mean, stationary and flow-statistics reference baselines (all compared on identical synthetic held-out windows; real comparison awaits user training)
- [x] P3-T02 - P0 - Implement compact CNN and causal GRU with seven regression outputs
- [~] P3-T03 - P0 - Implement normalized weighted loss and configurable training and checkpoints (connected command, synthetic CPU/CUDA checks; real-data validation remains)
- [ ] P3-T04 - P0 - Execute smoke test, tiny-subset overfit and save/load/resume checks

## Phase 4

Dependency: phases 1-3 and independent routes. Acceptance/tests and expected output: Evidence: route isolation and per-channel held-out metrics; output: experiment report.

- [ ] P4-T01 - P0 - Acquire justified independent routes and audit route/window isolation
- [~] P4-T02 - P0 - Run validation-selected training and locked-test baseline comparisons (comparison command tested synthetically; real training and evaluation remain)
- [~] P4-T03 - P0 - Report all channel metrics, motion regimes and scientific limitations

## Phase 5

Dependency: P3-T03. Acceptance/tests and expected output: Evidence: causality, timing and state/reset tests; output: video-only predictions.

- [~] P5-T01 - P0 - Implement causal video-only prediction and consistent state/reset policy (command exercised with synthetic checkpoint and mocked flow; real checkpoint validation remains)
- [~] P5-T02 - P0 - Support HEVC, MP4 and timed image sequences with explicit validity

## Phase 6

Dependency: P5-T01. Acceptance/tests and expected output: Evidence: schema and timestamp round-trip; output: independent telemetry file and metadata.

- [~] P6-T01 - P0 - Export timestamped CSV and standalone provenance metadata
- [x] P6-T02 - P1 - Add and validate Parquet export and optional labeled comparisons (synthetic round trip and comparison checks)

## Phase 7

Dependency: phases 4-6. Acceptance/tests and expected output: Evidence: manual synchronization/control checks; output: local viewer.

- [~] P7-T01 - P1 - Build synchronized local video and telemetry viewer with controls and metrics (implemented and exercised on synthetic video; manual real-recording validation remains)

## Phase 8

Dependency: relevant preceding phases. Acceptance/tests and expected output: Evidence: actual platform tests and measurements; output: reproducibility and validation records.

- [~] P8-T01 - P0 - Run focused tests and document reproducible native Windows and Linux setup (Windows tested; Linux not tested)
- [ ] P8-T02 - P1 - Measure actual inference latency, throughput and resource use on available devices
- [ ] P8-T03 - P1 - Record independent evaluation, limitations and final reproducibility audit
- [-] P8-T04 - P2 - Consider optional OpenVO, additional outputs or JSONL only if justified

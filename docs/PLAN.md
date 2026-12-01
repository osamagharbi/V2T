# V2T implementation plan

Status: approved for implementation by the user's follow-up on 2026-12-01. The constitution remains authoritative except that the initial-session scope and hardware independence in the user's request supersede its machine-specific targets. Functional compatibility is not a performance promise.

## Framework-first priority — user clarification

The user clarified that a reusable framework is the immediate deliverable. A pipeline may contain one or multiple models; RAFT plus FlowGRU is one implementation, not a required architecture for every pipeline. First make model and pipeline selection, training, checkpoints, inference, evaluation and extension usable and tested with synthetic data; scientific validation and the user's later real-data training remain separate. Existing phases and gates remain in force for their individual scientific claims. Framework readiness requires at least two genuinely different input/preprocessing pipelines, including one that accepts RGB directly; two heads using the same optical-flow adapter are only an initial step. Keep CPU and optional accelerators, causal video-only inference and route-disjoint data practices.

## Smallest end-to-end milestone

Use the official one-minute segment solely for a smoke test: decode frames and boot-time frame timestamps, synchronize verified sensor labels, extract frozen RAFT-Small flow, train a tiny CNN-GRU, reload the checkpoint, run video-only causal prediction, compare each channel with available reference, and export timestamped CSV. A single route cannot provide independent train/validation/test evaluation; smoke-test results are debugging evidence only. If the sample cannot establish a valid physical label or timestamp mapping, stop and document the blocker rather than invent one. Complete the essential vertical slice through phases 1-3, 5 and 6 before expanding data, tuning or building the viewer. Phase 4 independent evaluation follows the slice; phases 7-8 follow it. The numbered phases group work, not a strict execution order.

## Phase 0 - Planning and verification

- Objective: establish a reviewable, scientifically grounded roadmap.
- Scope/dependencies: constitution, repository inspection and current primary sources; no installation or training.
- Tasks: inventory resources and risks; record decisions, tests and open questions; review the plan with the user.
- Deliverables: these project documents and root instructions.
- Acceptance/validation: review links and upstream evidence, trace constitutional requirements to this plan, reconcile checklist counts. Approval is required before implementation. Completion: validated documentation and explicit approval.

## Phase 1 - Data and synchronization

- Objective: produce auditable aligned labels from a small sample. Depends on approved phase 0.
- Tasks: inspect actual official sample structure; obtain only the smallest official sample; check its size and storage first. Preserve original route IDs in a collision-safe mapping for Windows extraction; assess the upstream utility, which has legacy assumptions. Decode RGB HEVC in order and reconcile frame counts with dataset `global_pose/frame_times`; preserve raw measurements and boot-time timestamps. Detect missing, duplicate, nonmonotonic and corrupt records, segment boundaries and gaps. Verify accelerometer quantity, units, mounting and bias-corrected gyro against source and measured behavior; do not assert frame alignment from sign changes alone. Where justified transform forward/right/down to forward/left/up, recording calibration. Apply documented anti-alias filtering before downsampling where applicable, with gap and boundary policy and filtering delay; distinguish offline label processing from causal inference. No interpolation through long gaps. Generate provenance-rich frame records and reference plots. Split complete route IDs before windows, using training-only normalization, and retain a reproducible manifest.
- Deliverables: sample acquisition/import and preparation, metadata, diagnostics and route split.
- Acceptance/validation: deterministic fixtures exercise irregular timing, gaps, count mismatch, transforms, units, filtering and route/window isolation; compare actual sample timestamps and counts, preserve invalidity flags. One route is not an independent split. Completion: tests and sample inspection pass; unknown conventions remain explicitly blocked rather than silently labeled.

## Phase 2 - Optical flow

- Objective: obtain reproducible consecutive-frame motion features. Depends on phase 1 frame/timing validation.
- Tasks: select and verify an officially compatible PyTorch/Torchvision/Python build for each target, CPU first; optional CUDA and practical backends with explicit device override. Verify RAFT-Small checkpoint and its separate terms before acquiring weights; record identifier/hash and transform. Preserve aspect ratio at configurable initial 320 x 192, matching inference preprocessing and RAFT divisibility/minimum-size requirements. Define displacement and elapsed-time handling. Inspect flow visually and numerically. Optional lazy, chunked, configuration-keyed flow cache only if measured useful; estimate disk first, record precision and provenance, never cache trainable CNN features.
- Deliverables: flow extraction, diagnostics and optionally cache.
- Acceptance/validation: deterministic shape, preprocessing and time-interval checks plus an actual sample pair; no unverified backend claim. Completion: reproducible extraction and evidence documented.

## Phase 3 - Baselines and minimal training

- Objective: validate learning end to end. Depends on aligned labels and flow.
- Tasks: training-set mean, documented stationary/zero-angular baseline and flow-statistics regression; implement frozen RAFT - compact spatial CNN - unidirectional GRU - seven continuous outputs, latest-frame target, 16 frames/15 flows initially. Keep enough spatial geometry; reset state at route/sequence boundaries and define matching streaming/window behavior. Use train-only normalization, weighted Huber, AdamW and configurable seeds, precision, dimensions, batch/workers/device and early stopping. Save best/latest model, optimizer, split, config, normalization, model/weight identity and seed; support resume. Run forward/backward, tiny-subset overfit and checkpoint reload on the sample.
- Deliverables: baselines, model and reproducible training checkpoint.
- Acceptance/validation: shape/loss tests, finite gradients, checkpoint/resume equivalence and a documented loss reduction on a fixed tiny subset; not evidence of accuracy or generalization. Completion: actual tests and experiment results recorded.

## Phase 4 - Independent evaluation

- Objective: measure generalization and limitations. Depends on phases 1-3 and a justified multi-route subset; ask before large downloads or expensive training.
- Tasks: isolate routes before windows; fit statistics only on training routes; tune with validation only; lock final test, compare all baselines and model on identical routes. Report per-channel MAE, RMSE, signed bias, meaningful correlation, peak errors, error percentiles, lag and appropriate frequency analysis, in SI units and relevant motion regimes. Document uncertainty and sample counts; no test-set tuning.
- Deliverables: split manifest, experiment configuration, per-channel results and plots.
- Acceptance/validation: disjoint route and window audit, repeatable metrics and honest failed channels; road scenery may overlap even across routes. Completion: actual independent evaluation recorded without extrapolating beyond evidence.

## Phase 5 - Video-only inference

- Objective: causal inference without privileged measurements. Depends on phase 3 checkpoint; exercise in the first milestone.
- Tasks: accept HEVC, ordinary MP4 and image sequences with actual timestamps or explicitly supplied timing, describe timing provenance; use only RGB, timing and documented fixed calibration. Handle variable intervals, warm-up, missing frames, boundary resets, unsupported inputs and end of stream with explicit validity. Keep online preprocessing causal and consistent with training; load model normalization and restore SI units.
- Deliverables: simple local inference command.
- Acceptance/validation: perturb future frames and reference telemetry with no effect on earlier predictions; check batch/stream agreement under the declared state policy and frame alignment. Completion: checkpoint generates timestamped predictions without telemetry.

## Phase 6 - Export

- Objective: interoperable predictions. Depends on phase 5; CSV belongs to the first milestone.
- Tasks: export frame ID, time, seven SI channels and validity as CSV; provide schema/model/checkpoint, units, frames, gravity convention, camera assumptions, timing and frequency metadata. Add Parquet; JSON Lines only if useful. Optionally pair references for evaluation without importing them into inference.
- Deliverables: portable export and metadata.
- Acceptance/validation: round-trip schema, timestamps, invalid/warm-up rows, numeric units and alignment; consumption does not require PyTorch. Completion: actual sample output validated.

## Phase 7 - Synchronized viewer

- Objective: inspect model errors with video, after the pipeline works. Depends on phases 4-6.
- Tasks: use one simple local framework to open recording and predictions, show time/frame and all predicted/reference channels, instantaneous error and per-channel metrics; synchronized plots, play/pause, frame stepping, scrub and signal selection.
- Deliverables: functional local viewer.
- Acceptance/validation: manual checks of frame/time/plot alignment, missing reference and controls on a recorded sample. Completion: checks documented.

## Phase 8 - Reproducibility and portability

- Objective: deliver a usable, honestly evaluated project. Depends on preceding phases.
- Tasks: document native Windows and Linux setup in isolated environments, supported combinations and CLI; check CPU and available CUDA execution and optional backends without mandating them. Run focused fixture tests without large downloads, measure actual optical-flow, CNN-GRU and end-to-end latency/throughput and CPU/accelerator memory, recording device and settings. Record installation, model, split, storage, seeds, limitations and reproducibility instructions; exclude large data, caches and checkpoints from version control.
- Deliverables: tested commands, setup and measured reports.
- Acceptance/validation: clean environment smoke tests on available platforms; unavailable platforms marked untested, not passed. Completion: evidence-backed functional and scientific outcomes reported separately.

## Scientific risks and gates

Monocular metric scale requires learned priors or calibration; video may not expose high-frequency vibration (20 Hz sampling has nominal 10 Hz Nyquist), vertical motion, or small roll/pitch. Highway scenery, car/mount differences and correlated routes limit generalization. Specific force includes gravity only if verified; do not invent gravity-free acceleration or a stationary reference. Dataset timestamps share boot-time according to the README, but actual alignment, clock resets, label latency and filter delay must be checked. Distant train/test routes can share scenery. A functional pipeline or low smoke-test loss does not establish accuracy. Camera pose is optional metadata, never an inference input. Initial reference metrics establish feasibility; no accuracy threshold is promised before observing data.

## Requirement coverage

Dataset acquisition, extraction, frames, coordinates and synchronization: phase 1; RAFT/cache: 2; model, baselines, loss, resume and smoke test: 3; route-safe evaluation and limitations: 4; causal supported inputs: 5; independent file export: 6; viewer controls: 7; native setup, device/resource configuration, reproducibility, tests and benchmarks: 8. The initial vertical slice invokes 1-3 and 5-6 before multi-route expansion. Optional orientation, velocity, uncertainty, UDP and OpenVO remain deferred until justified.

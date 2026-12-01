# Progress

Updated: 2026-12-01. Current phase: 1 — data; preliminary work also exists in phases 3, 4 and 6. Current tasks: P1-T05–T07 physical-convention verification, alignment and route-safe splits.

Counting method: completed and validated `[x]` tasks / all persistent checklist tasks, including blocked, in-progress and deferred tasks; each task counts equally, with no weighting for size. Phase percentage uses the same method for that phase. Round to one decimal. Additions/removals change the denominator and must be reported here with the reason and prior/new totals; retain retired IDs. Implemented functionality alone is not completion. Initial baseline scope: 31 tasks, no prior denominator or scope changes.

Overall validated progress: **15/35 = 42.9%**. Phase 1: **4/8 = 50.0%**. Framework-first work: **4/4 = 100.0%**, for the documented RGB/flow interfaces on the tested Windows environment.

Scope change: on 2026-12-01 the user clarified that a reusable model/pipeline framework is the immediate goal. Four persistent tasks PF-T01–T04 were added for that goal, increasing the denominator from 31 to 35. The original scientific tasks remain tracked and must not be presented as complete. Flow and RGB adapters now pass synthetic checks; arbitrary model inputs and custom multi-stage adapters remain unfinished.

| Phase | Validated / total | Percent |
|---|---:|---:|
| 0 Planning | 4/4 | 100.0% |
| 1 Data | 4/8 | 50.0% |
| 2 Flow | 0/3 | 0.0% |
| 3 Baselines/training | 2/4 | 50.0% |
| 4 Independent evaluation | 0/3 | 0.0% |
| 5 Inference | 0/2 | 0.0% |
| 6 Export | 1/2 | 50.0% |
| 7 Viewer | 0/1 | 0.0% |
| 8 Reproducibility | 0/4 | 0.0% |

Completed: PF-T01–T04, P0-T01–T04, P1-T01, P1-T03–T04, P1-T08, P3-T01–T02 and P6-T02. Remaining: 20 tasks: four not started, fourteen in progress, one blocked and one deferred. P1-T02 needs an actual chunk ZIP. P2-T01 remains blocked on pretrained-weight terms; CUDA execution is verified on the current machine. Deferred: P8-T04 optional extensions. Real-label preparation, trained model accuracy, real-recording viewer checks and Linux validation remain incomplete.

Latest validation: 42 tests passed, including synthetic flow-cache gap checks, CPU and CUDA training resume, video-to-CSV streaming, coordinate rotations, input timing and frame-ID preservation. A locally repacked sample ZIP round-tripped all 40 files with matching hashes. An untrained RAFT model produced and cached two finite sample-frame transitions on CUDA. The sample's corrected gyro exactly equals uncalibrated gyro minus its recorded bias; see VALIDATION.md. Provisional alignment generated 1,177 valid rows of 1,200. Known issues: accelerometer convention, mounting, timing offsets, real chunk extraction, corruption detection and pretrained checkpoint terms remain unverified. Single-route smoke test cannot measure generalization. No real-data trained model or measured accuracy/performance exists.

Latest implementation update: P1-T03 is complete for sample decoding, timestamp reconciliation, and tested flagged-corrupt/truncated inputs; decoder error concealment can still evade detection. P1-T08 is complete: a seven-channel raw-versus-filtered sample plot and timing statistics were generated and inspected, with physical-convention and alignment limits explicitly preserved. P1-T06 has a label-preparation command with explicit calibration, clock offsets and input provenance; its physical assumptions remain independently unverified. P3-T01 is validated on synthetic held-out windows. P4-T02 has a comparison command but still requires actual user-run training and locked-test evaluation. P5-T02 accepts timed image directories at the prediction command. The full 53-test suite passed on Windows; the cache and prediction commands have not been exercised end to end with real pretrained weights and verified labels. The count is now 10/31.

The user will run real dataset training after the project is finalized. Do not launch it during development; synthetic tests remain appropriate. Independent test-set results and real-data accuracy therefore require a later user-run experiment. Next: verify P1-T05 measurement/mounting/timing and P2-T01 weight terms, and complete the remaining pipeline and evaluations without claiming unsupported results. Validate P1-T02 using an official ZIP when available; a large official download still requires user approval.

Latest P1-T05 investigation: a gap-aware speed-derivative/accelerometer comparison was added and run on the sample. Sensor X has correlation 0.7598 at zero lag; the largest absolute correlation in the tested ±1 s range is 0.8149 at +0.20 s, defined as comparing acceleration at `t + lag` to speed derivative at `t`. This does not independently establish a sensor/video delay or mounting: CAN latency, filtering, gravity, slopes and other motion are confounders. The 56-test suite passed on Windows. Official sources still do not conclusively settle the processed accelerometer convention or pretrained weight terms; 10/31 tasks remain validated.

Earlier 60-test framework update: `flow_gru` and `flow_mean` shared the flow-window training, evaluation and streaming inference paths, with explicit model IDs and trusted plugins. At that stage the RGB adapter was not yet present; the later updates below supersede that limitation.

Earlier 64-test framework update: PF-T02 was completed for the original flow and direct RGB adapters, including bounded frame caching and causal preprocessing. The later delivery update below records the status of PF-T03–T04.

Latest delivery update: PF-T03–T04 are validated for the documented interfaces on Windows: an explicit user plugin composed two trainable stages and passed synthetic CLI training, resume, evaluation and prediction across processes; changed plugin source was rejected. CSV/Parquet export and a local viewer were implemented. Automated viewer checks exercised step, scrub, playback, reference matching and metrics with synthetic video; actual real-recording manual checks remain P7-T01. The 69-test suite passed on Windows CPU/CUDA. Linux, MPS, arbitrary new input adapters and model accuracy have not been validated; the RGB and flow interfaces accept trusted PyTorch models, not arbitrary binaries without adaptation.

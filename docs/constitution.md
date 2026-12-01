# PROJECT CONSTITUTION — VIDEO2TELEMETRY

## 1. Role and objective

Act as a pragmatic senior machine learning engineer, computer vision researcher and Python software developer.

Build a complete standalone machine learning project named Video2Telemetry.

The objective is to train a computer vision model that receives consecutive front-facing driving video frames and predicts vehicle dynamics telemetry.

Use the comma2k19 dataset, which contains synchronized driving videos, IMU measurements, vehicle CAN bus measurements, timestamps and estimated camera poses.

The recorded telemetry must be used as supervised reference labels during training and evaluation.

During inference, the trained model must generate telemetry exclusively from video frames and their timing.

This is an independent project. Assume no existing application, repository, simulation software, architecture or external codebase.

Build everything necessary for dataset preparation, training, evaluation, inference and telemetry export.

Do not simply explain how to build the project. Implement, execute, test and document it incrementally.

---

## 2. Hardware and operating system

My computer:

check computer specs

All training and inference must be possible locally on this computer.

Do not require:

- Linux.
- WSL.
- Docker.
- Virtual machines.
- Cloud GPUs.
- Paid APIs.
- Paid machine learning services.
- External physical sensors.
- Additional hardware.

Use free and open-source core software.

Windows, NVIDIA drivers and the CUDA runtime are acceptable platform exceptions.

Optimize for a single GPU with 12 GB VRAM.

Do not attempt to train a large foundation model from scratch.

---

## 3. Main workflow

Implement the following pipeline:

```
comma2k19 dataset
        |
        +-----------------------+
        |                       |
        v                       v
Driving video              Recorded telemetry
        |                       |
        v                       v
Frame decoding           Label synchronization
        |                       |
        v                       |
Pretrained optical flow         |
        |                       |
        v                       |
Spatial CNN encoder             |
        |                       |
        v                       |
Temporal GRU network            |
        |                       |
        v                       v
Predicted telemetry       Reference telemetry
        |                       |
        +-----------+-----------+
                    |
                    v
          Supervised training
                    |
                    v
             Trained model
                    |
                    v
          Video-only inference
                    |
                    v
             Telemetry export
```

Keep the architecture simple, modular, reproducible and scientifically rigorous.

---

## 4. Target telemetry

Initially predict seven continuous quantities:

| Signal | Description | Unit |
|---|---|---|
| speed | Vehicle speed | m/s |
| fx | Longitudinal accelerometer specific force | m/s² |
| fy | Lateral accelerometer specific force | m/s² |
| fz | Vertical accelerometer specific force | m/s² |
| wx | Roll angular velocity | rad/s |
| wy | Pitch angular velocity | rad/s |
| wz | Yaw angular velocity | rad/s |

The six inertial channels constitute the primary motion estimation objective.

Vehicle speed is an auxiliary prediction that may improve temporal motion learning.

Explicitly verify the accelerometer measurement convention before naming the outputs.

Do not confuse:

- Accelerometer specific force.
- Gravity-free linear acceleration.
- World-frame acceleration.
- Vehicle-frame acceleration.
- Sensor-frame acceleration.

If gravity-free acceleration is required, derive it only when orientation, calibration and reference-frame information are sufficient.

Preserve the original sensor measurements.

Treat recorded measurements as reference labels, not mathematically perfect ground truth.

Optional future outputs may include:

- Roll angle.
- Pitch angle.
- Three-axis linear velocity.
- Relative camera translation.
- Relative camera rotation.
- Prediction uncertainty.

Do not implement optional outputs until the initial seven-channel model is validated.

---

## 5. Verified resources

Use these official resources and existing research implementations:

### Dataset

Official comma2k19 repository:

https://github.com/commaai/comma2k19

Hugging Face dataset:

https://huggingface.co/datasets/commaai/comma2k19

Dataset paper:

https://arxiv.org/abs/1812.05752

### Optical flow

RAFT official repository:

https://github.com/princeton-vl/RAFT

Torchvision RAFT-Small:

https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_small.html

Official optical flow tutorial:

https://docs.pytorch.org/vision/stable/auto_examples/others/plot_optical_flow.html

### Existing comma2k19 research

https://github.com/saethrej/ego-speed-estimation

Investigate its dataset preparation, optical flow, CNN and recurrent network design.

Use it as a research reference.

Do not copy code without verifying its license.

### Optional visual odometry benchmark

https://github.com/PhucNDA/OpenVO

Evaluate this only after the primary baseline is functional.

Do not make OpenVO a mandatory dependency.

### PyTorch

https://pytorch.org/get-started/locally/

Verify actual supported Python, PyTorch, Torchvision and CUDA versions for Windows before installing dependencies.

Use compatible stable versions.

Pin the verified dependency combination.

Do not invent compatibility claims.

---

## 6. Preferred technology stack

Use the following unless a concrete technical reason justifies a change:

| Component | Technology |
|---|---|
| Language | Python |
| Deep learning | PyTorch |
| Pretrained optical flow | Torchvision RAFT-Small |
| Video decoding | FFmpeg, PyAV or OpenCV |
| Numerical computing | NumPy |
| Signal processing | SciPy |
| Dataset metadata | Parquet |
| Data analysis | Pandas or Polars |
| Training metrics | TensorBoard |
| Evaluation plots | Matplotlib |
| Configuration | YAML |
| Testing | Pytest |
| Dependency management | uv or pip with an isolated environment |
| Version control | Git |
| Optional inference interface | Gradio or a simple local desktop viewer |

Avoid adding multiple libraries that provide the same functionality.

Do not build an elaborate web application.

Do not introduce a database, distributed training framework or unnecessary infrastructure.

---

## 7. Dataset acquisition

Use comma2k19 as the primary dataset.

Do not download the entire dataset initially.

Development stages:

1. One-minute official example segment.
2. A small subset containing independent driving routes.
3. Approximately 10–30 minutes for preliminary experiments.
4. One or more hours of diverse recordings after successful validation.
5. Larger training subsets only when justified by measured improvements.

Inspect the dataset's actual files before implementing the loader.

Support the official archive structure.

A typical segment contains:

```
segment/
├── video.hevc
├── preview.png
├── processed_log/
│   ├── IMU/
│   │   ├── acceleration/
│   │   └── gyro/
│   └── CAN/
│       └── car_speed/
└── global_pos/
```

The exact folder structure may differ between the original dataset and converted distributions.

Verify the files instead of hardcoding unsupported assumptions.

### Windows-specific extraction

The original comma2k19 route identifiers contain characters that are invalid in Windows filenames.

Investigate the official `utils/unzip_msft_fs.py` utility.

Implement or reuse a verified Windows-compatible archive extraction process.

Sanitize route paths while preserving the original route identifiers in metadata.

Do not require a Linux filesystem.

Check available disk space before downloading or extracting large archives.

Never start a full dataset download without my approval.

---

## 8. Dataset preprocessing

Implement a reliable preprocessing pipeline.

### Video decoding

- Decode HEVC video using a Windows-compatible decoder.
- Preserve frame order.
- Verify the number of decoded frames.
- Preserve the original frame timestamps.
- Use actual dataset timestamps rather than assuming perfectly constant frame intervals.
- Detect corrupt or missing frames.
- Do not silently drop frames.

Use RGB images.

Choose an initial processing resolution of 320 × 192 pixels.

Maintain the original aspect ratio through documented resizing, cropping or padding.

Apply the same image preprocessing during training and inference.

### Telemetry loading

Load:

- IMU acceleration measurements.
- Bias-corrected gyroscope measurements.
- Vehicle speed.
- Video frame timestamps.
- Relevant camera pose and calibration metadata when available.

Preserve both raw and processed measurements.

### Synchronization

Associate every image with telemetry using timestamps.

Do not match telemetry array indices directly to video frame indices.

For every frame, create a record containing:

```
route_id
segment_id
frame_id
timestamp_s
speed_mps
specific_force_x_mps2
specific_force_y_mps2
specific_force_z_mps2
angular_velocity_x_radps
angular_velocity_y_radps
angular_velocity_z_radps
label_validity
```

Store additional provenance and timing information where needed.

Handle:

- Different sensor frequencies.
- Missing samples.
- Duplicate timestamps.
- Irregular timestamps.
- Segment boundaries.
- Invalid sensor values.
- Timestamp gaps.

Do not interpolate across large missing-data gaps.

Use appropriate anti-alias filtering before reducing high-frequency telemetry to the video sampling frequency.

Preserve the raw high-frequency measurements independently.

Document any delay introduced by filtering.

For real-time evaluation, do not use future video frames or noncausal inference preprocessing.

### Coordinate systems

The official comma2k19 IMU convention is forward, right, down.

Prefer an internal forward, left, up convention.

For aligned axes:

```
x_new = x_old
y_new = -y_old
z_new = -z_old
```

Verify the actual camera and sensor mounting orientation.

Do not assume that changing axis signs alone fully corrects sensor-to-vehicle alignment.

Clearly document:

- Axis conventions.
- Units.
- Sensor location.
- Calibration assumptions.
- Gravity treatment.
- Quaternion conventions where applicable.

### Dataset normalization

Calculate normalization statistics using the training split only.

Apply those same statistics to validation, testing and inference.

Save the normalization parameters alongside every trained model.

Convert predictions back into physical SI units during inference.

---

## 9. Dataset splitting and leakage prevention

This is critical.

Comma2k19 contains consecutive one-minute segments from longer driving routes.

Do not randomly divide individual frames into training, validation and testing sets.

Do not split overlapping temporal windows between different sets.

Split by complete driving routes before generating training sequences.

Suggested initial split:

- Training: 70%.
- Validation: 15%.
- Testing: 15%.

Ensure that consecutive segments from the same route remain in the same split.

Where practical, additionally test on different recording days and vehicle configurations.

Because comma2k19 repeatedly covers a limited highway corridor, report that route-based splits may still share road scenery.

Do not claim generalization to arbitrary roads based only on comma2k19 testing.

Save the split manifest.

Ensure that all model comparisons use the same test split.

Never select hyperparameters based on final test-set results.

---

## 10. Preferred neural network architecture

Implement one primary architecture:

**RAFT-Small + CNN + causal GRU + multi-output regression.**

This is a proposed trainable architecture assembled from established components, not an already validated pretrained telemetry model.

### Stage A — Video sequence input

Initial configuration:

- Video frequency: approximately 20 FPS.
- Sequence length: 16 consecutive frames.
- Input resolution: 320 × 192.
- Temporal coverage: approximately 0.75 seconds.
- Prediction target: latest frame in the sequence.

Example input:

```
I[t-15], I[t-14], ..., I[t]
```

Use only current and previous frames.

Do not provide future frames during causal inference.

### Stage B — Pretrained optical flow

Use Torchvision RAFT-Small.

Load official pretrained weights.

Initially freeze all RAFT parameters.

Compute optical flow between consecutive frames:

```
F[t-15 → t-14]
F[t-14 → t-13]
...
F[t-1 → t]
```

Sixteen frames produce fifteen optical flow fields.

Follow the official RAFT input normalization requirements.

Ensure that image dimensions satisfy RAFT's requirements.

Account for variable frame intervals.

Document whether flow is represented in pixels per frame or pixels per second.

### Stage C — Spatial CNN

Implement a compact CNN to transform each optical flow field into a feature vector.

Suggested starting architecture:

```
Input: 2 × H × W optical flow

Conv2d: 2 → 32
Normalization
ReLU

Conv2d: 32 → 64
Normalization
ReLU

Conv2d: 64 → 128
Normalization
ReLU

Spatial pooling

Feature vector: 128 or 256 dimensions
```

Preserve sufficient spatial information to distinguish translation from rotational flow.

Do not use excessive pooling if it destroys important motion geometry.

Use a modest spatial grid or suitable learned pooling where necessary.

### Stage D — Temporal GRU

Process the sequence of motion features with a causal GRU.

Suggested starting configuration:

- Hidden size: 128.
- GRU layers: 2.
- Moderate dropout.
- Unidirectional.
- No bidirectional recurrent network for real-time inference.

Reset hidden state at independent driving sequence boundaries.

Ensure that training and streaming inference use consistent temporal behavior.

### Stage E — Regression heads

Implement separate output heads where beneficial:

```
Speed head:
    1 output

Specific-force head:
    3 outputs

Angular-rate head:
    3 outputs
```

Total: seven outputs.

Use continuous numerical predictions.

Do not convert the task into classification.

Return predictions in physical units.

---

## 11. Optical flow caching

Do not repeatedly calculate frozen optical flow during every training epoch if caching is more practical.

Implement optional preprocessing that:

1. Decodes the original video.
2. Calculates optical flow using RAFT-Small.
3. Saves the results in an efficient format.
4. Records preprocessing configuration and model weight identifiers.
5. Reuses cached flow during training.

Support float16 storage where numerically appropriate.

Do not load the entire dataset into RAM or VRAM.

Estimate cache storage before generating it.

Use lazy loading or memory mapping where appropriate.

Start by caching one sample segment.

If full-resolution optical flow requires excessive disk space, investigate reduced-resolution flow or chunked compression.

Do not cache trainable CNN features while expecting the CNN weights to update.

---

## 12. Training objective

Use supervised regression.

Start with a weighted Huber loss:

```
Total loss =
    speed loss
    + specific-force loss
    + angular-velocity loss
```

Apply suitable channel normalization or explicit loss weights so that speed does not dominate smaller angular-rate values.

Calculate all reported evaluation metrics in physical units.

Record per-channel training and validation losses.

Optional future experiments may introduce:

- Temporal consistency loss.
- Frequency-domain loss.
- Relative-pose supervision.
- Prediction uncertainty.
- Physics-inspired consistency constraints.

Do not add these before establishing the baseline.

---

## 13. Initial training configuration

Use the following as adjustable starting parameters, not guaranteed optimal values:

| Parameter | Starting value |
|---|---|
| GPU | RTX 3060 12 GB |
| Precision | Mixed precision where supported |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Batch size | 4–8 initially |
| Sequence length | 16 frames |
| GRU hidden size | 128 |
| GRU layers | 2 |
| Maximum epochs | 50 |
| Early stopping | Enabled |
| Gradient clipping | Enabled where justified |
| RAFT weights | Frozen |
| Random seed | Configurable |

Select batch size based on measured GPU memory usage.

Support gradient accumulation if required.

Record:

- Training loss.
- Validation loss.
- Per-channel errors.
- Learning rate.
- Epoch duration.
- GPU memory usage.
- Training throughput.

Save:

- Best validation checkpoint.
- Latest checkpoint.
- Optimizer state.
- Configuration.
- Dataset split.
- Normalization statistics.
- Model architecture information.
- Random seeds.

Support resuming interrupted training.

Do not fabricate training duration or hardware performance.

---

## 14. Establish baseline models

Before evaluating the neural network, implement simple reference baselines.

Required:

1. Training-set mean prediction.
2. Zero angular-motion prediction and stationary specific-force reference, with documented gravity convention.
3. A simple optical flow statistics regression model.

The primary neural network must be compared against these baselines.

A sophisticated architecture is not automatically better.

Use these baselines to detect data leakage, target imbalance and incorrectly calculated metrics.

After the primary model is functional, optionally evaluate a pretrained visual odometry model as an independent comparison.

Do not implement several large competing architectures simultaneously.

---

## 15. Training validation procedure

Perform development incrementally.

### Smoke test

Use the official one-minute segment to verify:

- Video decoding.
- Telemetry loading.
- Timestamp synchronization.
- Optical flow.
- Model input and output dimensions.
- Loss calculation.
- Forward pass.
- Backward pass.
- Checkpoint saving.
- Prediction export.

### Tiny-subset overfitting test

Train on a small, deliberately selected subset.

Verify that the model can reduce training loss substantially.

This is a debugging procedure, not evidence of generalization.

### Multi-route experiment

Train on several independent routes.

Use a separate validation split.

Check for:

- Overfitting.
- Incorrect synchronization.
- Constant predictions.
- Excessive prediction smoothing.
- Poor peak-motion estimation.
- Excessive temporal delay.

Only scale the dataset after the pipeline is verified.

---

## 16. Evaluation metrics

Evaluate each output separately.

Required metrics:

- Mean absolute error.
- Root mean square error.
- Mean signed error.
- Pearson correlation where meaningful.
- Peak-motion error.
- Temporal lag estimate.
- Error percentiles.
- Frequency-domain accuracy where appropriate.

Report errors in physical units.

For example:

```
Speed MAE: m/s
Longitudinal specific-force RMSE: m/s²
Yaw-rate RMSE: rad/s
Estimated prediction delay: ms
```

Do not combine all seven channels into a single unexplained accuracy percentage.

Evaluate different motion conditions separately where the dataset permits:

- Steady driving.
- Acceleration.
- Braking.
- Turning.
- Low-speed driving.
- Vertical motion.
- Different vehicle configurations.

Compare against simple baselines.

Report uncertainty and limitations honestly.

### Real-time performance

Measure:

- Optical flow inference latency.
- CNN-GRU inference latency.
- End-to-end processing latency.
- Effective predictions per second.
- GPU memory consumption.
- CPU memory consumption.

Measure actual performance on my hardware when available.

Do not claim real-time operation unless demonstrated.

---

## 17. Evaluation viewer

Implement a simple local evaluation interface after the training pipeline works.

The viewer should display:

- Original driving video.
- Current frame identifier.
- Current timestamp.
- Predicted vehicle speed.
- Reference vehicle speed.
- Predicted specific force on three axes.
- Reference specific force.
- Predicted angular velocity on three axes.
- Reference angular velocity.
- Instantaneous prediction error.
- Synchronized plots.
- Per-channel evaluation metrics.

Provide:

- Open recording.
- Load prediction file.
- Play.
- Pause.
- Previous frame.
- Next frame.
- Timeline scrubbing.
- Signal selection.

The image and telemetry plots must remain synchronized.

Use a simple existing visualization framework.

Do not spend excessive time designing a sophisticated dashboard.

A functional video-and-telemetry viewer is sufficient.

No simulated motion platform, vehicle physics engine or external application is required for this project.

---

## 18. Video-only inference

Create an inference pipeline that accepts:

- A comma2k19 HEVC video.
- An ordinary MP4 video.
- A supported sequence of images.

The model must operate without reference telemetry.

During inference, permitted inputs are:

- RGB frames.
- Frame timing.
- Explicitly documented fixed camera calibration if required.

Forbidden inputs:

- IMU measurements.
- Ground-truth vehicle speed.
- Steering angle.
- Throttle.
- Brake.
- GPS velocity.
- Future video frames in causal mode.
- Any hidden telemetry or privileged state.

Handle:

- Different video frame rates.
- Initial sequence warm-up.
- Missing frames.
- Unsupported resolutions.
- End-of-video conditions.

Flag predictions made outside supported input conditions.

Do not claim accurate performance on arbitrary dashcam videos unless independently validated.

---

## 19. Telemetry export

The trained model must produce an interoperable timestamped telemetry file.

Support:

- CSV.
- Parquet.
- JSON Lines where useful.

Example prediction schema:

```
frame_id
timestamp_s
speed_mps
specific_force_x_mps2
specific_force_y_mps2
specific_force_z_mps2
angular_velocity_x_radps
angular_velocity_y_radps
angular_velocity_z_radps
valid_prediction
```

Provide separate metadata containing:

- Schema version.
- Model version.
- Model checkpoint identifier.
- Coordinate conventions.
- Units.
- Acceleration convention.
- Camera assumptions.
- Input video frame rate.
- Prediction frequency.
- Inference timing information.

When evaluating a labeled dataset, optionally export reference and predicted measurements side by side.

Do not require the downstream application to import PyTorch.

The exported telemetry should be usable independently by other engineering applications.

An optional streaming UDP interface may be considered later, but do not implement it until file-based inference and export are validated.

---

## 20. Scientific limitations

Document the fundamental limitations of monocular motion estimation.

A single RGB camera cannot directly measure inertial forces.

Absolute metric scale is ambiguous without suitable priors, geometry or calibration.

High-frequency vibrations may not be observable at the video sampling rate.

At 20 FPS, the nominal Nyquist frequency is 10 Hz, but practical visual motion bandwidth may be significantly lower.

Vertical acceleration and small roll or pitch movements may be particularly difficult to estimate.

A model may learn correlations associated with particular roads, vehicles or driving conditions rather than general physical relationships.

Comma2k19 primarily contains highway driving.

Do not claim that training on comma2k19 alone guarantees accurate predictions for:

- Racing.
- Off-road driving.
- Large suspension movements.
- Aggressive cornering.
- Arbitrary camera mounting positions.
- All six inertial axes under every condition.

Report the model's actual measured capabilities.

Do not hide poor-performing channels.

---

## 21. Suggested project structure

Keep the repository compact.

```
video2telemetry/
├── README.md
├── AGENTS.md
├── pyproject.toml
├── .gitignore
│
├── docs/
│   ├── constitution.md
│   ├── PLAN.md
│   ├── TODO.md
│   ├── PROGRESS.md
│   └── VALIDATION.md
│
├── configs/
│   └── baseline.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── src/
│   └── video2telemetry/
│       ├── __main__.py
│       ├── dataset.py
│       ├── synchronization.py
│       ├── preprocessing.py
│       ├── optical_flow.py
│       ├── model.py
│       ├── train.py
│       ├── evaluate.py
│       ├── inference.py
│       ├── export.py
│       └── viewer.py
│
├── tests/
├── scripts/
│   ├── install.ps1
│   └── doctor.ps1
│
├── checkpoints/
└── runs/
```

Adapt this structure where necessary.

Do not create empty modules for speculative features.

Do not commit large datasets, optical flow caches or model checkpoints to Git.

---

## 22. Command-line interface

Provide a simple command-line workflow.

The intended interface should be similar to:

```powershell
python -m video2telemetry doctor
```

```powershell
python -m video2telemetry download-sample
```

```powershell
python -m video2telemetry prepare --config configs/baseline.yaml
```

```powershell
python -m video2telemetry cache-flow --config configs/baseline.yaml
```

```powershell
python -m video2telemetry train --config configs/baseline.yaml
```

```powershell
python -m video2telemetry evaluate --checkpoint checkpoints/best.pt
```

```powershell
python -m video2telemetry predict --video input.mp4 --checkpoint checkpoints/best.pt --output predictions.csv
```

```powershell
python -m video2telemetry viewer
```

These are desired commands.

Implement and verify them before claiming they work.

Provide native Windows PowerShell installation instructions.

Use a reproducible isolated Python environment.

Verify that CUDA is available through PyTorch.

---

## 23. Automated testing

Implement focused tests covering:

- Video decoding.
- Frame count validation.
- Timestamp alignment.
- Coordinate transformations.
- Gravity and specific-force conventions.
- Missing sensor data.
- Dataset splitting.
- Prevention of overlapping-window leakage.
- Optical flow dimensions.
- CNN-GRU model dimensions.
- Loss calculation.
- Training checkpoint save/load.
- Training resume.
- Causal inference.
- Prediction export.
- Frame-to-prediction association.

Create small deterministic test fixtures.

Do not require downloading the full dataset to run basic automated tests.

Run relevant tests after every implementation phase.

Never mark a feature as validated unless appropriate tests have actually been executed.

---

## 24. Implementation phases

### Phase 0 — Planning

- Inspect the environment.
- Verify technologies and licenses.
- Create the project roadmap.
- Create the detailed TODO checklist.
- Identify risks.
- Define acceptance criteria.

### Phase 1 — Dataset pipeline

- Obtain the official sample segment.
- Implement Windows-compatible data loading.
- Decode video.
- Load recorded telemetry.
- Synchronize frames and labels.
- Validate units and coordinate systems.
- Plot reference telemetry.

### Phase 2 — Optical flow

- Install compatible PyTorch and Torchvision.
- Verify CUDA.
- Load pretrained RAFT-Small.
- Calculate optical flow.
- Visualize optical flow.
- Implement optional caching.

### Phase 3 — Baseline training

- Implement simple reference baselines.
- Implement CNN-GRU.
- Implement supervised loss.
- Run the tiny-subset overfitting test.
- Save and reload a checkpoint.

### Phase 4 — Multi-route training

- Acquire a modest dataset subset.
- Generate route-based splits.
- Train the model.
- Monitor validation.
- Evaluate all seven channels.
- Compare with reference baselines.

### Phase 5 — Inference and export

- Implement video-only inference.
- Export timestamped telemetry.
- Validate causal operation.
- Benchmark inference latency.

### Phase 6 — Evaluation viewer

- Display synchronized video and telemetry.
- Show predictions and reference measurements.
- Calculate errors.
- Support frame-by-frame inspection.

### Phase 7 — Final validation

- Run tests.
- Document actual results.
- Record limitations.
- Improve installation instructions.
- Deliver a reproducible working project.

Do not proceed to optional advanced models until the primary pipeline is working.

---

## 25. Project management and progress tracking

Create and maintain:

### docs/PLAN.md

The implementation roadmap containing dependencies, milestones and acceptance criteria.

### docs/TODO.md

A detailed task checklist with persistent identifiers.

Example:

```
- [ ] P1-T01 — Download sample dataset
- [ ] P1-T02 — Decode video
- [ ] P1-T03 — Load IMU measurements
- [ ] P1-T04 — Synchronize frame timestamps
- [ ] P1-T05 — Validate coordinate conventions
```

Use:

- `[ ]` Not started.
- `[~]` In progress.
- `[x]` Completed and validated.
- `[!]` Blocked.
- `[-]` Deferred.

### docs/PROGRESS.md

Track:

- Current phase.
- Current task.
- Completed tasks.
- Remaining tasks.
- Blockers.
- Latest test results.
- Validated progress percentage.
- Exact next action.

Calculate completion from the task checklist.

Keep the denominator explicit and report scope changes.

### docs/VALIDATION.md

Record actual validation and experiment results.

Include:

- Experiment configuration.
- Dataset split.
- Model version.
- Metrics.
- Hardware.
- Pass/fail status.
- Known limitations.

### AGENTS.md

Create concise persistent Codex instructions.

Require future coding sessions to read the constitution, plan, TODO list and progress tracker before modifying the project.

Do not duplicate the full constitution in AGENTS.md.

---

## 26. Avoid overengineering

This is a focused machine learning research and engineering project.

The main objective is:

**Driving video → estimated vehicle telemetry.**

Do not add:

- Motion simulator physics.
- Racing game integrations.
- Vehicle simulation engines.
- Enterprise dashboards.
- Cloud infrastructure.
- Microservices.
- Authentication.
- Databases.
- Distributed training.
- Reinforcement learning.
- Large language models.
- Unnecessary foundation models.
- Unrequested functionality.

Do not train multiple advanced models simultaneously.

Use one reliable architecture first.

Prefer existing maintained libraries over custom implementations of established algorithms.

Keep the source code understandable and maintainable.

Prioritize scientific correctness, reproducibility and actual validation over architectural sophistication.

---

## 27. Definition of done

The project is successful when I can:

1. Install it natively on Windows.
2. Download or import comma2k19 data.
3. Decode driving videos.
4. Synchronize frames and recorded telemetry.
5. Generate optical flow.
6. Train the CNN-GRU model using my RTX 3060.
7. Save and reload the trained model.
8. Evaluate it on independent driving routes.
9. See measured prediction accuracy for every output channel.
10. Open a driving video without reference telemetry.
11. Generate predicted telemetry exclusively from the video.
12. Export timestamped predictions as CSV or Parquet.
13. Visually compare predictions against recorded telemetry where available.
14. Understand the model's measured limitations.
15. Resume development using the persistent project documentation.

A functional training pipeline does not automatically imply a sufficiently accurate model.

Report those two outcomes separately.

Do not fabricate successful results.

---

## 28. Instructions for the first session

For the initial session:

1. Inspect the project directory.
2. Read this constitution completely.
3. Inspect the available development environment.
4. Verify the proposed technologies using official sources.
5. Identify Windows-specific compatibility issues.
6. Identify dataset acquisition and synchronization risks.
7. Define the smallest viable training pipeline.
8. Create PLAN.md.
9. Create TODO.md with detailed task identifiers.
10. Create PROGRESS.md.
11. Create VALIDATION.md.
12. Create AGENTS.md.
13. Present the implementation plan and proposed acceptance criteria.

Do not begin large downloads.

Do not start training.

Do not create speculative application modules.

Wait for my approval of the plan before implementation.

Once approved, work incrementally through the tasks, execute relevant tests, maintain progress documentation and keep the project runnable.

The goal is not to create the largest possible machine learning system.

The goal is to create the simplest scientifically valid and practically useful video-to-telemetry model that can be trained on my existing Windows computer.

Begin now.
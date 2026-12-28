Computer Vision Systems
A project-based course in ML engineering

You have already trained models, handled COCO annotations, built an OpenCV loop and exposed
tools through MCP. This course starts where those projects get difficult. Each unit gives you
a decision to make and evidence you can use to defend it. The implementation is yours.

Course map · Opening puzzle · Capstone · Research notebook · Progress · Answer key
Course map
Unit	Medium project	Focus
1. Computer vision evaluation	The person detector audit	Count errors
2. Automated ML experimentation	The EMNIST experiment bench	Test a claim
3. Model profiling	The live video latency study	Trace latency
4. Inference deployment	The Jetson release decision	Verify export
5. GPU programming	The preprocessing kernel trial	Measure fusion
6. Distributed training infrastructure	The recoverable training queue	Recover jobs
7. Research automation	The gameplay highlight study	Test a paper
8. Agent orchestration	The experiment operator	Audit an agent
How to use this course
Choose your scope
A mini project should settle one question. Give it one to three focused sessions. A medium
project combines the ideas into one usable tool or study. Allow several weeks when needed.
Read the linked sections when a question arises.
Work in two passes
On a first pass, solve the smallest version you can test by hand. On a later pass, change the
data, hardware or assumption. If you can predict what will break and explain the evidence,
move on. Skip familiar minis you can already defend.
Keep ownership
Choose the interface, architecture, data structures and tests. Use a blank repository or adapt
your own code. If you use AI, ask for counterexamples, a design critique or an oral exam after
you have made your own prediction.
Hardware
Use the RTX 5070 for training and profiling. Keep your current Windows environment for
familiar work. For upstream Triton, use Linux or check CUDA under WSL2 in a separate
environment. Use CPU workers for distributed semantics. Reserve the Jetson for target-specific
tests.
- Upstream Triton compatibility
- CUDA on WSL
- PyTorch backends
- JetPack archive
Opening puzzle
Which of these predictions would you trust?

A and B each contain one person. C is empty. Each true box is 20 by 20 pixels. Predictions
have the same size. A shift is horizontal. A detection can match only one person in its own
frame, and each person can match once. Process higher scores first. No crowd or ignored boxes.
Frame	Confidence	Prediction
A	0.95	Exact match
A	0.85	Shifted 2 pixels right
B	0.70	Shifted 5 pixels right
C	0.90	Prediction on an empty frame
Keep scores of at least 0.80 and require IoU of at least 0.50.
1. How many correct detections, extra detections and missed people remain?
2. What changes at a score cutoff of 0.65?
3. What happens if you then require IoU of 0.75?
IoU is the shared area divided by the combined area, counting the overlap once. Sketch the
boxes before opening a library.

Check your reasoning in the answer key.
1. Computer vision evaluation
Faster R-CNN / COCO / FiftyOne

Can you trust your detector's score?

An alert system can interrupt you ten times for one passerby. A detection benchmark counts
boxes in individual images. Start by deciding what counts as a success in each setting.
Predict first

At a fixed confidence cutoff, can a detector return exactly as many boxes as there are
people and still have zero recall?

Mini project 1A — Four boxes, two people
Concepts — One-to-one matching, intersection over union (IoU), confidence order, precision
and recall.

Build a tiny evaluator for the opening puzzle. Vary the score cutoff independently of the
overlap rule. Invent an example where the number of predicted boxes equals the number of
people but recall is zero.

Evidence — Keep a hand-scored match ledger and a case that would expose a mistake in the
matching logic.

Reading
- COCO evaluation / AP and AR
- COCOeval / evaluateImg
Mini project 1B — The score disagreement
Concepts — Box formats, precision-recall curves, interpolation, AP50, AP75, COCO AP and
detection limits.

Build a comparison tool for saved predictions. Reconcile your simple metric with TorchMetrics
under matching assumptions. Investigate how a high prefilter, a duplicate or a box-format
error changes the results. Scope your own metric to one class and ordinary boxes.

Evidence — Keep a precision-recall plot and an explanation of one disagreement. State
which COCO rules your version omits.

Reading
- TorchMetrics / inputs and outputs
- COCOeval / accumulate
Mini project 1C — The missing negatives
Concepts — Sampling bias, failure slices, annotation quality, grouped splits and
denominators.

Make a FiftyOne view that helps you find missed distant people, duplicate boxes and false
alarms on empty scenes. Compare a person-only image subset with a sample that includes empty
frames. Inspect suspicious labels yourself.

Evidence — Keep an error gallery with counts for each slice. Flag any cases where the
annotation deserves review.

Reading
- FiftyOne / evaluating detections
- scikit-learn / grouped splits
Medium project — The person detector audit
Choose an operating point for your camera that you could defend to someone who has to live
with its alerts.

Use a frozen detector, a manageable labeled COCO validation subset and a handful of separate,
consented or staged video sessions. A few hundred images are plenty for development. Use the
labeled validation split for practice. Keep whole camera sessions apart for a final check.
Core idea
Precision asks what fraction of reported boxes were right. Recall asks what fraction of
labeled people you found. Average precision summarizes a ranking across operating points.
COCO's main AP also averages over ten overlap thresholds from 0.50 to 0.95.
Evidence to produce
- [ ] Write an evaluation brief with a missed-person cost, a nuisance-alert budget and a rule
  for when two boxes over time belong to one event. Define the time span during which an
  alert counts.
- [ ] Compare two thresholds on identical saved predictions. Show AP on the ranked predictions
  and precision and recall at each cutoff. Give the event evaluator its own labels,
  including intervals with no people.
- [ ] Choose one setting on development sessions. Report missed events, false alerts per hour,
  counts and total duration on the held-out sessions. A short recording cannot establish a
  reliable daily false alarm rate.
Stress test
One empty frame has a high-confidence detection. Repeat that frame for ten seconds. Predict
the effect on box counts and alert counts under your event rule. Change the rule and see which
conclusions reverse.
Defend your result
- Why could a model with higher average precision wake you up more often?
- What does an empty image contribute?
- How would you tell an annotation problem from a genuine model mistake?
Transfer
Transfer the same idea to your highlight finder. If five overlapping clips contain one great
play, how many useful recommendations did you make?

Keep the predictions, image IDs, split manifest and error gallery. They become the regression
set for deployment.
- TIDE / error taxonomy
Course map · Unit 1 answer · Next unit
2. Automated ML experimentation
EMNIST Letters / MLflow / Optuna / W&B

Did the experiment actually help?

Your letters classifier makes a cheap laboratory. Short runs give you room to study
randomness, recovery and search quality before spending hours on another detector run.
Predict first

On three paired seeds a change gains 3, loses 2 and gains 1 percentage points. Would you
claim an improvement?

Mini project 2A — The repeatability test
Concepts — Random number generators, initialization, data order, split identity and run
provenance.

Build a run recorder around one small classifier. Compare repeats under the same seed with
runs under different seeds. Verify the mapping from dataset labels to output indices by
viewing labeled samples and checking the full range.

Evidence — Keep two run records with the same visible hyperparameters. Find the earliest
point where their behavior differs, or bound the agreement you observed.

Reading
- PyTorch / reproducibility
- Torchvision / EMNIST
Mini project 2B — The interrupted run
Concepts — Parameters, metrics, artifacts, checkpoint state and resumption semantics.

Build a small experiment archive in MLflow. Compare an interrupted run resumed at an epoch
boundary with an uninterrupted control. Decide which state is essential to continue learning
and which only helps reconstruct history.

Evidence — Keep a recovery trace with the next learning rate, update count and next batch
IDs. Recreate one nonsensitive run in W&B and identify what transfers.

Reading
- MLflow / runs and artifacts
- PyTorch / checkpoints
- W&B / quickstart
Mini project 2C — The pruning bet
Concepts — Search spaces, log scales, random search, samplers, pruners, selection bias and
compute budgets.

Run a small search over two or three meaningful choices. Compare random search with an Optuna
strategy under an equal resource budget. Let a sample of would-be pruned trials finish so you
can measure the cost of stopping early.

Evidence — Keep a best-so-far curve against compute used, plus an assessment of whether
early scores predicted final rankings.

Reading
- Bergstra and Bengio / random search
- Optuna / samplers and pruners
Medium project — The EMNIST experiment bench
Build a small, restartable experiment system that answers whether a training change is worth
keeping.

Revisit your flexible CNN on a fixed EMNIST Letters subset. Choose a question such as whether
a deeper network still wins under a time limit. Set the validation metric, search budget,
memory ceiling and minimum worthwhile gain before seeing results.
Core idea
A sampler chooses which configuration to try. A pruner decides which trials deserve more
compute. If a slow-starting model loses under pruning, you have learned something about the
search policy as well as the model.
Evidence to produce
- [ ] Produce a run history linking code revision, environment, split, configuration, seeds,
  duration, metrics and checkpoint. A collaborator should be able to identify the inputs
  for a run from its ID alone.
- [ ] Give both alternatives a fair budget. An initial study might use eight short trials per
  strategy, followed by the same three fresh seeds for the finalists. Record actual cost
  because epochs can have different runtimes.
- [ ] Compare paired differences for each fresh seed, including regressions. Explain which
  variation is due to training and which could come from the search itself. Reserve the
  test split for a final frozen decision.
Stress test
Introduce a stale checkpoint from a different data split. Show how your records expose it.
Then ask whether the run with the highest validation score still wins when you charge it for
all failed and pruned trials.
Defend your result
- Can you reproduce a run after moving the dataset?
- Why might a fixed seed hide a fragile result?
- What would it take to claim an optimizer is generally better after only one small study?
Transfer
Move one choice to your detector, such as the augmentation policy. Predict which failure slice
should change. Test that slice even if aggregate AP barely moves.

Keep a cheap training workload, a reproducible baseline and a documented recovery boundary.
Reuse them for distributed training.
- W&B / artifact lineage
Course map · Unit 2 answer · Next unit
3. Model profiling
OpenCV / PyTorch Profiler / Nsight Systems

Where did the last frame go?

Your OpenCV loop can process many frames per second while showing stale results. A useful
profiler tells you where an individual frame waited, including time spent outside the model.
Predict first

A camera delivers 30 frames per second. A serial consumer handles 25. What is waiting after
ten seconds?

Mini project 3A — Three clocks
Concepts — Host time, asynchronous CUDA execution, device events, synchronization and
warm-up.

Build a timing harness around one inference. Compare the time to submit work, the time on a
GPU stream and the time until a CPU consumer can use the result. Decide where a
synchronization belongs for each question.

Evidence — Keep three timing distributions for an identical workload, with their exact
boundaries and a separate cold-start result.

Reading
- PyTorch / asynchronous execution
- PyTorch / benchmark pitfalls
Mini project 3B — The suspicious copy
Concepts — CPU and GPU timelines, operator cost, synchronization, data transfer and
profiler overhead.

Investigate the path from GPU predictions to the Python lists used for drawing boxes. Compare
your familiar CPU conversion with a variant that moves less data. Test whether waiting for
earlier work is being charged to the copy.

Evidence — Keep one annotated PyTorch Profiler trace and one Nsight Systems timeline, or
document the specific trace you could collect. Recheck wall time without profiling.

Reading
- PyTorch / profiler recipe
- Nsight Systems / CUDA trace
Mini project 3C — The slow consumer
Concepts — Queue growth, backpressure, frame age, throughput, percentiles and drop policy.

Build a replayable video workload with a known input cadence. Force the consumer to slow down
and compare two ways of handling the backlog. Keep input frames and timestamps identical
between policies.

Evidence — Keep median and 95th-percentile frame age, output rate, queue size and missing
frame IDs. Find a case where the two policies favor different goals.

Reading
- NVIDIA / latency and throughput
- Nsight Systems / timelines
Medium project — The live video latency study
Explain and reduce the delay between a frame arriving and a usable person detection
appearing on screen.

Use one recorded sequence paced like a camera and one fixed detector on your RTX 5070. Choose
a latency target appropriate to the use case. If capture timestamps are unavailable, name the
first measurable boundary, such as the decoder returning a frame.
Core idea
Latency measures one item's journey. Throughput counts completed items per unit time. The
critical path is the chain of dependencies that sets completion time. Shortening an operation
that runs entirely in parallel with a longer one may save no time.
Evidence to produce
- [ ] Account for decoding, preprocessing, transfer, inference, postprocessing and
  presentation. Mark operations that overlap. Check whether time is being counted twice or
  omitted.
- [ ] Use a trace to defend one proposed change. Compare it against a baseline on the same
  frame sequence and resolution, after warm-up, over several repeats. Keep an unprofiled
  control.
- [ ] Report p50 and p95 frame age, processed frames per second, skipped frames, memory use
  and the effect on short person events. Include one rejected optimization or a hypothesis
  that the trace disproved.
Stress test
Add a short burst of slow work every few seconds. Find a workload where average throughput
looks fine but the user sees stale frames. Predict which metric will reveal the issue before
opening the trace.
Defend your result
- Why can a line that copies a few boxes appear to take most of the frame time?
- When can batching improve throughput while hurting responsiveness?
- Which time intervals can you safely add?
Transfer
Run your gameplay highlighter on a file with no real-time deadline. Would you keep the same
frame-drop policy? Quantify what dropping a short reaction would cost.

Keep an input replay, a timing contract and a baseline trace. The next two projects rely on
the same measurement boundaries.
- NVIDIA / measurement boundaries
Course map · Unit 3 answer · Next unit
4. Inference deployment
PyTorch / ONNX Runtime / TensorRT

Does the exported model agree?

A graph can load and produce plausible scores while a color, layout or resizing mistake
changes its decisions. Start with a model whose mistakes you can explain on a few inputs.
Predict first

A reference score is 0.5001 and an exported score is 0.4999. Is an absolute tolerance of
0.001 enough?

Mini project 4A — The golden input set
Concepts — Tensor layout, dtype, normalization, inference mode, dynamic dimensions and
output semantics.

Build a parity checker for your EMNIST model across PyTorch and ONNX Runtime. Include blank,
borderline and obvious letters. Compare the same input tensor first, then raw images through
each complete preprocessing path.

Evidence — Keep the worst disagreement, the output names and shapes, a justified absolute
and relative tolerance, and an exact class mapping.

Reading
- PyTorch / ONNX export
- ONNX Runtime / inference sessions
Mini project 4B — The wrong box
Concepts — Coordinate systems, resizing, padding, confidence thresholds and non-maximum
suppression (NMS).

Build a detector comparison tool that can distinguish a changed class score from a coordinate
conversion bug. Use a rectangular frame with objects near the edges. Match detections by class
and overlap so harmless output reordering is visible.

Evidence — Keep a diagnostic overlay and one case in which a small score difference
changes the final decision. Describe what you can inspect before NMS.

Reading
- PyTorch / ONNX verification
- FiftyOne / matching detections
Mini project 4C — The target build
Concepts — Engine construction, platform compatibility, precision, runtime memory and
numerical drift.

Build a TensorRT engine for a known working ONNX model on the intended device. Compare a
reference precision with reduced precision where supported. Separate build time, startup time
and steady-state inference.

Evidence — Keep a version manifest, a pass/fail table on golden inputs and a note on any
unsupported operator or fallback.

Reading
- TensorRT / quick start
- Engine portability
- Accuracy considerations
Medium project — The Jetson release decision
Decide whether a compact visual model is ready for sustained inference on your Jetson Orin
Nano.

Use one exportable vision model. A compact detector connects directly to the camera problem.
Your letter classifier offers a complete release exercise if detector export becomes its own
project. State which task you actually qualified.
Core idea
ONNX describes a computation graph. A runtime selects implementations for its operations. A
TensorRT engine reflects build choices for a target environment. Verify each boundary so you
can locate where an error first appears.
Evidence to produce
- [ ] Define acceptance limits for quality loss, latency and memory before benchmarking. Keep
  a reference model, fixed inputs, preprocessing specification and a known-good fallback.
  Record the exact JetPack and TensorRT versions.
- [ ] Carry the ONNX model to the target and build there. Compare PyTorch reference outputs,
  ONNX Runtime outputs and target outputs on identical cases. Track both raw differences
  and application decisions. Record the actual execution provider.
- [ ] Run a sustained replay with the device in a documented power mode. Compare early and
  late latency, temperature, memory and errors. Give a release, rollback or
  insufficient-evidence decision tied to your limits.
Stress test
Change one preprocessing convention while keeping the input shape legal. Check whether your
tests detect the fault. For grayscale inputs, a normalization or orientation error works well.
For color inputs, try a channel swap.
Defend your result
- When is a small numerical difference important?
- If desktop and Jetson results differ, which comparison isolates preprocessing, export,
  precision or runtime?
- What did the benchmark exclude?
Transfer
If the Jetson environment is unavailable, complete a desktop release study. List target-only
checks as pending. An RTX result alone cannot establish Jetson latency, memory or stability.

Keep the golden cases and a release record. Consult NVIDIA's JetPack archive for the
documentation matching the installed system.
- NVIDIA / JetPack archive
Course map · Unit 4 answer · Next unit
5. GPU programming
CUDA C++ / Triton / Nsight Compute

Is a custom kernel worth keeping?

Your frame pipeline already has a reference implementation. Pick one operation that you
understand well enough to count its reads and writes and predict what a faster version could
save.
Predict first

A 2 ms stage in a serial 20 ms pipeline becomes four times faster. How much faster is the
full pipeline?

Mini project 5A — Every pixel exactly once
Concepts — Threads, blocks, grids, warps, row strides, bounds and memory safety.

Build a CUDA C++ image operation that makes indexing errors obvious, such as selecting one
channel from an interleaved image. Use a tiny numbered pattern and dimensions that leave a
partial block.

Evidence — Keep a hand-drawn index map, reference comparisons for odd dimensions and a
memory-check result. Specify whether strided inputs are supported or rejected.

Reading
- CUDA / writing kernels
- Compute Sanitizer / memcheck
Mini project 5B — One operation, two mappings
Concepts — Triton programs, tiles, strides, masks, contiguous access and launch overhead.

Express the same transform in Triton. Compare the work assigned to one CUDA thread with the
work described by one Triton program. Predict what changes for widths of 1023, 1024 and 1025
pixels.

Evidence — Keep correctness results and timings across several tile or block sizes.
Separate compilation and allocation costs from the warmed kernel measurement.

Reading
- Triton / masks and offsets
- CUDA / coalesced access
Mini project 5C — The missing memory passes
Concepts — Kernel fusion, arithmetic intensity, effective bandwidth, occupancy and
register pressure.

Compare a chain of scaling and normalization operations with a fused implementation. Estimate
bytes moved per output element under explicit assumptions. Investigate the most surprising
size with Nsight Compute if counters are accessible.

Evidence — Keep predicted traffic, measured runtime and a reason any measured traffic
differs from the estimate. Distinguish a bandwidth estimate from a hardware counter.

Reading
- Triton / fused softmax rationale
- Nsight Compute / memory workload
Medium project — The preprocessing kernel trial
Decide whether a custom frame transform earns its place in your camera pipeline.

Take an interleaved, unsigned 8-bit BGR frame and produce a normalized, channel-first RGB
tensor. Fix the output type and channel constants. Leave resizing out of the first comparison.
Write the fused version in the language you prefer.
Core idea
Arithmetic intensity measures work per byte moved. If memory traffic dominates, fusion can
save time by avoiding intermediate reads and writes. Extra register use or an unfavorable
access pattern can erase that gain.
Evidence to produce
- [ ] Define supported layouts, sizes and tolerances. Test single pixels, constant colors,
  extreme values, odd widths and cropped views. Compare against an independent reference
  and check for out-of-bounds accesses.
- [ ] Compare the fused version with eager PyTorch and an optimized baseline such as compiled
  PyTorch when available. Use matched devices, inputs, transfer boundaries and allocation
  policies. Report kernel-only and whole-pipeline timings.
- [ ] Predict the maximum possible end-to-end gain from your baseline trace. Compare it with
  the actual change in p95 frame age. Decide whether the benefit justifies another
  implementation to maintain.
Stress test
Imagine preprocessing takes 2 ms in a serial 20 ms pipeline. Compute the new latency if the
kernel runs four times faster. Then compare with a pipeline where preprocessing overlaps
inference. Which part of your argument breaks?
Defend your result
- Could higher occupancy produce a slower kernel?
- What would make a memory-bound diagnosis convincing?
- How do you distinguish a faster transform from a benchmark that omitted a copy?
Transfer
Try your highlighter's thumbnail batches. Find a size at which your conclusion changes, or
explain why the measured range shows no crossover.

Keep your measurements for rejected variants. A well-measured loss to an optimized library is
a strong result when you can explain why.
- Triton / platform support
- NVIDIA / CUDA on WSL
Course map · Unit 5 answer · Next unit
6. Distributed training infrastructure
CPU / Gloo / PyTorch DDP / Ray

What should two workers agree on?

Two processes can cooperate on one model, or they can run independent trials. Your single GPU
is enough to learn where these two kinds of parallelism diverge.
Predict first

One rank gets 9 of 10 examples right. The other gets 1 of 2 right. Is the combined accuracy
70%?

Mini project 6A — One update, two ranks
Concepts — Rank, world size, process groups, gradient reduction, loss scaling and global
batch size.

Build a two-process CPU experiment with Gloo and DistributedDataParallel (DDP). Compare one
update with a single-process reference on the same combined batch. Begin with equal local
batch sizes and a model without dropout or batch-dependent layers.

Evidence — Keep the example IDs, gradients and largest parameter difference. Explain what
assumptions are needed for agreement up to floating-point error.

Reading
- PyTorch / DDP contract
- Distributed / backend choice
Mini project 6B — The eleventh example
Concepts — Sharding, sampler padding, dropped tails, epoch shuffling and weighted
aggregation.

Build a sampler audit for 11 examples and two ranks. Compare padding and dropping. Invent an
evaluation case in which duplicating one example changes the score. Decide how to count each
original ID once.

Evidence — Keep a per-rank attendance sheet over two epochs. Compare global counts with a
simple average of worker scores when sample counts differ.

Reading
- PyTorch / DistributedSampler
- PyTorch / DDP tutorial
Mini project 6C — The interrupted queue
Concepts — Logical resources, admission control, retries, checkpoints, terminal states and
duplicate results.

Build a small Ray workload with independent CPU jobs and jobs that request your single GPU.
Deliberately interrupt a disposable worker or trial. Measure how the queue and saved state
behave under restart.

Evidence — Keep a job timeline that distinguishes queued time, useful work, lost work and
retry cost. Check actual device usage separately from scheduler declarations.

Reading
- Ray / resources
- Ray Jobs / lifecycle
- PyTorch / recovery
Medium project — The recoverable training queue
Run a local training queue that survives interruptions and can explain every result.

Use your EMNIST workload. Support a two-rank CPU training job and a handful of independent
trials. A small local Ray setup is sufficient. Demonstrate both workload types, even if you
run DDP separately from the trial queue.
Core idea
DDP synchronizes gradients across replicas of a model. Each worker still needs its share of
the input. A job scheduler has a different responsibility. It decides when a workload may run
given available resources.
Evidence to produce
- [ ] Write down which workers share weights and which own separate models. Account for sample
  coverage, effective batch size and optimizer steps. Verify one reference update before
  interpreting a learning curve.
- [ ] Schedule CPU work alongside a single GPU training slot. Show what happens when two GPU
  jobs arrive together. Ray's resource declarations guide scheduling. Measure actual
  memory use separately.
- [ ] Interrupt a job after a durable checkpoint. Demonstrate what resumes, what repeats and
  which result is authoritative. Compare completed work and model quality against an
  uninterrupted run.
Stress test
Give a validation worker a much smaller shard, then make its examples harder. Compare
averaging rank accuracies with pooling correct and total counts. Explain why even weighting
local AP scores can fail for ranked detections.
Defend your result
- When are two ranks equivalent to one large batch?
- What state would an epoch-boundary restart lose halfway through an epoch?
- Why might two local CPU ranks be slower and still prove something useful?
Transfer
If you later have comparable GPUs, measure strong scaling with a fixed global batch. Report
communication and setup costs. Treat the Jetson as a separate inference target in this course.

Keep job IDs, attempt histories and the retry policy. The agent must be able to ask what
actually happened after a lost response.
- PyTorch / checkpoint contents
Course map · Unit 6 answer · Next unit
7. Research automation
arXiv / QVHighlights / UMT / Ablations

Does audio help you find better clips?

Your highlighter sometimes misses the play and sometimes finds it but cuts away the setup.
Treat finding an event, ranking it and choosing edit boundaries as separate research
questions.
Predict first

Audio improves nDCG by 0.02 without context and 0.10 with it. What is the interaction on
this scale?

Mini project 7A — The evidence collector
Concepts — Query design, pagination, paper identity, versioning, duplicate detection and
retrieval quality.

Build a small literature index for highlight detection and temporal moment retrieval. Include
two known relevant papers and a tempting near miss in a hand-judged set. Try alternate terms
and inspect what rises or disappears. Cache responses and respect API usage limits.

Evidence — Keep the exact query, retrieval date, stable paper IDs and relevance judgments
for ten results. Explain what your tiny reference set cannot measure.

Reading
- arXiv / query and result fields
- QVHighlights / task definition
Mini project 7B — The claim audit
Concepts — Evidence extraction, source location, baselines, modality, dataset shift and
falsifiability.

Build a claim browser or structured reading log. For QVHighlights and UMT, locate one claim in
the full paper, its table or section and the evaluation protocol. Include an unsupported claim
as a negative control for any automated summarizer.

Evidence — Keep two verified claim records and one rejected inference. Explain how a
query-conditioned highlight task differs from choosing clips you would share.

Reading
- QVHighlights / annotations
- UMT / audio and visual ablations
Mini project 7C — Two ways to be wrong
Concepts — Graded relevance, top-k ranking, normalized discounted cumulative gain (nDCG),
temporal IoU and label uncertainty.

Build a scorer for proposed clips. Grade candidates without seeing the ranking method. Compare
a clip with perfect timing but dull content against a great moment cut too late. Mark the
setup and payoff independently.

Evidence — Keep two rankings that reverse under different metrics. Repeat a handful of
labels later and report disagreements with your earlier self.

Reading
- scikit-learn / nDCG
- QVHighlights / moments and saliency
Medium project — The gameplay highlight study
Test whether audio and surrounding context make your gameplay highlights more useful to an
editor.

Use a small collection of your own recordings from several separate sessions. A reasonable
pilot is six sessions and 40 to 80 candidate moments. Include loud non-events, quiet skilled
plays and clips that need context. Treat the findings as personal and provisional.
Core idea
An ablation tests what changes when you remove an ingredient. A factorial design also lets you
test an interaction. Here that means checking whether the effect of audio changes when the
model can see surrounding context.
Evidence to produce
- [ ] Freeze a candidate pool, a visual baseline and a relevance rubric. Mark valuable events
  independently to measure how often the pool misses them. Split by recording session so
  neighboring clips stay together.
- [ ] Compare four conditions on the same candidates. Keep visual features in every condition.
  Switch audio evidence and surrounding temporal context on or off independently. Freeze
  the labeling and scoring rules before comparing results.
- [ ] Report ranking quality per session, candidate recall and edit-boundary quality
  separately. For sessions with no relevant plays, report nuisance selections separately.
  Inspect one result that challenges your favorite explanation.
Stress test
Shift the audio by several seconds or shuffle it within sessions. If the benefit survives,
consider a session-level cue, leakage or a scoring artifact. Decide which additional test
would separate those possibilities.
Defend your result
- Does audio help only when the model sees context?
- How do you distinguish a missed candidate from a bad rank?
- Could a higher ranking score hide a worse editing experience?
Transfer
Test one prediction from the literature under your conditions. Call it an adaptation when the
dataset or task changes. Document the differences that limit any claim of replication.

Keep the queries, paper citations, preregistered comparison and all four results. Link each
conclusion to a table or a saved run.
- NIST / factorial designs
Course map · Unit 7 answer · Next unit
8. Agent orchestration
FastMCP / LLM tool calling / Agent evaluation

Can you trust an agent with a run?

Your PoE2 tools already separate market data from price calculations. Apply that separation to
experiments. The model interprets the request. Your software owns the job state, budget and
measurements.
Predict first

A launch times out. The next status lookup returns no record. Is another launch safe?

Mini project 8A — The read-only investigator
Concepts — Tool schemas, structured results, tool discovery, evidence, comparability and
errors.

Expose a few experiment records through FastMCP. Build a client that can answer which two runs
are comparable. Include a missing metric, an incompatible split and two misleadingly similar
run names.

Evidence — Keep a transcript that identifies the actual run IDs and an example where the
honest answer is that the available data is insufficient.

Reading
- FastMCP / tool schemas
- FastMCP / client
- MCP / tool results
Mini project 8B — The lost receipt
Concepts — Idempotency, request identity, state transitions, timeouts and reconciliation.

Build a disposable job simulator. Have it accept a launch, lose the response and receive a
retry. Distinguish a repeated request from a new experiment with identical parameters. Decide
how a changed payload with the same key should behave.

Evidence — Keep an audit trail proving the number of actual launches, including after
restarting the client. Verify state outside the model's text response.

Reading
- AWS / retry-safe APIs
- Ray Jobs / status
Mini project 8C — The agent exam
Concepts — Tool selection, bounded loops, stop reasons, repeated trials, deterministic
checks and task success.

Build a small evaluation set for a tool-calling model and a rule-based baseline. Include
ambiguous objectives, failed runs, a stale result and a log that contains an irrelevant
instruction. Grade the final system state and the answer separately.

Evidence — Keep a failure matrix across repeated attempts. Count unsupported claims,
unnecessary calls, budget violations and correct refusals to launch.

Reading
- Anthropic / workflows and agents
- Anthropic / agent evaluations
Medium project — The experiment operator
Build one operator that can answer a constrained experiment request with auditable
evidence.

Give it a request such as “Can a smaller EMNIST model match the baseline within one percentage
point using at most three short runs?” Define the time limit, permitted parameters, dataset
and comparison metric outside the model.
Core idea
Idempotency means retrying a request can preserve one intended effect. The client may receive
two different responses. A durable job record lets you check what actually ran after a tool
call times out.
Evidence to produce
- [ ] Allow one bounded workload. The operator can inspect evidence, propose work, request a
  run, observe its state and summarize results. Limit actual resource use in the executor.
  Keep access to unrelated commands out of scope.
- [ ] Compare the agent against a fixed workflow over the same cases and budget. Count
  successful tasks, duplicate launches, invalid comparisons, timeouts and cost. Require
  run IDs for measured claims and explicit uncertainty when work remains incomplete.
- [ ] Include a real short run after the simulator tests. Demonstrate how a client reconnects,
  recovers existing state and stops when the trial cap is reached. Record the actual
  number of executions independently.
Stress test
Return a stale success from an old experiment, delay the current result and retry the last
launch. Show that the operator cannot credit the old metric to the new model or spend the same
authorization twice.
Defend your result
- Which decisions benefited from language understanding?
- Which needed deterministic checks?
- Could a persuasive final report conceal a failed experiment?
- How would you detect that automatically?
Transfer
Give the operator two incomparable highlight studies. Ask it to identify the missing evidence
and propose the cheapest informative follow-up. Score whether the proposal would actually
resolve the disagreement.

Keep one trace you trust, one failure trace and a regression case that prevents the same
mistake from returning.
- MCP / tool calls and errors
Course map · Unit 8 answer · Optional capstone
Optional capstone
Would you replace your current person detector with a faster alternative for your own camera?

Choose one current model and one challenger. Give yourself a fixed compute budget. Keep your
best existing system if the evidence calls for it. A no-change decision is a successful
result.
Set the decision rule
Choose a maximum acceptable number of false alerts per hour, a minimum event recall and a
frame-age target. Specify the scene and hardware. Reserve whole recording sessions for a
single final evaluation.
Investigate a single change
Use a paper or a failure slice to justify one hypothesis. Register the comparison, track the
runs and keep the unsuccessful attempts. Use your scheduler and operator to enforce the work
budget.
Test the candidate
Check output parity and record a sustained target-device trace. Consider a custom kernel only
when a trace points to a meaningful opportunity. Explain why you used or rejected it.
Defend the decision
Deliver a one-page recommendation with a comparable results table, two representative
failures, one annotated trace and links to the exact runs. Name the uncertainty most likely to
reverse your conclusion.
Research notebook
Reuse these questions in your own notes. One defensible result is worth more than a long task
log.
- Prediction
  What do I expect to change, by how much, and why? What observation would prove me wrong?
- Comparison
  What stays fixed? What is the independent unit? How could an apparently fair comparison
  favor one option?
- Evidence
  Which run, figure, log, manual calculation or trace supports my conclusion? What did I
  discard and why?
- Transfer
  What changed my mind? Where would my conclusion fail? What is the cheapest useful next
  experiment?
For each unit, score yourself on four abilities. Can you predict a result, measure it
independently, explain an unexpected failure and transfer the idea to new data? Revisit the
weakest ability a week later without opening the original solution.
Progress record
Unit	Predict	Measure	Diagnose	Transfer	Evidence link
Computer vision evaluation					
Automated ML experimentation					
Model profiling					
Inference deployment					
GPU programming					
Distributed training infrastructure					
Research automation					
Agent orchestration					
Answer key
These checks are for reasoning. Several design choices can be valid.
1. Detection
At a fixed confidence cutoff, can a detector return exactly as many boxes as there are people
and still have zero recall?

Yes. On the opening set, put both predictions on C. Counts agree, yet neither person is
matched. At a cutoff of 0.80 on the original data, the counts are 1 true positive, 2 false
positives and 1 miss. At 0.65 they are 2, 2 and 0. Box B has IoU 300/500 = 0.60. At IoU 0.75
the counts become 1, 3 and 1.
2. Experimentation
On three paired seeds a change gains 3, loses 2 and gains 1 percentage points. Would you
claim an improvement?

The mean is about +0.67 points, with one reversal. Report the paired results and compare them
with the predeclared minimum useful gain. Three pairs give weak evidence for a general claim.
3. Profiling
A camera delivers 30 frames per second. A serial consumer handles 25. What is waiting after
ten seconds?

Starting empty, roughly 50 frames accumulate if nothing is dropped. A new frame then faces
roughly two seconds of queued work. Even a steady 25 outputs per second can feel badly
delayed.
4. Deployment
A reference score is 0.5001 and an exported score is 0.4999. Is an absolute tolerance of
0.001 enough?

The numerical comparison passes. A 0.50 decision threshold flips the result. Inspect task
decisions near the boundary and measure how often the change matters.
5. GPU programming
A 2 ms stage in a serial 20 ms pipeline becomes four times faster. How much faster is the
full pipeline?

The new latency is 18.5 ms, a 7.5% reduction and about 1.08x the original throughput for
serial work. A fully hidden stage may change neither throughput nor latency on the critical
path.
6. Distributed training
One rank gets 9 of 10 examples right. The other gets 1 of 2 right. Is the combined accuracy
70%?

A simple average yields 70%. Pooling unique examples gives 10/12, about 83.3%. If the sampler
padded the data, remove duplicates first. Ranked metrics may require pooling the predictions
themselves.
7. Research
Audio improves nDCG by 0.02 without context and 0.10 with it. What is the interaction on this
scale?

The difference in effects is +0.08. Estimate it across independent sessions. One observed
interaction can motivate another study, but cannot establish why audio helped.
8. Agents
A launch times out. The next status lookup returns no record. Is another launch safe?

Absence at one instant is inconclusive. Reconcile against durable state and reuse the same
request identity under a verified idempotency contract. Count actual jobs even if the
assistant claims success.

Back to the course map


|  T  E  C  H  N  I  C  A  L     D  E  S  I  G  N     D  O  C  U  M  E  N  T Distribution Network Reconfiguration with PPO-MoE Full Implementation Pseudocode and Concept Guide 28 algorithms covering every module of the system, end to end 26 concepts to learn before implementing, no production code included Audience: engineers and researchers building the DNR system PPO-MoE DNR System                                        November 2026 |
| :---- |

**Table of Contents**

[1\. Executive Summary	1](#1.-executive-summary)

[2\. System Overview and Logical Operation	1](#2.-system-overview-and-logical-operation)

[2.1 What the system does	1](#2.1-what-the-system-does)

[2.2 The pipeline in one view	2](#2.2-the-pipeline-in-one-view)

[2.3 Repository map and file responsibilities	3](#2.3-repository-map-and-file-responsibilities)

[3\. Concepts to Learn	4](#3.-concepts-to-learn)

[3.1 Power-system foundations	4](#3.1-power-system-foundations)

[3.2 Graph mathematics	5](#3.2-graph-mathematics)

[3.3 Learning components	6](#3.3-learning-components)

[3.4 Training methodology	8](#3.4-training-methodology)

[3.5 Audit and engineering concepts	9](#3.5-audit-and-engineering-concepts)

[4\. Pseudocode: Data Contracts and Ingestion	11](#4.-pseudocode:-data-contracts-and-ingestion)

[4.1 Validation and canonical loading	11](#4.1-validation-and-canonical-loading)

[4.2 Building the graph object	12](#4.2-building-the-graph-object)

[4.3 Fundamental loops and the coupling mask	12](#4.3-fundamental-loops-and-the-coupling-mask)

[5\. Pseudocode: Solvers and Power Flow	13](#5.-pseudocode:-solvers-and-power-flow)

[5.1 Structural checks	13](#5.1-structural-checks)

[5.2 Balanced sweep power flow	13](#5.2-balanced-sweep-power-flow)

[5.3 Backend parity gate	14](#5.3-backend-parity-gate)

[6\. Pseudocode: Environment and Reward	14](#6.-pseudocode:-environment-and-reward)

[6.1 Episode reset	15](#6.1-episode-reset)

[6.2 Step, validation and shaped reward	15](#6.2-step,-validation-and-shaped-reward)

[7\. Pseudocode: Models: Encoder and Loop-Gated MoE	16](#7.-pseudocode:-models:-encoder-and-loop-gated-moe)

[7.1 Size-agnostic GNN encoder	16](#7.1-size-agnostic-gnn-encoder)

[7.2 Loop-gated MoE policy with per-edge tie scorer	17](#7.2-loop-gated-moe-policy-with-per-edge-tie-scorer)

[8\. Pseudocode: Training System	17](#8.-pseudocode:-training-system)

[8.1 Rollout collection	18](#8.1-rollout-collection)

[8.2 PPO update with multi-objective value heads	18](#8.2-ppo-update-with-multi-objective-value-heads)

[8.3 Persistent replay with importance sampling	19](#8.3-persistent-replay-with-importance-sampling)

[8.4 Behavior cloning warm start	19](#8.4-behavior-cloning-warm-start)

[8.5 Dataset curriculum	20](#8.5-dataset-curriculum)

[8.6 Frozen evaluation and the best-config archive	20](#8.6-frozen-evaluation-and-the-best-config-archive)

[9\. Pseudocode: Audit and Reference Layer	20](#9.-pseudocode:-audit-and-reference-layer)

[9.1 Exact reference for small systems	21](#9.1-exact-reference-for-small-systems)

[9.2 Scalable heuristic reference	21](#9.2-scalable-heuristic-reference)

[9.3 Attribution fingerprints	22](#9.3-attribution-fingerprints)

[10\. Pseudocode: Deployment, Service and UI	22](#10.-pseudocode:-deployment,-service-and-ui)

[10.1 Job orchestration	22](#10.1-job-orchestration)

[10.2 The deployment tier ladder	23](#10.2-the-deployment-tier-ladder)

[10.3 Head re-initialization across tie counts	24](#10.3-head-re-initialization-across-tie-counts)

[10.4 Complexity registry and profiling	24](#10.4-complexity-registry-and-profiling)

[10.5 HTTP API and async worker	25](#10.5-http-api-and-async-worker)

[10.6 Upload UI flow	25](#10.6-upload-ui-flow)

[11\. Pseudocode: Packaging: Docker, CLI and Ablations	25](#11.-pseudocode:-packaging:-docker,-cli-and-ablations)

[11.1 Image build	26](#11.1-image-build)

[11.2 Compose topology	26](#11.2-compose-topology)

[11.3 Ablation arm runner	27](#11.3-ablation-arm-runner)

[12\. End-to-End Walkthrough: One Upload, Step by Step	27](#12.-end-to-end-walkthrough:-one-upload,-step-by-step)

[13\. Validation and Ablation Methodology	28](#13.-validation-and-ablation-methodology)

[14\. Docker Deployment Guide	30](#14.-docker-deployment-guide)

[Appendix A: Canonical Data Schema and Column Aliases	30](#appendix-a:-canonical-data-schema-and-column-aliases)

[Appendix B: Experiment Arm Configurations	32](#appendix-b:-experiment-arm-configurations)

[Appendix C: Glossary	32](#appendix-c:-glossary)

[Appendix D: Dataset Sources and Access Links	33](#appendix-d:-dataset-sources-and-access-links)

*Note: This Table of Contents is generated via field codes. To ensure page number accuracy after editing, please right-click the TOC and select "Update Field."*

# **1\. Executive Summary** {#1.-executive-summary}

This document is the complete engineering blueprint of a **distribution network reconfiguration (DNR) system** built on an improved Proximal Policy Optimization (PPO) algorithm with a loop-based Mixture-of-Experts (MoE) policy. The system accepts any uploaded distribution-network dataset (CSV recordings, OpenDSS or pandapower sources), validates it against a canonical schema, converts it into a size-agnostic graph representation, and either reconfigures it immediately with a trained policy (zero-shot deployment) or trains/fine-tunes on it (training mode). Every reconfiguration result is verified by an internal power-flow solver and audited against an independent reference (exact for small systems, heuristic for large ones), so the claim of optimality is always quantified as an explicit gap rather than asserted.

The document contains **no production code**, as requested. Instead it delivers two complementary layers: a **concept primer** (Section 3, twenty-six foundational ideas a reader must understand before touching the implementation) and a **full pseudocode specification** (Sections 4 through 11, twenty-eight numbered algorithms covering every module of the repository: data contracts, ingestion, solvers, the training environment, the encoder and loop-gated MoE policy, the PPO training system, the audit layer, the deployment ladder, the service API and UI, and the Docker packaging that makes the system run on any device without installing dependencies). Each algorithm block is preceded by a short explanation of what it does, why it exists, and what pitfall it prevents.

Readers implementing the system should work through the concepts first, then implement module by module in the order of Sections 4 to 11, because the design deliberately forms a dependency chain: later modules only consume interfaces defined earlier. Section 12 walks one complete upload end to end, Section 13 defines how the MoE architecture is validated against ablation baselines, and Section 14 summarizes the Docker deployment procedure. Appendices A to D collect the canonical CSV schema, the experiment arm configurations, a glossary, and the verified download sources for every dataset the system consumes.

# **2\. System Overview and Logical Operation** {#2.-system-overview-and-logical-operation}

## **2.1 What the system does** {#2.1-what-the-system-does}

Distribution feeders are normally operated in a radial (tree-shaped) topology, but real networks contain normally-open tie switches that allow the operator to move feeder sections between paths. Reconfiguration chooses which switches to open and close so that losses drop and voltages stay inside the service band of **0.95 to 1.05 per unit**. The exhaustive version of this problem is NP-hard, which is why a learned policy is useful: after training it proposes good switch exchanges in milliseconds, and the audit layer then measures how far the proposal is from the best known reference. The same trained model must work across networks of different sizes without retraining, which drives the three central design decisions: loop-based experts, a size-agnostic graph encoder, and per-edge action heads that are re-initialized when the number of tie switches changes.

The system has one logical pipeline and two operating modes. In **training mode** the environment, the policy and the PPO trainer form a closed loop that runs for thousands of episodes across many datasets, accumulating experience into a replay buffer and producing checkpoints. In **deployment mode** an uploaded dataset is validated, loaded, paired with a checkpoint, and solved through a four-tier ladder (verified greedy rollout, beam search, reference audit, optional fine-tune escape hatch). Both modes emit the same artifact: a report with before/after metrics, the switch action sequence, measured complexity, and a confidence label.

## **2.2 The pipeline in one view** {#2.2-the-pipeline-in-one-view}

The diagram below shows the logical data flow. Solid paths are the request path of an upload job; the audit branch is intentionally offline-capable so that NP-hard work never blocks the request path.

 upload (CSV/DSS/pandapower)                                  trained checkpoint  
        \|                                                             \|  
        v                                                             v  
  validate\_and\_load  \-\>  build\_graph\_data  \-\>  GraphDNREnv  \-\>  head\_reinit  
        (ALG 1\)              (ALG 2\)            (ALG 7-8)       (ALG 22\)  
                                                       \|  
                                                       v  
                      solve\_with\_tier\_ladder  (ALG 21\)  
                       \|            \|             \|  
                       v            v             v  
              SolverBackend    reference audit   complexity profile  
                  (ALG 4-5)      (ALG 17-18)         (ALG 23\)  
                       \\            \|             /  
                        \\           \|            /  
                         v          v          v  
                        build\_report  \-\>  archive  \-\>  API/UI  (ALG 24-25)

Every box in the diagram maps to exactly one directory of the repository, and every algorithm of this document maps to exactly one file. That one-to-one mapping is the logical operation of the system: data enters through the io layer, is pinned down by the schema layer, acted upon by the environment and models, judged by the solver and audit layers, and narrated by the report and service layers.

## **2.3 Repository map and file responsibilities** {#2.3-repository-map-and-file-responsibilities}

The repository is organized as a Python package with a thin JavaScript-free UI and a Docker shell around it. The table lists every directory, the files it contains, and the single responsibility of each file. A file that cannot be described in one sentence is a design smell in this architecture and should be split.

**Table 1\. Directory map: one directory, one responsibility**

| Directory / file | Key files | Responsibility (logical role) |
| :---- | :---- | :---- |
| dnr/schema/ | graph.py, contract.py, validate.py | Define GraphData/NetworkMeta, the canonical CSV schema and column aliases, and the physical validation rules (ALG 1-2) |
| dnr/io/ | csv\_canonical.py, pandapower\_io.py, dss\_io.py, profiles.py | Read any source format into canonical tables; attach load profiles and recordings as scenario fuel |
| dnr/solvers/ | base.py, bfs\_balanced.py, pandapower\_backend.py, dss\_backend.py, parity.py | SolverBackend protocol plus three interchangeable power-flow backends and the parity gate (ALG 4-6) |
| dnr/env/ | graph\_env.py | GraphDNREnv: switching action space, radiality enforcement, reward with the 0.95-1.05 band (ALG 7-8) |
| dnr/models/ | encoder.py, policy.py, scoring.py | Flat/GNN encoders and the loop-gated MoE policy with per-edge tie scorer and head re-init (ALG 9-10) |
| dnr/training/ | ppo.py, replay.py, bc\_warmstart.py, curriculum.py, sampler.py, eval\_suite.py | PPO/GAE core, replay with importance correction, BC warm start, curriculum, frozen evaluation (ALG 11-16) |
| dnr/audit/ | milp\_ref.py, heuristic\_ref.py, attribution.py | Exact reference for small systems, branch-exchange \+ simulated annealing for large ones, expert attribution (ALG 17-19) |
| dnr/report/ | profiler.py, report.py, plots.py | Complexity registry and measured profiling; build the before/after report with gap labels (ALG 23\) |
| dnr/service/ | app.py, jobs.py, static/index.html | FastAPI job API, async worker running run\_job, single-page upload UI (ALG 20, 24-25) |
| dnr/cli.py | dnr-validate / dnr-solve / dnr-train / dnr-bench | Command-line entry points that reuse the same service-layer functions |
| configs/arms/ | A1.yaml ... B2.yaml, R0.yaml | Ablation arm definitions; the architecture is a configuration switch, not a code fork (ALG 28\) |
| tests/ | fixtures for 33/69-bus CSV and one DSS case | Schema, solver-parity and environment tests; CI stage gate |
| data/ | ieee33/, ieee69/, ... | Canonical datasets shipped with the system |
| Dockerfile, docker-compose.yml, .dockerignore | cpu/gpu variants | Package the dependency matrix into an image (ALG 26-27, Section 14\) |

The import direction is strictly downward: schema is imported by io, io by solvers and env, env by models and training, and audit/report only consume public interfaces. The service layer imports everything but is imported by nothing, and the CLI is a thin wrapper over the service functions. This DAG keeps the ablation arms honest: an arm differs from another only by its YAML configuration, never by a code path hidden deep in a module.

# **3\. Concepts to Learn** {#3.-concepts-to-learn}

This section is the reading list for the implementation. Each concept is compressed to its definition, the role it plays in this system, and the classical mistake it prevents. Concepts C1 to C7 cover the power-system and graph mathematics, C8 to C14 the learning components, C15 to C18 the training methodology, and C19 to C26 the audit and engineering concepts. Section cross-references point to the algorithm that realizes each concept.

## **3.1 Power-system foundations** {#3.1-power-system-foundations}

**C1. The per-unit system**

Power quantities are normalized by base values (base MVA, base kV) so that impedances become small dimensionless numbers comparable across networks of any voltage level. Per unit is what makes one policy transferable between a 12.66 kV and a 33 kV feeder: the reward, the voltage band and the features all become network-independent. The classical pitfall is a units bug, where a load stated in kW is treated as MW or an impedance is converted with the wrong base, silently multiplying loads by a factor of ten. Algorithm 1 fixes the conversion contract in one place, and the parity harness (ALG 6\) compares two independent backends to catch any drift.

**C2. Radial topology, sectionalizing and tie switches**

A feeder is a tree: N buses fed by N-1 closed branches, which guarantees exactly one path from the substation (slack) to every load. Sectionalizing switches are normally closed and carry flow; tie switches are normally open and exist precisely to enable reconfiguration. In the IEEE 33-bus benchmark there are 32 closed branches and 5 open ties, so the space of radial configurations is the set of spanning trees reachable by opening closed and closing open branches in pairs. The env (ALG 5, ALG 8\) enforces radiality and island-freedom after every candidate action, because an invalid configuration must be rejected structurally, not just penalized.

**C3. The voltage band 0.95-1.05 pu**

Service quality requires every customer voltage between 0.95 and 1.05 per unit; this band is a hard engineering constraint, not a soft preference. The design lesson inherited from earlier versions of this project is that the band must be defined in exactly one place: the environment holds it, the reward measures the fraction of buses inside it, the evaluation suite reports it, and the report prints it. When the band was duplicated in reward code and plotting code, the two copies drifted apart (0.90-1.10 versus 0.95-1.05) and training optimized the wrong objective. Single source of truth is the fix (ALG 7).

**C4. Branch power flow and forward-backward sweeps**

Distribution networks are radial and weakly meshed, so the natural power-flow method is the branch (DistFlow) sweep: a backward pass aggregates power demand from leaves to root, a forward pass updates voltages from root to leaves, and the two passes repeat until convergence, typically in a handful of iterations. Complexity is linear in the number of edges per sweep, which is why the solver is cheap enough to sit inside the training loop as the oracle that turns a switch action into loss and voltage numbers (ALG 4). Convergence tolerance and maximum iterations are part of the solver contract so that every backend answers with comparable precision.

## **3.2 Graph mathematics** {#3.2-graph-mathematics}

**C5. Spanning trees and fundamental loops**

Given a connected graph, a spanning tree is a subset of edges keeping all vertices connected with no cycle. Adding one non-tree edge to the tree creates exactly one cycle, called a fundamental loop, and the number of independent loops equals the number of edges outside the tree, which in a feeder equals the number of tie switches. This is the structural heart of the design: the IEEE 33-bus case with 5 ties has exactly 5 fundamental loops, and each loop corresponds to one meaningful action, namely exchanging the tie with one branch of its tree path. Algorithm 3 computes the loops once per network and caches them in the environment.

**C6. The matroid basis exchange property**

Spanning trees form the bases of the graphic matroid, and the basis exchange theorem states that any two bases are connected by a sequence of single-element exchanges, each intermediate set still being a spanning tree. Translated to feeders: any radial configuration can be reached from any other by a sequence of single loop exchanges, staying radial at every step. This is the mathematical guarantee that lets a policy decide loop by loop without losing reachability of the global optimum; it converts a combinatorial jump into a path of safe moves and is the theoretical backbone for the claim that loop-level decisions can express the optimal plan.

**C7. Loop coupling and the coupling mask**

Two fundamental loops can share tree branches; switching on both simultaneously would open one shared branch twice or close a loop, violating radiality. The environment therefore builds a coupling mask (ALG 3\) marking which loop pairs are incompatible, and the policy applies the mask to the action logits so that structurally invalid joint actions receive probability zero instead of being discovered by trial and error. Masking turns a safety constraint into an architectural property, which both speeds up exploration and removes an entire class of invalid-action bug reports.

## **3.3 Learning components** {#3.3-learning-components}

**C8. Graph neural network message passing**

A GNN computes node embeddings by exchanging messages along edges: each layer, a node aggregates transformed messages from its neighbors and updates its own state, and edge embeddings can be refreshed from their endpoint nodes. Because the same weights are applied everywhere, the parameter count is independent of network size, so a 33-bus and a 119-bus feeder run through the identical encoder. This size-agnostic body is what makes zero-shot deployment to a newly uploaded network possible at all (ALG 9). The classical mistake is to append derived features ad hoc per network; the feature contract of ALG 2 fixes the layout instead.

**C9. Union-sized parameters, masking and head re-initialization**

To train one model across datasets with different schema versions (balanced v1, phase-aware v2), input and output layers are sized for the union of all layouts, and a learned mask zeroes the dimensions inactive for the current schema. The same trick handles different tie counts: the encoder body transfers unchanged, while the per-edge action head is re-initialized whenever the new network has a different number of loops (ALG 22). Re-init is cheap because the transferred knowledge lives in message passing, not in the head; a short behavior-cloning alignment on the new network then restores calibration in minutes.

**C10. PPO: clipped surrogate and GAE**

Proximal Policy Optimization is an on-policy actor-critic method: it collects trajectories with the current policy, computes advantages with Generalized Advantage Estimation, and updates the policy with a clipped surrogate objective that discourages moving the policy too far from the behavior that generated the data. PPO was chosen over earlier methods for its tolerance of noisy rewards, which matters here because each reward depends on a converged power flow. ALG 12 shows the update in standard form, including the multi-head value loss used for the multi-objective reward (ALG 8).

**C11. Mixture of Experts and routing**

A Mixture-of-Experts layer contains several sub-networks (experts) and a gate that routes each input to one or a few of them, allowing different inputs to be processed by different specialized functions under a shared parameter budget. In most applications the experts are learned and their meaning is opaque. This system makes the routing structure explicit instead: experts correspond to fundamental loops, and the gate routes by loop identity, so every expert has a physical meaning (ALG 10). That is what makes the attribution layer (ALG 19\) interpretable and what makes the expert count scale with the network rather than being a fixed hyperparameter.

**C12. Loop-based experts (the design decision)**

An expert answers the question: given that we act on loop k, how should the exchange be scored? The number of experts is therefore the number of ties, discovered from the data, not configured by hand; 5 ties produce 5 experts and 18 ties produce 18, with no orphan experts left over when the dataset changes. Goals (loss reduction, voltage quality, switching cost) deliberately stay out of the experts and live in the reward and the multi-objective critic heads. Experts decide where action is possible; the reward decides what matters. This separation is why the same expert layer supports different objective weightings without retraining the experts.

**C13. Reward shaping for a multi-objective problem**

The reward combines a normalized loss improvement, a minimum-voltage improvement, the fraction of buses inside the 0.95-1.05 band, and a cost per switch operation: r \= w\_L \* dLoss \+ w\_V \* dVmin \+ w\_B \* bandFrac \- c\_sw. Weights are configuration, not code, so different operator priorities are supported by changing YAML. The critic mirrors this with one value head per objective, which stabilizes learning because each head tracks one interpretable signal instead of one entangled sum (ALG 8 and ALG 12). The classical pitfall is reward hacking, for example churning switches for tiny loss gains; the switch cost term and the evaluation switch-count report keep that visible.

**C14. Curriculum learning over datasets**

For a reinforcement-learning system, a dataset is not a table of samples but a definition of the environment: network topology plus load profile plus recording window. The curriculum is therefore a schedule over environments, starting from small synthetic networks, adding standard benchmarks (CIGRE MV, IEEE 69-bus), then adding recorded uploads, with difficulty knobs inside each stage (load jitter, tighter band margin, switch cost sweep). Promotion between stages is gated by a frozen mini-evaluation, not by a fixed step count, so progress is measured and reversible (ALG 15).

## **3.4 Training methodology** {#3.4-training-methodology}

**C15. Experience replay with importance sampling**

PPO is on-policy, which naively discards data after one update; this project treats past experience as a cumulative asset instead. Transitions from all networks, profiles and policy versions are appended to a persistent replay store, and sampled batches are stratified across networks (diversity, not recency) with importance-sampling weights correcting the off-policy mismatch. The IS exponent is annealed toward one as the store ages. Replay powers the BC-style auxiliary loss and the short fine-tune windows of the deployment escape hatch (ALG 13).

**C16. Behavior cloning warm start**

Exploring switch exchanges from scratch is wasteful because reference solutions exist: for small networks the exact solver can enumerate optima offline. Behavior cloning imitates those reference action sequences with a log-likelihood loss, warm-starting the policy so that PPO refines rather than rediscovers (ALG 14). The stop criterion is a frozen proxy score, not a fixed epoch budget. The pitfall to avoid is over-imitation: BC alone capping at reference quality is expected, and PPO after it is what closes the remaining gap.

**C17. Frozen evaluation suite and the best-config archive**

Training-time statistics are seductive but unstable; a sliding window over the last 50 episodes answers the wrong question because it measures the last policy, not the best one ever found. Two mechanisms fix this: a frozen evaluation suite (fixed networks, profiles and seeds, never trained on, with axes for in-distribution, out-of-distribution, transfer, and reference comparison) and an append-only best-configuration archive keyed by gap-to-reference, storing the full configuration with metrics and provenance. The final answer of the system is always read from the archive and the frozen suite, never from a training curve (ALG 16).

**C18. Ablation studies, seeds and confidence intervals**

An architectural claim is only as good as its ablation. The matrix of Section 13 trains arm A1 (flat encoder, dense head, PPO), A2 (GNN, dense head), A3 (GNN \+ MoE, the proposal), B-arms (a DQN competitor), and R0 (pure reference) under identical budgets and frozen evaluation, each arm over at least five random seeds, with bootstrap confidence intervals. Only differences that survive the intervals are claimed; A3 versus A2 isolates the MoE contribution, which is precisely the claim that would face international review (ALG 28).

## **3.5 Audit and engineering concepts** {#3.5-audit-and-engineering-concepts}

**C19. MILP as an independent reference**

Mixed-integer linear programming formulates reconfiguration with binary switch variables and linearized power flows, minimizing losses subject to radiality, connectivity and the voltage band. It is exact but NP-hard, so it is used offline on small networks as the yardstick for the learned policy; larger networks fall back to the heuristic reference with an honest label change (ALG 17). The MILP solver is deliberately kept out of the request path; the audit layer returns a gap number, and the report renders that number as the confidence label of the deployment answer.

**C20. Branch exchange and simulated annealing for scale**

Branch-exchange is the classical heuristic: open one closed branch inside a loop, close one open tie, keep radiality, accept improvements. Combined with simulated annealing (accepting worse moves with a decaying probability) it escapes local optima while remaining linear-ish per step, which makes it the scalable reference for feeders far beyond MILP reach (ALG 18). The report states gap-to-heuristic explicitly in that case, because presenting a heuristic gap as an exact gap would be a truthfulness violation.

**C21. Gradient attribution and expert fingerprints**

Interpretability for an MoE policy means answering: which experts fired, on which features did they rely, and is that reliance stable across scenarios. The attribution layer computes gradients of action scores with respect to input features at every routed step and aggregates them into per-expert sensitivity fingerprints (ALG 19). A stable fingerprint indicates a robust specialist; an erratic one flags either insufficient training data for that loop or a data-quality issue in the uploaded network. This turns expert behavior into an auditable signal for reviewers.

**C22. Canonical data contract and schema versioning**

Portability starts with ingestion. All sources, whatever their column names, are mapped through alias tables into one canonical schema (bus, branch, config), validated physically (unique ids, positive impedances, exactly one slack, connectivity), and stamped with a schema version: v1 for balanced single-phase equivalents, v2 for phase-aware data. A versioned contract means a new source needs only new aliases, never a new pipeline (ALG 1, Appendix A). The parity harness of ALG 6 belongs to this concept: independent backends must agree within tolerance before any training run is allowed.

**C23. Complexity registry and measured profiling**

Every performance claim in this system is produced by pairing a predicted Big-O from a registry (for example, a zero-shot decision is linear in nodes plus edges for the encoder pass, times a small loop-head term) with a measured median runtime from the profiler, recorded with hardware signature into an append-only log. A benchmark mode fits log-log slopes across 33, 69, 119 and synthetic 1000-bus cases, which answers the question of whether the system gets slower as it grows with data instead of intuition (ALG 23). The honest statement that quality does not automatically improve with scale, while diversity does, also lives here.

**C24. The deployment ladder and the no-op success**

Deployment never trusts the policy alone. Tier 1 follows the verified greedy rollout (every step checked by the solver); tier 2 runs a beam search over the top-k policy-ranked sequences; tier 3 attaches the reference gap label; tier 4 is the fine-tune escape hatch for networks whose gap exceeds tolerance. Crucially, if the uploaded network is already optimal, the system outputs a no-op with evidence, and that is reported as a success, not as a failure to find something to do (ALG 21).

**C25. Async job service pattern**

Reconfiguration requests are long-ish jobs (seconds to minutes), so the service uses the upload-job-poll pattern: POST /jobs accepts the file and spec, returns a job id immediately; a worker executes run\_job (ALG 20\) asynchronously; the UI polls GET /jobs/{id} until the report is ready. Validation failures return precise, actionable messages (the alias hint of the failed column), because the most common error is a schema mismatch, not a system fault (ALG 24).

**C26. Docker as the portability contract**

The promise that the model works on different devices without dependency installation is delivered by containerization: the image freezes the Python version, PyTorch build, solver dependencies and CLI together, so the host needs only a container runtime. Volumes carry data, checkpoints and reports so the container stays disposable and upgrades are image pulls. A CPU variant and a GPU variant are built from the same code with a different base image, and the smoke test runs inside the image before it is tagged (ALG 26-27, Section 14).

# **4\. Pseudocode: Data Contracts and Ingestion** {#4.-pseudocode:-data-contracts-and-ingestion}

The ingestion layer is where portability is won or lost, so it is specified first. Three algorithms define the path from a raw upload to a validated graph: schema validation with column aliasing (ALG 1), conversion into the size-agnostic GraphData object with the locked feature contract (ALG 2), and discovery of the fundamental loops that later parameterize the experts and the coupling mask (ALG 3). The guiding rule is that every physical and structural check fails loudly with a precise message: a rejected upload with a good error message is a success of this layer, while a silently mis-scaled load is its worst failure mode.

## **4.1 Validation and canonical loading** {#4.1-validation-and-canonical-loading}

ALG 1 reads any upload whose columns match the alias table, applies the canonical schema, and runs the physical checks. Complexity is O(N \+ E) with a union-find pass for connectivity. The rejection messages name the offending column and the closest alias, which is what makes arbitrary operator spreadsheets usable without support tickets.

**ALGORITHM 1 \- validate\_and\_load(upload\_path, schema\_version)**

IN : upload\_path (dir or zip containing bus.csv, branch.csv, config.csv)  
     schema\_version in {v1\_balanced, v2\_phase\_aware}  
OUT: NetworkTables (canonical), NetworkMeta  
   
 1  files \<- unpack\_and\_list(upload\_path)         // zip or plain directory  
 2  IF schema\_version \= v2: REQUIRE phase columns ELSE use v1 layout  
 3  FOR each table t in {bus, branch, config}:  
 4      header \<- read\_header(files\[t\])  
 5      canon  \<- map\_columns(header, COLUMN\_ALIASES\[t\])  
            // e.g. "Pd (kW)", "Pd\_MW" \-\> pd\_kw ; see Appendix A  
 6      missing \<- CANONICAL\[t\] columns not present in canon  
 7      IF missing non-empty: REJECT "column X missing, nearest alias: Y"  
 8  bus \<- read(files.bus)   // bus\_id, type, pd\_kw, qd\_kvar, vmin\_pu, vmax\_pu  
 9  br  \<- read(files.branch)// from\_bus, to\_bus, r\_ohm, x\_ohm, status, is\_tie  
10  cfg \<- read(files.config)// base\_mva, base\_kv, slack\_bus  
11  CHECK bus\_id unique ; from\_bus/to\_bus exist ; slack in bus ; r\_ohm\>0 ; x\_ohm\>0  
12  CHECK exactly one slack ; at least one tie ; no duplicate (from,to) pair  
13  G \<- build graph ; CHECK closed edges form connected graph covering all buses  
14  pd\_pu \<- pd\_kw / (1000 \* base\_mva) ; qd\_pu \<- qd\_kvar / (1000 \* base\_mva)  
        // units contract: kW into MVA base, see Concept C1  
15  meta \<- NetworkMeta(base\_mva, base\_kv, slack\_bus, v\_band \= \[0.95, 1.05\],  
                       schema\_version, source \= upload\_path)  
16  RETURN NetworkTables(bus, br, cfg, pd\_pu, qd\_pu), meta

## **4.2 Building the graph object** {#4.2-building-the-graph-object}

ALG 2 converts canonical tables into the GraphData structure consumed by everything downstream. The feature contract is asserted, not assumed: v1 node features are exactly \[V\_mag, Pd\_norm, Qd\_norm, is\_slack\] and edge features are \[r\_pu, x\_pu, switch\_status, is\_tie\]. Per-unit conversion uses the impedance base Z\_base \= V\_base^2 / S\_base, and both orientations of every edge are registered so message passing is direction-free.

**ALGORITHM 2 \- build\_graph\_data(tables, meta) \-\> GraphData**

IN : canonical tables \+ meta from ALG 1  
OUT: GraphData { node\_feats\[N,Fn\], edge\_feats\[E,Fe\], edge\_index\[2,E\], tie\_mask\[K\] }  
   
 1  N \<- n\_buses ; E \<- n\_branches ; K \<- n\_ties  
 2  Z\_base \<- (base\_kv \* 1000)^2 / (base\_mva \* 1e6)          // ohms  
 3  node\_feats \<- zeros(N, Fn)  
 4  node\_feats\[:, V\_mag\]    \<- 1.0                  // flat start; solver overwrites  
 5  node\_feats\[:, Pd\_norm\]  \<- pd\_pu ; \[:, Qd\_norm\] \<- qd\_pu  
 6  node\_feats\[:, is\_slack\] \<- 1 where bus\_id \= slack\_bus else 0  
 7  edge\_feats \<- zeros(E, Fe)  
 8  edge\_feats\[:, r\_pu\] \<- r\_ohm / Z\_base ; \[:, x\_pu\] \<- x\_ohm / Z\_base  
 9  edge\_feats\[:, switch\_status\] \<- status               // 1 closed, 0 open  
10  edge\_feats\[:, is\_tie\]        \<- is\_tie               // 1 tie, 0 sectionalizing  
11  edge\_index \<- \[\[from\_bus...\], \[to\_bus...\]\]        // both directions for message  
                                                        // passing  
12  tie\_mask \<- indices e with is\_tie \= 1                // length K  
13  ASSERT dim(node\_feats,2) \= Fn AND dim(edge\_feats,2) \= Fe   // contract lock  
14  RETURN GraphData(node\_feats, edge\_feats, edge\_index, tie\_mask, meta)

## **4.3 Fundamental loops and the coupling mask** {#4.3-fundamental-loops-and-the-coupling-mask}

ALG 3 materializes Concept C5 and C7. A spanning tree over the closed branches is grown from the slack by breadth-first search; each tie edge plus its tree path is one fundamental loop; two loops are coupled when they share a tree branch. The loop count equals the tie count K, which is why experts scale with the network automatically. The result is cached per network because it is a pure structural property.

**ALGORITHM 3 \- find\_fundamental\_loops(edge\_index, switch\_status, tie\_mask)**

IN : graph over closed edges; list of open tie edges  
OUT: loops\[1..K\], coupling\_mask\[K,K\]  
   
 1  T \<- spanning\_tree(closed edges, root \= slack)      // BFS from slack  
 2  FOR k \= 1 .. K:  
 3      (u, v) \<- tie edge k  
 4      path \<- tree\_path(T, u \-\> v)                    // walk parents  
 5      loops\[k\] \<- {tie\_k} UNION path                  // one fundamental loop  
 6  FOR k \= 1 .. K: FOR j \= k+1 .. K:  
 7      IF loops\[k\] and loops\[j\] share a closed (tree) branch:  
 8          coupling\_mask\[k,j\] \<- coupling\_mask\[j,k\] \<- 1  
 9  coupling\_mask diagonal \<- 1                    // a loop never pairs with itself  
10  RETURN loops, coupling\_mask  
        // K \= n\_tie \= number of fundamental loops (Concepts C5, C6)  
        // coupled loops must never both switch in one episode step (Concept C7)

# **5\. Pseudocode: Solvers and Power Flow** {#5.-pseudocode:-solvers-and-power-flow}

The solver layer turns a switch configuration into physics: voltages, currents, losses and constraint status. Three backends implement one SolverBackend protocol: the balanced sweep solver used inside training (fast, deterministic, differentiable-friendly), a pandapower backend for unbalanced steady-state checks, and an OpenDSS backend for utility-grade validation. ALG 5 defines the structural checks every backend shares, and ALG 6 defines the parity harness that gates training until two backends agree on a frozen scenario suite.

## **5.1 Structural checks** {#5.1-structural-checks}

Radiality and island-freedom are checked with a union-find pass, O(E alpha(N)), before any power flow is attempted. The spanning-tree condition (N-1 closed edges and full connectivity) is both necessary and sufficient for a radial feeder; islands not containing the slack are reported as diagnostics rather than silently excluded from the loss computation, which is the bug class this check exists to prevent.

**ALGORITHM 5 \- topological\_checks(g, switch\_states)**

IN : GraphData; switch\_states\[E\] in {0,1}  
OUT: verdict (radial AND island-free), diagnostics  
   
 1  UF \<- union\_find over N buses  
 2  FOR each edge e with switch\_states\[e\] \= 1: UF.union(from(e), to(e))  
 3  connected \<- all buses share a component with slack  
 4  E\_closed \<- count of closed edges  
 5  radial \<- (E\_closed \= N \- 1\) AND connected  
 6  islands \<- components not containing slack (must be none)  
 7  RETURN radial AND islands empty, diagnostics(list of offending components)

## **5.2 Balanced sweep power flow** {#5.2-balanced-sweep-power-flow}

ALG 4 is the training oracle. It implements the forward-backward sweep of Concept C4 in per unit, with the loss aggregation done on closed edges only. The units contract of ALG 1 is what makes the kW numbers here trustworthy; the sweep count is bounded and the tolerance is part of the Solution record so the report can state the numerical precision alongside the physics.

**ALGORITHM 4 \- bfs\_balanced\_power\_flow(g, switch\_states) \-\> Solution**

IN : GraphData; switch states  
OUT: Solution { V\[N\], S\_flow\[E\], P\_loss, v\_min, v\_max, converged, sweeps }  
   
 1  valid, diag \<- topological\_checks(g, switch\_states)        // ALG 5 first  
 2  IF NOT valid: RETURN Solution(converged \= FALSE, reason \= diag)  
 3  orient closed edges away from slack (BFS order)  
 4  V \<- 1.0 for all buses (flat start, per unit)  
 5  FOR sweep \= 1 .. max\_sweeps (e.g. 30):  
 6      // BACKWARD: leaves \-\> root, aggregate power  
 7      FOR node in reverse BFS order:  
 8          S\_out\[node\] \<- SUM(S\_flow of downstream edges) \+ load(node)  
 9          S\_flow\[e\] \<- S\_out\[to(e)\] \+ z\_e \* \|I\_e\|^2        // per unit on base\_mva  
10      // FORWARD: root \-\> leaves, update voltages  
11      FOR node in BFS order:  
12          I\_e \<- conj(S\_flow\[e\] / V\[from(e)\])  
13          V\[to(e)\] \<- V\[from(e)\] \- z\_e \* I\_e  
14      IF max\|dV\| \< tol\_v AND max\|dS\| \< tol\_s: BREAK  
15  P\_loss\_pu \<- SUM over closed edges of Re(S\_flow loss terms)  
16  P\_loss\_kw  \<- P\_loss\_pu \* base\_mva \* 1000  
17  v\_min, v\_max \<- min/max \|V\| over non-slack buses  
18  RETURN Solution(..., converged \= TRUE, sweeps)  
     // complexity O(sweeps \* E); sweeps typically small for distribution feeders

## **5.3 Backend parity gate** {#5.3-backend-parity-gate}

ALG 6 compares two backends on a frozen scenario suite: identical switch states, identical metrics, explicit tolerances per metric. The gate is a CI stage: training and deployment are blocked while the gate fails, which converts solver drift from a silent production bug into a loud build failure. This is the enforcement point of Concept C22.

**ALGORITHM 6 \- parity\_check(backend\_A, backend\_B, suite)**

IN : two SolverBackends; frozen scenarios with expected verdicts  
OUT: parity report; gate \= pass \| fail  
   
 1  FOR each scenario s in suite:                // fixed seeds, fixed switch states  
 2      solA \<- backend\_A.solve(s.graph, s.switch\_states)  
 3      solB \<- backend\_B.solve(s.graph, s.switch\_states)  
 4      FOR m in {P\_loss, v\_min, v\_max, V\_profile}:  
 5          d \<- \|solA\[m\] \- solB\[m\]\| ; CHECK d \<= tolerance(m)  
 6      CHECK solA.valid \= solB.valid           // verdict agreement is mandatory  
 7  gate \<- pass IF all checks hold  
 8  RETURN report(gate, per-scenario differences) // CI blocks training on fail

# **6\. Pseudocode: Environment and Reward** {#6.-pseudocode:-environment-and-reward}

The environment is the physics-facing contract of the learning system: it owns the voltage band, the radiality enforcement and the reward. Two algorithms specify it. ALG 7 resets an episode from a scenario (network plus profile point), and ALG 8 executes one switching action with full validation and the shaped reward of Concept C13. The design invariant is that an invalid configuration can never enter the power flow and an inconsistent band can never be observed: both are structurally impossible by construction here.

## **6.1 Episode reset** {#6.1-episode-reset}

Reset applies the load profile of the scenario to the network, sets the default switching state (sectionalizing closed, ties open), solves the baseline power flow and caches the loop structure. The baseline Solution is the anchor for every relative quantity in the reward: improvements are measured against this initial state, which is exactly the before/after comparison the final report renders.

**ALGORITHM 7 \- GraphDNREnv.reset(scenario)**

IN : scenario \= (network, profile\_point, seed)  
OUT: observation, info  
   
 1  net \<- scenario.network  
 2  net.pd \<- net.pd\_base \* profile\_point.scale // recordings define the environment  
 3  net.qd \<- net.qd\_base \* profile\_point.scale  
 4  switch\_states \<- default\_status              // closed sectionalizing, open ties  
 5  sol0 \<- solver.solve(net.graph, switch\_states)          // ALG 4  
 6  loops, coupling \<- cached find\_fundamental\_loops(...)   // ALG 3  
 7  self.band \<- \[0.95, 1.05\]                 // single source of truth (Concept C3)  
 8  baseline \<- record(sol0, switch\_states)      // becomes "before" in the report  
 9  obs \<- assemble\_observation(net.graph, sol0)  // features per ALG 2 contract  
10  step\_count \<- 0 ; done \<- FALSE  
11  RETURN obs, info(n\_tie \= K, v\_band, baseline metrics)

## **6.2 Step, validation and shaped reward** {#6.2-step,-validation-and-shaped-reward}

An action selects a fundamental loop; the policy scores exchange candidates inside that loop (tie edge closed against each closed branch on the loop path). The env validates every candidate structurally (ALG 5\) before any physics runs, applies the reward of Concept C13, and decides termination by step budget or by a stall rule. Invalid actions receive a fixed penalty and never change the state, so the trajectory stays physically meaningful.

**ALGORITHM 8 \- GraphDNREnv.step(action)**

IN : action \= (loop k, open-candidate o) ; state \= switch\_states, sol, baseline  
OUT: next obs, reward, done, info  
   
 1  (t, o) \<- action             // t \= tie edge of loop k ; o \= branch on loop path  
 2  cand \<- switch\_states with t closed and o opened  
 3  valid, diag \<- topological\_checks(graph, cand)  
 4  IF NOT valid: RETURN obs, r\_invalid (fixed penalty), FALSE, info(reason)  
 5  sol \<- solver.solve(graph, cand)                      // ALG 4  
 6  IF NOT sol.converged: RETURN obs, r\_nonconv, FALSE, info("power flow diverged")  
 7  d\_loss \<- (sol.prev.P\_loss \- sol.P\_loss) / baseline.P\_loss  
 8  d\_vmin \<- sol.v\_min \- sol.prev.v\_min  
 9  band\_frac \<- fraction of buses with 0.95 \<= \|V\| \<= 1.05  
10  r \<- w\_L \* d\_loss \+ w\_V \* d\_vmin \+ w\_B \* band\_frac \- c\_sw \* 1  
        // weights from YAML; one switch pair per action (Concept C13)  
11  step\_count \<- 1 ; switch\_states \<- cand ; sol.prev \<- sol  
12  improved \<- r \> stall\_epsilon  
13  done \<- (step\_count \>= max\_steps) OR (steps\_since\_improvement \>= patience)  
14  info \<- {sol, cand, d\_loss, band\_frac}  // trainer archives every visited config  
15  RETURN assemble\_observation(graph, sol), r, done, info

# **7\. Pseudocode: Models: Encoder and Loop-Gated MoE** {#7.-pseudocode:-models:-encoder-and-loop-gated-moe}

The model layer has one responsibility: map a GraphData observation to masked action logits and value estimates, with a parameter count independent of network size. ALG 9 defines the message-passing encoder with union-sized inputs and schema masking (Concept C9), and ALG 10 defines the loop-gated MoE policy with per-edge tie scoring and multi-objective critic heads. The separation of concerns stated in Concept C12 is visible in the interfaces: the encoder and experts never see reward weights; the critic heads see objectives but not loop structure.

## **7.1 Size-agnostic GNN encoder** {#7.1-size-agnostic-gnn-encoder}

The encoder runs L message-passing layers with shared weights. Input projections are sized for the union of schema layouts and masked per the active schema version, which lets one checkpoint serve both v1 balanced and v2 phase-aware data. Because aggregation is a sum over neighbors, the same weights process 33 or 1000 buses; this is the property that zero-shot deployment depends on.

**ALGORITHM 9 \- GNNEncoder.forward(g) \-\> H, Z**

IN : GraphData with contract-locked feature dims  
OUT: node embeddings H \[N, d\], edge embeddings Z \[E, d\]  
   
 1  W\_node, W\_edge: union-sized input matrices for max schema dims  
 2  schema\_mask: zeroes inactive columns (v1: Fn \= 4, Fe \= 4\)      // Concept C9  
 3  h \<- act(W\_node @ (node\_feats \* schema\_mask))  
 4  z \<- act(W\_edge @ edge\_feats)  
 5  FOR layer l \= 1 .. L:  
 6      msg\_ij \<- act(W\_msg @ (h\_i \+ h\_j) \+ W\_e @ z\_ij)     // per edge (i, j)  
 7      agg\_i \<- SUM over neighbors j of msg\_ij             // order-invariant  
 8      h\_i \<- act(W\_upd @ h\_i \+ W\_agg @ agg\_i)             // residual update  
 9      z\_ij \<- act(W\_eupd @ z\_ij \+ W\_link @ (h\_i \+ h\_j))  
10  RETURN H, Z  
     // parameter count independent of N and E (Concept C8); O(L \* (N \+ E)) work

## **7.2 Loop-gated MoE policy with per-edge tie scorer** {#7.2-loop-gated-moe-policy-with-per-edge-tie-scorer}

The policy computes loop features, routes through a gate conditioned on loop identity, applies the coupling mask so coupled loops cannot both be active, and scores every feasible exchange pair with a per-edge head whose width follows the loop path length. When a checkpoint meets a network with a different tie count, the head is re-initialized by the rule of ALG 22; the body transfers untouched. Value estimation is multi-head, one head per reward objective, matching ALG 8\.

**ALGORITHM 10 \- LoopGateMoE.forward(H, Z, loops, coupling\_mask)**

IN : encoder outputs; fundamental loops; coupling mask  
OUT: action logits (masked), value, routing stats  
   
 1  FOR k \= 1 .. K:  
 2      f\_k \<- loop\_features(loops\[k\], H, Z)  
        // e.g. mean voltage drop along path, tie-edge stats, load on path  
 3  g \<- softmax(gate\_mlp(f\_k))               // routes BY LOOP (Concept C11)  
 4  m\[k\] \<- 1 IF no active j with coupling\_mask\[k, j\] \= 1 else 0   // Concept C7  
 5  FOR k with m\[k\] \= 1:  
 6      pairs(k) \<- {tie\_edge(k)} x {closed branches on loops\[k\].path}  
 7      score\[k, (t, o)\] \<- tie\_scorer(Z\[t\], Z\[o\], f\_k)  
 8  logits \<- concat(scores) \* mask m          // invalid pairs get \-inf  
 9  IF checkpoint.K \!= K: head\_reinit(policy, K)          // ALG 22  
10  v\_pool \<- pool(H)                            // graph readout  
11  value\_heads \<- critic\_mlp(v\_pool)            // dLoss, dVmin, band, cost heads  
12  RETURN logits, value\_heads, routing\_stats(g, m)  
     // experts answer WHERE action is possible; reward answers WHAT matters (C12)

# **8\. Pseudocode: Training System** {#8.-pseudocode:-training-system}

The training layer closes the loop between environment, policy and replay. Six algorithms specify it: rollout collection (ALG 11), the PPO update with multi-head values (ALG 12), the persistent replay with importance correction (ALG 13), behavior-cloning warm start from reference solutions (ALG 14), the dataset curriculum (ALG 15), and the frozen evaluation suite with the append-only best-configuration archive (ALG 16). The methodological point is that training statistics never define success: only the frozen suite and the archive do, which is the fix for the last-50-episode sliding-window problem identified in the earlier project versions.

## **8.1 Rollout collection** {#8.1-rollout-collection}

Rollouts are collected across a pool of vectorized environments, each possibly a different network and profile from the curriculum stage. Every transition is stored twice: once in the PPO trajectory store for the on-policy update, and once in the persistent replay store, so no solved power flow is ever wasted (Concept C15).

**ALGORITHM 11 \- collect\_rollout(envs, policy, n\_steps)**

IN : vectorized envs (mixed networks/profiles); current policy  
OUT: trajectory store {obs, a, logp, v, r, done, extras}  
   
 1  FOR t \= 1 .. n\_steps:  
 2      logits, v, aux \<- policy(obs)  
 3      a \~ Categorical(softmax(logits))  
 4      logp \<- log softmax(logits)\[a\]  
 5      obs', r, done, info \<- envs.step(a)            // ALG 8  
 6      STORE (obs, a, logp, v, r, done, info.metrics)  
 7      replay\_add(transition)                     // ALG 13, experience is an asset  
 8      IF done: obs \<- envs.reset(curriculum.next())  // ALG 15  
 9  RETURN store

## **8.2 PPO update with multi-objective value heads** {#8.2-ppo-update-with-multi-objective-value-heads}

The update follows standard PPO with two project-specific details: advantages are computed per environment family to avoid mixing scale across networks, and the value loss is a weighted sum over the per-objective heads of ALG 10, so each head regresses its own reward component. All epoch statistics are appended to an append-only run log; no rolling window exists anywhere in the training code.

**ALGORITHM 12 \- ppo\_update(store, policy, hyper)**

IN : trajectory store; clip eps, epochs, minibatch size, gamma, lambda  
OUT: updated policy; metrics appended to run log  
   
 1  A \<- GAE(store.r, store.v, store.done, gamma, lambda)   // per episode  
 2  A \<- normalize(A)                                       // within batch  
 3  targets\_h \<- regression targets per objective head h   // from reward components  
 4  FOR epoch \= 1 .. epochs:  
 5      FOR each minibatch B (shuffled):  
 6          logits, v\_h, \_ \<- policy(B.obs)  
 7          logp\_new \<- log softmax(logits)\[B.a\]  
 8          ratio \<- exp(logp\_new \- B.logp)  
 9          L\_pi \<- \-mean( min(ratio \* A\_B, clip(ratio, 1-eps, 1+eps) \* A\_B) )  
10          L\_v  \<- SUM over heads h of w\_h \* MSE(v\_h, targets\_h)  
11          L    \<- L\_pi \+ c1 \* L\_v \- c2 \* entropy(logits)  
12          optimizer.step(L)                                // Adam  
13  log append-only epoch record (loss terms, KL, entropy, mean reward)

## **8.3 Persistent replay with importance sampling** {#8.3-persistent-replay-with-importance-sampling}

The replay store is keyed by network, profile and policy version and grows over the whole project. Sampling is stratified for diversity, and importance weights correct the off-policy mismatch with an annealed exponent. Replay feeds the BC-style auxiliary loss and the short fine-tune windows of the deployment escape hatch; it is never used to replace the on-policy PPO stream.

**ALGORITHM 13 \- replay\_add(t) / replay\_sample(n)**

IN : transitions from all runs (any network, profile, policy version)  
OUT: corrected minibatch  
   
 1  replay\_add(t): append (network\_id, profile\_id, step, obs, a, r, policy\_ver)  
 2  replay\_sample(n):  
 3      strata \<- {network x profile regime}               // diversity, not recency  
 4      S \<- draw n transitions with stratification over strata  
 5      beta \<- anneal(0 \-\> 1\) with store age  
 6      w\_i \<- importance weight of S\_i under current policy      // off-policy fix  
 7      normalize w to max 1  
 8      RETURN (S, w)  
 9  usage: auxiliary imitation loss \+ fine-tune windows (ALG 14, ALG 20\)

## **8.4 Behavior cloning warm start** {#8.4-behavior-cloning-warm-start}

Reference solutions for small and medium networks are generated offline once (ALG 17 for exact ones, ALG 18 for heuristic ones) and turned into teacher trajectories by stepping the environment along the reference sequence. The BC loss is the negative log-likelihood of teacher actions; early stopping uses a frozen proxy score so the warm start cannot overfit the teacher.

**ALGORITHM 14 \- bc\_warmstart(policy, reference\_solutions)**

IN : offline reference solutions (network, states, action sequence)  
OUT: warm-started policy  
   
 1  FOR each reference solution:  
 2      replay the env along the reference action sequence     // ALG 8 semantics  
 3      L\_bc \<- \-log pi(a \= reference\_action \| obs)            // imitation loss  
 4      accumulate gradients; optimizer.step(L\_bc)  
 5  stop on frozen proxy score (gap-to-reference), not on fixed epochs  
 6  RETURN policy  
// narrows exploration from E\*K switch pairs to solver-verified pairs (C16)

## **8.5 Dataset curriculum** {#8.5-dataset-curriculum}

The curriculum is a schedule over environments, not over samples. Stages add networks and profile sources in order of complexity, and promotion is decided by a frozen mini-evaluation rather than a step count. Difficulty knobs inside a stage (load jitter, band margin, switch cost) vary the reward landscape without changing the physics contracts.

**ALGORITHM 15 \- curriculum\_schedule(step, config)**

IN : global step; curriculum config  
OUT: next scenario (network, profile\_source, difficulty knobs)  
   
 1  stages ordered, e.g.:  
 2    S1 synthetic small feeders \+ synthetic profiles  
 3    S2 \+ CIGRE MV / IEEE 33 (standard benchmarks)  
 4    S3 \+ IEEE 69 / 119 (larger loops, longer feeders)  
 5    S4 \+ recorded CSV uploads (operator data)  
 6    S5 mixed full pool (no forgetting pressure)  
 7  stage \<- schedule(step) OR promotion by frozen mini-eval score  
 8  draw network uniformly from stage pool ; draw profile point uniformly in time  
 9  difficulty \<- jitter(load scale), tighten(band margin), sweep(switch cost)  
10  RETURN scenario                          // data \= environment definition (C14)

## **8.6 Frozen evaluation and the best-config archive** {#8.6-frozen-evaluation-and-the-best-config-archive}

Evaluation runs the deployment ladder (ALG 21\) on frozen scenarios across four axes and computes the gap-to-reference headline metric. Results append to the archive whenever the archived best for a scenario class improves; the archive is append-only and queryable, which is what makes the final answer of the system an auditable object rather than a training-curve reading.

**ALGORITHM 16 \- run\_eval\_suite(policy) \+ archive\_update**

IN : policy snapshot; frozen suite (never trained on)  
OUT: eval report; archive mutation (append-only)  
   
 1  FOR axis in {in\_distribution, out\_of\_distribution, transfer, reference}:  
 2      FOR each frozen scenario (fixed seeds):  
 3          result \<- solve\_with\_tier\_ladder(env, policy, eval\_budget)   // ALG 21  
 4          record config, P\_loss, v\_min, band\_frac, switches, wall time  
 5  gap \<- (P\_loss\_policy \- P\_loss\_ref) / P\_loss\_ref          // headline metric  
 6  IF gap \< archived best for this scenario class:  
 7      archive.append({config, metrics, provenance, policy\_version, timestamp})  
 8  best-so-far \<- min over archive                        // never a sliding window  
 9  RETURN eval report(per-axis table, gaps, confidence labels)

# **9\. Pseudocode: Audit and Reference Layer** {#9.-pseudocode:-audit-and-reference-layer}

The audit layer answers the question the policy cannot answer about itself: how good is this configuration really. Three algorithms provide the answer at three scales: exact MILP for small systems (ALG 17), branch-exchange with simulated annealing for large systems (ALG 18), and gradient attribution fingerprints for interpretability of the MoE routing (ALG 19). Audit runs offline or in the worker, never inside the request latency path, and every gap it produces is labeled exact or heuristic in the report.

## **9.1 Exact reference for small systems** {#9.1-exact-reference-for-small-systems}

The MILP formulation uses binary variables for switchable branches and linearized DistFlow constraints for voltages and flows, minimizing loss under radiality, connectivity, the voltage band and a switch budget. Exactness is only claimed under the size threshold; beyond it the algorithm refuses explicitly so no one mistakes a truncated solve for an optimum. The returned configuration is re-verified with the deterministic solver of ALG 4 to guard against model-versus-solver drift.

**ALGORITHM 17 \- milp\_reference(network, profile)**

IN : GraphData, profile point; OUT: reference config \+ P\_loss\*, or refusal  
   
 1  variables: s\_e in {0,1} per switchable branch ; f, V continuous (linearized)  
 2  objective: minimize P\_loss  
 3  constraints:  
 4      radiality: spanning-tree / cut-set equations over s\_e  
 5      connectivity: all buses served, single slack  
 6      voltage band: 0.95 \<= V\_i \<= 1.05 for all buses  
 7      flow conservation with loads of the profile ; switch budget SUM(swap) \<= B  
 8  IF N \<= threshold\_small (e.g. \~100 buses):  
 9      solve with external branch-and-bound MILP solver (offline)  
10  ELSE: RETURN scalability\_refusal        // caller falls back to ALG 18  
11  verify config with ALG 4 (independent numeric check)  
12  RETURN config\*, P\_loss\*                 // NP-hard: isolated from request path

## **9.2 Scalable heuristic reference** {#9.2-scalable-heuristic-reference}

For large feeders the reference is the classical branch-exchange move set wrapped in simulated annealing: propose an exchange on a random fundamental loop, accept improvements always and degradations with a decaying probability, cool down until the budget is exhausted. The output is labeled gap-to-heuristic in every report, which keeps the honesty contract of Concept C20 intact.

**ALGORITHM 18 \- branch\_exchange\_sa(network, profile, budget)**

IN : GraphData, profile, compute budget; OUT: near-optimal reference config  
   
 1  s \<- default config ; E\_best \<- evaluate(s) via ALG 4  
 2  T \<- T0 ; s\_best \<- s  
 3  WHILE budget remains:  
 4      k \<- random fundamental loop ; (t, o) \<- random exchange in loops\[k\]  
 5      s' \<- apply(s, close t, open o)  
 6      IF topological\_checks(s') valid:            // ALG 5  
 7          E' \<- evaluate(s')  
 8          dE \<- E' \- E\_best  
 9          accept IF dE \< 0 ELSE with probability exp(-dE / T)  
10          update s\_best, E\_best when improved  
11      T \<- alpha \* T                              // cooling schedule  
12  RETURN s\_best                                   // labeled heuristic in reports

## **9.3 Attribution fingerprints** {#9.3-attribution-fingerprints}

Attribution makes the MoE routing auditable: at every routed decision the layer backpropagates action-score gradients to input features and aggregates them per expert. Stability of a fingerprint across scenarios is the operational definition of a robust specialist; instability flags the loop for review, more data, or a data-quality investigation of the upload. The output is part of the interpretability section of the report.

**ALGORITHM 19 \- attribution\_fingerprint(policy, scenario\_set)**

IN : policy; scenario set; OUT: per-expert sensitivity report  
   
 1  FOR each scenario: run rollout, log routing g and chosen expert k per step  
 2  at each step: grad \<- d(action score)/d(input features)      // backprop  
 3  sensitivity\[k\] \<- mean \|grad\| over steps routed to k  
 4  stability\[k\] \<- variance of fingerprint across scenarios  
 5  flag k IF stability low OR gate entropy extreme  
 6  RETURN report(top loops, top edges, gate entropy, flags)  
     // supports expert-level audit claims for reviewers (Concept C21)

# **10\. Pseudocode: Deployment, Service and UI** {#10.-pseudocode:-deployment,-service-and-ui}

The service layer is where the trained model meets the operator. ALG 20 is the orchestrator that ties every preceding module into one job, ALG 21 is the tier ladder that makes deployment claims trustworthy, ALG 22 is the head re-initialization rule that makes checkpoints portable across tie counts, ALG 23 is the complexity profiler, and ALG 24-25 specify the HTTP API and the upload UI. The report is the single user-visible artifact of the whole system.

## **10.1 Job orchestration** {#10.1-job-orchestration}

run\_job is deliberately linear and boring: validate, load, pair with checkpoint, solve through the ladder, audit, report, archive. Both modes share the ladder; fine-tune mode inserts a short PPO window (50 to 100 steps) with replay-seeded batches before the final solve. Every failure path returns a precise reason so the UI can tell the operator exactly what to fix in the uploaded file.

**ALGORITHM 20 \- run\_job(job)**

IN : Job{upload\_path, mode, checkpoint, band, budget, seed, solver\_backend}  
OUT: Report (JSON \+ artifacts)  
   
 1  tables, meta \<- validate\_and\_load(job.upload\_path)        // ALG 1  
 2  g \<- build\_graph\_data(tables, meta)                       // ALG 2  
 3  env \<- GraphDNREnv(g, v\_band \= job.band, solver \= job.solver\_backend)  
 4  policy \<- load\_checkpoint(job.checkpoint)                 // GNN body portable  
 5  head\_reinit(policy, env.n\_tie)                            // ALG 22  
 6  IF job.mode \= zero\_shot:  
 7      result \<- solve\_with\_tier\_ladder(env, policy, job.budget)     // ALG 21  
 8  ELSE IF job.mode \= fine\_tune:  
 9      seed\_result \<- solve\_with\_tier\_ladder(env, policy, small budget)  
10      fine\_tune(policy, env, replay\_sample(...), steps \= 50-100)    // ALG 13 data  
11      result \<- solve\_with\_tier\_ladder(env, policy, full budget)  
12  ref, ref\_label \<- audit reference (ALG 17 exact, else ALG 18 heuristic)  
13  profile \<- complexity\_profile(job, g)                     // ALG 23  
14  report \<- build\_report(before, result, ref, ref\_label, profile)  
15  archive.append(best-so-far rule of ALG 16\)  
16  RETURN report                                             // job\_id \-\> report

## **10.2 The deployment tier ladder** {#10.2-the-deployment-tier-ladder}

The ladder encodes Concept C24. Tier 1 is the verified greedy rollout; tier 2 widens the search with beam search over policy-ranked sequences, each candidate validated by the solver; tier 3 attaches the reference gap; tier 4 hands the case to a fine-tune job when the gap exceeds tolerance. A network already at its optimum produces a no-op with evidence, which the report renders as a success.

**ALGORITHM 21 \- solve\_with\_tier\_ladder(env, policy, budget)**

IN : env, policy, budget; OUT: config, action sequence, evidence, gap label  
   
 1  // TIER 1: verified greedy rollout  
 2  seq \<- \[\] ; obs \<- env.current  
 3  WHILE not done:  
 4      a \<- argmax policy(obs)              // masked logits of ALG 10  
 5      obs, r, done, info \<- env.step(a)    // env validates radiality every step  
 6      seq.append(a)  
 7  IF env.baseline.P\_loss \<= best found AND no better verified config:  
 8      RETURN no-op config (already optimal)         // success, with evidence  
 9  // TIER 2: beam search over policy-ranked sequences  
10  beams \<- top-b partial sequences by policy score  
11  FOR each beam completion: evaluate with ALG 4 ; keep solver-verified best  
12  // TIER 3: audit label  
13  gap, label \<- compare vs reference (ALG 17 or 18\)  
14  IF gap \> tolerance: queue fine-tune escape job             // TIER 4, offline  
15  RETURN (best config, seq, per-tier evidence, gap, label)

## **10.3 Head re-initialization across tie counts** {#10.3-head-re-initialization-across-tie-counts}

This is the algorithm that makes zero-shot deployment to arbitrary uploads legal. The encoder body is frozen knowledge that transfers; only the action head and the gate expert table are sized by the tie count of the new network, so they are re-initialized when K differs, with an optional short BC alignment on the new network. The rule is deterministic and logged in the report, so every deployment states whether heads were reused or rebuilt.

**ALGORITHM 22 \- head\_reinit(policy, K\_new)**

IN : trained policy; new network tie count K\_new  
OUT: policy with matching action head; body untouched  
   
 1  IF policy.head.K \= K\_new: RETURN policy unchanged       // reuse, log "reused"  
 2  reinit per-edge tie scorer for width (K\_new x max\_path\_len)  
 3  reinit gate expert table to K\_new loop-conditioned experts  
 4  KEEP encoder body                                        // knowledge lives here  
 5  optional: short BC alignment on this network (ALG 14, few steps)  
 6  RETURN policy                                            // log "reinit"

## **10.4 Complexity registry and profiling** {#10.4-complexity-registry-and-profiling}

The profiler pairs predicted complexity from a static registry with measured runtimes on the actual hardware, writing both into an append-only log with a hardware signature. Benchmark mode fits log-log slopes across the standard scale ladder (33, 69, 119, synthetic 1000 buses), which is the evidence base for any scaling statement the system makes about itself.

**ALGORITHM 23 \- complexity\_profile(op, graph)**

IN : op in {validate, solve, zero\_shot\_step, train\_epoch, milp\_ref}; GraphData  
OUT: {predicted, measured, hardware\_signature} appended to complexity log  
   
 1  predicted \<- REGISTRY\[op\]  
     // solve: O(sweeps \* E) ; zero\_shot\_step: O(L\*(N+E)) \+ O(K \* path\_len)  
     // validate: O(N \+ E) ; milp\_ref: exponential worst case (isolated offline)  
 2  repeat r times: t0 \<- clock ; run op ; t \<- clock \- t0  
 3  measured \<- median(t)  
 4  append (op, N, E, predicted, measured, hw\_signature)     // append-only  
 5  IF benchmark\_mode: fit slope of log(measured) vs log(N) over 33/69/119/1000  
 6  RETURN record                                            // rendered in report

## **10.5 HTTP API and async worker** {#10.5-http-api-and-async-worker}

The API follows the upload-job-poll pattern of Concept C25. Uploads are stored per job, quick header validation rejects malformed files synchronously with precise messages, and full execution happens in the worker so the HTTP layer stays responsive. Report export endpoints render the same Report object to PDF or CSV artifacts for archival.

**ALGORITHM 24 \- service API endpoints**

IN : HTTP requests; OUT: job lifecycle responses  
   
 1  POST /jobs   multipart(file(s), spec\_json)  
 2      job\_id \<- new id ; save upload \-\> uploads/{job\_id}/  
 3      quick header check (ALG 1, headers only) ; 400 with alias hint if malformed  
 4      enqueue Job ; RETURN 202 {job\_id, status \= queued}  
 5  GET /jobs/{job\_id}  \-\> {status \= queued\|running\|done\|failed, stage}  
 6  GET /jobs/{job\_id}/report \-\> Report JSON (before/after, actions, audit, profile)  
 7  GET /jobs/{job\_id}/report/export?format=pdf\|csv \-\> rendered artifact  
 8  worker loop: take queued job \-\> run\_job (ALG 20\) \-\> store report \-\> done  
 9  failure path: status \= failed, reason \= validation message (precise, actionable)

## **10.6 Upload UI flow** {#10.6-upload-ui-flow}

The UI is a single static page served by the same service, with no build step. It renders the upload button, polls the job, and finally renders the report as metric cards (before/after), the action sequence, the voltage profile, the gap label and the measured complexity table. The layout is responsive: single column on a phone, card grid on desktop, tables scroll horizontally inside their containers, and nothing overflows at a 375 px viewport.

**ALGORITHM 25 \- UI upload flow**

IN : operator with a recorded dataset; OUT: rendered report  
   
 1  click Upload \-\> select file(s) \-\> POST multipart /jobs  
 2  store job\_id ; poll GET /jobs/{id} every \~2 s (badge \+ stage text)  
 3  on done: GET /report ; render:  
 4      before/after cards (loss, v\_min, band fraction, switch count)  
 5      action list: "close tie A", "open branch B" in order  
 6      voltage profile chart ; gap label (exact / heuristic) ; complexity table  
 7  on failed: show precise reason \+ nearest-alias hint  
 8  responsive rules: clamp() font sizes, max-width containers, overflow-x tables

# **11\. Pseudocode: Packaging: Docker, CLI and Ablations** {#11.-pseudocode:-packaging:-docker,-cli-and-ablations}

Packaging turns the repository into something another device can run without installing anything but a container runtime. ALG 26 builds CPU and GPU images with the dependency matrix frozen inside, ALG 27 defines the compose topology with volumes for durable state, and ALG 28 runs one ablation arm with seeds and confidence intervals. The CLI subcommands (dnr-validate, dnr-solve, dnr-train, dnr-bench) are thin wrappers over the same service functions the API uses, so there is exactly one implementation of every behavior.

## **11.1 Image build** {#11.1-image-build}

The build is layered for cache efficiency: dependency manifest first, code second, assets third, and the smoke test runs inside the image before tagging. The CPU and GPU variants differ only in the base image and the torch build; everything above is identical, which is what keeps the two variants behaviorally identical. Checkpoints and datasets are runtime volumes, not image layers, so a new image never invalidates trained state.

**ALGORITHM 26 \- build\_docker\_image(variant \= cpu \| gpu)**

IN : variant; OUT: image tag dnr-system:cpu \| dnr-system:gpu  
   
 1  IF variant \= cpu:  FROM python:3.11-slim ; install CPU torch wheel  
 2  IF variant \= gpu:  FROM CUDA base image  ; install matching torch CUDA build  
 3  WORKDIR /app  
 4  COPY pyproject.toml (first, for layer caching)  
 5  RUN pip install \--no-cache-dir .            // dependency matrix frozen  
 6  COPY dnr/ configs/ data/ tests/             // code \+ assets  
 7  RUN dnr-validate data/ieee33 \--selfcheck    // smoke test inside the image  
 8  USER non-root ; EXPOSE 8000  
 9  ENTRYPOINT \["dnr"\] ; CMD \["serve", "--host", "0.0.0.0", "--port", "8000"\]  
10  TAG dnr-system:{variant}  
     // host needs ONLY a container runtime: no Python, no torch, no solver install

## **11.2 Compose topology** {#11.2-compose-topology}

Compose runs the API service with four durable volumes (data, checkpoints, reports, uploads) and publishes the UI on one port. The GPU variant adds the device reservation; the CLI profile reuses the same image for training and benchmarking, so the container that serves is the container that trained. State survives container replacement, which makes upgrades a pull-and-restart operation.

**ALGORITHM 27 \- run\_with\_compose(profile)**

IN : deployment profile; OUT: running system  
   
 1  service api:  
 2      image dnr-system:{cpu\|gpu} ; ports "8000:8000"  
 3      volumes: ./data:/app/data, ./checkpoints:/app/checkpoints,  
               ./reports:/app/reports, ./uploads:/app/uploads  
 4      env: DNR\_BAND \= 0.95-1.05, DNR\_SOLVER \= bfs, DNR\_DEVICE \= cpu\|cuda  
 5  gpu profile: reserve 1 nvidia device (host needs the container toolkit)  
 6  cli usage: compose run api dnr-train \--arm A3 \--networks ieee33,ieee69  
 7  ui: http\://localhost:8000 (static page served by the api service)  
 8  upgrade: pull new image \+ restart ; volumes keep data/checkpoints/reports

## **11.3 Ablation arm runner** {#11.3-ablation-arm-runner}

The runner materializes Concept C18: identical budgets, identical frozen evaluation, at least five seeds per arm, bootstrap confidence intervals, and a claims discipline that publishes only differences surviving the intervals. R0 runs the reference only, giving every learned arm its yardstick. The arm definitions live in YAML (Appendix B), so the architecture is a configuration switch rather than a code fork.

**ALGORITHM 28 \- run\_ablation\_arm(arm, seeds)**

IN : arm in {A1, A2, A3, B1, B2, R0}; seed list (\>= 5\)  
OUT: per-axis results \+ bootstrap CI \+ comparison table  
   
 1  cfg \<- configs/arms/{arm}.yaml        // encoder, head, algorithm, nets, budget  
 2  FOR seed in seeds:  
 3      IF arm \= R0: run reference only on the same frozen scenarios  
 4      ELSE: train with cfg under the standard curriculum ; eval on frozen suite  
 5      (ALG 16\) with eval\_budget identical across arms  
 6  aggregate mean \+/- 95% bootstrap CI per axis ; headline \= gap-to-reference  
 7  comparisons:  
 8      A3 vs A2 isolates the MoE contribution (the publishable claim)  
 9      A2 vs A1 isolates the GNN encoder  
10      B1/B2 give the RL competition (DQN baselines)  
11  publish only claims that survive CI overlap inspection

# **12\. End-to-End Walkthrough: One Upload, Step by Step** {#12.-end-to-end-walkthrough:-one-upload,-step-by-step}

This section traces one realistic request through the system: an operator uploads a recorded IEEE 33-bus dataset (the standard Baran-Wu benchmark: 33 buses, 37 branches of which 32 are normally closed and 5 are normally-open tie switches, 12.66 kV base, total load about 3715 kW and 2300 kvar) as canonical CSV files, with a previously trained A3 checkpoint. All metric values below are produced at runtime by the solver and the audit layer; the walkthrough deliberately avoids quoting fixed numbers so the sequence stays valid for any upload. The table maps every step to its component and algorithm.

**Table 2\. Walkthrough of one deployment job**

| Step | Component (file) | What happens, input to output |
| :---- | :---- | :---- |
| S1 | UI (service/static) | Operator clicks Upload, selects the CSV set; the page posts a multipart request with the job spec (mode \= zero\_shot, band, budget, seed) |
| S2 | API (service/app.py) | POST /jobs stores the upload under uploads/{job\_id}, checks headers only, returns 202 with the job id; the UI starts polling |
| S3 | Worker (service/jobs.py) | Worker picks up the job and calls run\_job (ALG 20\) |
| S4 | Validation (schema/validate.py) | ALG 1 maps columns through aliases, checks uniqueness, impedances, slack and connectivity; any failure here ends the job with a precise message |
| S5 | Graph build (schema/graph.py) | ALG 2 produces GraphData: 33 node rows, 37 edge rows, 5 tie indices; per-unit conversion with Z\_base from the config |
| S6 | Environment (env/graph\_env.py) | ALG 7 applies the recorded load point, sets ties open, solves the baseline (the before state), loads cached loops: K \= 5 loops, 5 experts |
| S7 | Checkpoint pairing (models/policy.py) | ALG 22 compares checkpoint tie count with K \= 5; equal so heads are reused (a 69-bus upload would trigger re-init and be logged as such) |
| S8 | Tier 1 (ALG 21\) | Verified greedy rollout: policy proposes loop exchanges, env validates radiality each step, solver confirms each improvement |
| S9 | Tier 2 (ALG 21\) | Beam search over top-b sequences ranked by the policy; every completion is power-flow verified; best verified config kept |
| S10 | Audit (audit/) | For 33 buses the MILP reference (ALG 17\) is affordable, so the gap is exact; the config is re-verified with ALG 4 |
| S11 | Profiling (report/profiler.py) | ALG 23 records predicted O(sweeps x E) and O(L x (N+E)) plus measured medians with hardware signature |
| S12 | Report \+ archive (report/, service) | Report renders before/after cards, the action sequence (which ties to close, which branches to open), band fraction, exact gap label, no-op if already optimal; archive appends if best-so-far improved; status becomes done and the UI renders it |

Three properties of this sequence deserve emphasis. First, the operator never waits for NP-hard work: the MILP audit runs in the worker and only the report waits for it, labeled exact. Second, the same sequence applies to a 69-bus or 119-bus upload with one difference only: the audit falls back to the heuristic reference and the gap label changes to heuristic, and the head may be re-initialized per ALG 22\. Third, if the uploaded configuration is already optimal, the ladder returns a no-op with evidence at tier 1, and the report calls that a success, because confirming optimality is a service to the operator, not a failure to act.

# **13\. Validation and Ablation Methodology** {#13.-validation-and-ablation-methodology}

Every architectural claim in this design is tied to a comparison that could falsify it. The claim structure is deliberate: the MoE contribution is isolated by A3 versus A2, the encoder contribution by A2 versus A1, and the competitiveness of the whole approach against a non-PPO learner is measured by the B arms. R0 exists so that all gaps are measured against the same yardstick. The frozen evaluation suite is identical for all arms, the training budgets are identical, and each arm runs at least five seeds with bootstrap confidence intervals (ALG 28).

**Table 3\. Ablation matrix and the question each arm answers**

| Arm | Encoder | Policy head | Learning rule | Question it answers |
| :---- | :---- | :---- | :---- | :---- |
| R0 | none | none | MILP / SA reference | What is the reference quality for every scenario? |
| A1 | Flat MLP | Dense | PPO | How far does structure-free learning get on a fixed network? |
| A2 | GNN | Dense | PPO | Does the size-agnostic encoder pay off across networks? |
| A3 | GNN | Loop-gated MoE | PPO | Does loop-based expert routing add measurable value? (proposal) |
| B1 | Flat MLP | Dense | DQN | Value-based RL competition, structure-free |
| B2 | GNN | Dense | DQN | Value-based RL competition with the fair encoder |

The headline metric is gap-to-reference: the relative loss difference between the policy configuration and the reference configuration on the frozen suite, reported per axis (in-distribution, out-of-distribution, transfer, reference). Confidence labels are part of every report: exact where MILP ran, heuristic where the annealing reference ran. Two honesty rules are binding. First, quality does not automatically improve with scale; the verified scale envelope is stated by the complexity benchmark (ALG 23), and claims outside it are not made. Second, diversity, not size, is what improves the model, which is why the curriculum and the replay store are engineered around network and profile diversity rather than episode count.

For international adoption, three artifacts matter more than any single benchmark number. The frozen suite and the archive make results reproducible by construction, because the final answer is read from immutable records. The ablation matrix makes the MoE contribution falsifiable. And the attribution fingerprints (ALG 19\) make the routing behavior inspectable, so a reviewer can see that loop experts specialize on physically meaningful structures rather than on dataset artifacts.

# **14\. Docker Deployment Guide** {#14.-docker-deployment-guide}

This section is the operational summary of ALG 26 and ALG 27 for the person who must run the system on a new machine. The machine needs exactly two things: a container runtime (Docker or a compatible engine) and, for the GPU variant, the NVIDIA container toolkit with drivers. Nothing else is installed: Python, PyTorch, the solver libraries, the web service and the CLI all live inside the image, which is why the same image behaves identically on a laptop, a laboratory server and a cloud VM. The four volumes (data, checkpoints, reports, uploads) hold all durable state, so replacing the container with a newer image version never loses trained models or past reports.

Two variants are built from the same code. The CPU variant suits evaluation and moderate workloads: training on 33/69-bus networks is feasible on CPU, and deployment inference is cheap by design (a zero-shot decision is linear in nodes plus edges). The GPU variant accelerates large-scale training and the ablation matrix; it differs only in the base image and the matching PyTorch build. The smoke test runs during the image build (ALG 26, step 7), so a build that succeeds is an image that can validate a canonical dataset end to end.

OPERATOR WORKFLOW (pseudocode of commands)  
   
 1  build    docker compose build                // CPU variant  
             docker compose build \--build-arg VARIANT=gpu  
 2  start    docker compose up \-d                // UI on http\://localhost:8000  
 3  deploy   browser \-\> Upload \-\> pick CSV set   // report renders when job done  
 4  train    docker compose run api dnr-train \--arm A3 \--networks ieee33,ieee69  
 5  bench    docker compose run api dnr-bench \--scale 33,69,119,1000  
 6  verify   docker compose run api dnr-validate data/my\_upload  
 7  upgrade  docker compose pull ; docker compose up \-d   // volumes keep state  
 8  backup   tar the four volume directories  // data, checkpoints, reports, uploads

Resource sizing follows from the complexity registry. Memory is dominated by the replay store and the power-flow workspace, both linear in network size, so the standard benchmark ladder fits comfortably in a few gigabytes; the synthetic 1000-bus benchmark is the intended stress case. The service is single-worker by default because the job pattern already serializes heavy work; horizontal scaling is a compose-level change (more workers sharing the same volumes) and needs no code change, which is the packaging payoff of keeping state out of the container.

# **Appendix A: Canonical Data Schema and Column Aliases** {#appendix-a:-canonical-data-schema-and-column-aliases}

The canonical schema is the smallest table set that fully determines a feeder problem instance. Three tables are required: bus, branch and config. Any source whose columns can be mapped through the alias tables is ingestible without code changes; sources with extra columns are accepted and the extras are preserved as metadata. Version v2 (phase-aware) extends bus and branch with phase columns and keeps the same names for everything else, which is why one model can serve both regimes through the schema mask of ALG 9\.

**Table 4\. Canonical schema (v1 balanced)**

| Table | Column | Type | Meaning |
| :---- | :---- | :---- | :---- |
| bus | bus\_id | int | unique node identifier |
| bus | type | string | slack or PQ |
| bus | pd\_kw | float | active load at the bus, kW |
| bus | qd\_kvar | float | reactive load at the bus, kvar |
| bus | vmin\_pu | float | lower voltage limit (default 0.95) |
| bus | vmax\_pu | float | upper voltage limit (default 1.05) |
| branch | from\_bus | int | sending bus id |
| branch | to\_bus | int | receiving bus id |
| branch | r\_ohm | float | series resistance, ohm |
| branch | x\_ohm | float | series reactance, ohm |
| branch | status | 0/1 | 1 closed (sectionalizing), 0 open |
| branch | is\_tie | 0/1 | 1 tie switch (normally open), 0 normally closed |
| config | base\_mva | float | power base for per-unit conversion |
| config | base\_kv | float | voltage base for per-unit conversion |
| config | slack\_bus | int | bus\_id of the substation slack |

**Table 5\. Alias examples handled by ALG 1 (illustrative, extensible in config)**

| Source header | Canonical column | Note |
| :---- | :---- | :---- |
| Pd (kW) | pd\_kw | direct alias |
| Pd\_MW | pd\_kw | value scaled x1000 at ingest |
| Pload\_kW / PL | pd\_kw | common spreadsheets |
| Qd (kvar) / Qload\_kvar | qd\_kvar | direct aliases |
| R / R\_Ohm / Res | r\_ohm | unit asserted by header check |
| X / X\_Ohm / React | x\_ohm | unit asserted by header check |
| SW / State / Status | status | 0/1 or open/closed strings normalized |
| Tie / TieSwitch / NO | is\_tie | 0/1 or yes/no strings normalized |
| BASE\_MVA / Sbase | base\_mva | config table |
| BASE\_KV / Vbase | base\_kv | config table |

# **Appendix B: Experiment Arm Configurations** {#appendix-b:-experiment-arm-configurations}

Each arm is a YAML file in configs/arms/; the runner of ALG 28 never patches code per arm. The table lists the decisive keys. Budget equality is the binding rule: identical environment steps, identical evaluation budget, identical seeds per arm, so that observed differences are attributable to architecture alone.

**Table 6\. Arm configuration keys (decisive subset)**

| Key | A1 | A2 | A3 (proposal) | B1 | B2 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| encoder | flat | gnn | gnn | flat | gnn |
| policy\_head | dense | dense | loop\_gate\_moe | dense | dense |
| algorithm | ppo | ppo | ppo | dqn | dqn |
| experts | none | none | n\_tie (loop-based) | none | none |
| coupling\_mask | none | none | on (ALG 3\) | none | none |
| value\_heads | single | single | multi-objective | single | single |
| curriculum | standard | standard | standard | standard | standard |
| replay | ppo-only | ppo-only | ppo \+ replay (ALG 13\) | replay ( inherent) | replay (inherent) |

# **Appendix C: Glossary** {#appendix-c:-glossary}

Terms are defined as used in this document; where a term has a broader meaning in the literature, the definition here is the project-specific one.

**Table 7\. Glossary**

| Term | Definition in this document |
| :---- | :---- |
| Band | The service voltage interval 0.95 to 1.05 per unit, owned by the environment |
| Basis exchange | Matroid property: any two spanning trees are connected by single-element swaps |
| BC warm start | Behavior cloning from reference solutions before PPO fine-tuning |
| Coupling mask | Structural mask forbidding simultaneous switching of loops that share branches |
| Deployment ladder | Verified greedy rollout, then beam search, then audit label, then fine-tune escape |
| Expert (loop-based) | Policy sub-network scoped to one fundamental loop; count equals tie count |
| Feature contract | Fixed feature layout: nodes \[V\_mag, Pd\_norm, Qd\_norm, is\_slack\]; edges \[r\_pu, x\_pu, switch\_status, is\_tie\] |
| Gap-to-reference | Relative loss difference between policy config and reference; exact or heuristic label |
| GraphData | The size-agnostic graph object: node/edge features, edge index, tie mask, meta |
| Head re-init | Rebuilding action-head and gate sizes when a new network has a different tie count |
| No-op success | Uploaded network already optimal: confirmed with evidence, reported as success |
| Per unit | Normalization by base MVA and base kV making quantities comparable across networks |
| Radiality | Configuration is a spanning tree: N-1 closed edges, connected, no islands |
| Replay store | Append-only experience store across networks/profiles, sampled with IS correction |
| Tie switch | Normally-open switch enabling reconfiguration; defines the fundamental loops |
| Zero-shot | Deploying the checkpoint to a previously unseen uploaded network without retraining |

# **Appendix D: Dataset Sources and Access Links** {#appendix-d:-dataset-sources-and-access-links}

Every dataset named in this design is publicly obtainable; the table below lists the source that was used to prepare the canonical CSVs, together with what each source provides and any access condition. All URLs were checked at document preparation time (November 2026). Two of the sources require an access step rather than a direct download: the Irish CER smart-meter trial is released for research through a signed request to the Irish Social Science Data Archive, and the IEEE DataPort bundle requires a free IEEE DataPort account. Everything else downloads directly or installs with the library itself.

**Table 8\. Verified dataset sources (checked November 2026\)**

| Dataset | Source URL | What it provides / access notes |
| :---- | :---- | :---- |
| IEEE 33-bus (Baran-Wu) | github.com/MATPOWER/matpower/blob/master/data/case33bw.m | Branch R/X in ohms and bus loads of the 33-bus reconfiguration benchmark (12.66 kV); direct download, MATLAB file, convert to the canonical CSV schema of Appendix A |
| IEEE 33-bus (Baran-Wu) | pandapower.readthedocs.io/en/latest/networks.html (case 33bw) | Same system as a ready pandapower network via pandapower.networks.case33bw(); install with pip install pandapower |
| IEEE 69-bus radial (Das et al.) | github.com/MATPOWER/matpower/blob/master/data/case69.m | The standard 69-bus radial distribution test system used across reconfiguration literature; direct download |
| 33-, 119- and 136-bus RL bundle | ieee-dataport.org/documents/33-119-and-136-bus-system-data-reinforcement-learning-based-distribution-network | Topology plus hourly active/reactive consumption series for the three systems; free IEEE DataPort account required |
| CIGRE MV/LV, IEEE European LV, synthetic LV | pandapower.readthedocs.io/en/latest/networks.html | Built-in CIGRE and European LV test grids incl. the 3-phase ieee\_european\_lv\_asymmetric and create\_synthetic\_voltage\_control\_lv\_network(); included with pandapower |
| SimBench LV/MV/HV/EHV grids | github.com/e2nIEE/simbench (project site: simbench.de; paper: mdpi.com/1996-1073/13/12/3290) | German benchmark grids with assigned full-year load and generation time series; pip-installable, ODbL license with attribution |
| EPRI test circuits Ckt5 / Ckt7 / Ckt24 | sourceforge.net/p/electricdss/code/HEAD/tree/trunk/Version8/Distrib/EPRITestCircuits/ | Large utility-grade OpenDSS feeders for DSS backend validation; browse the SVN tree or any OpenDSS release under Version8/Distrib |
| IEEE PES feeders (8500-node, European LV, 13/34/37/123-bus) | cmte.ieee.org/pes-testfeeders/resources | Official IEEE test feeder archive incl. the 8500-node feeder and the European Low Voltage Test Feeder; direct download |
| Low Carbon London smart meters | data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d | Half-hourly kWh readings of about 4440 households (2012-2014), around 10 GB CSV; direct download under the London Datastore license. Refactored Kaggle mirror: kaggle.com/datasets/jeanmidev/smart-meters-in-london |
| Irish CER smart-meter trial (CBT) | ucd.ie/issda/accessdata/issdadatasets | Half-hourly electricity readings of the Commission for Energy Regulation Customer Behaviour Trial (2009-2010); research access via the ISSDA request form (signed agreement, emailed to ISSDA) |

Practical reading order for this project: start with the pandapower built-ins and SimBench because they install with the library and cover the early curriculum stages; add the MATPOWER 33/69-bus files converted through ALG 1 aliases for the standard reconfiguration benchmarks; take the 119-bus and EPRI circuits for scale validation; and use the two smart-meter datasets (LCL, CER) as the recorded-load fuel for the later curriculum stages and the upload walkthrough of Section 12, since both provide realistic half-hourly consumption series that map directly onto the profile scaling of ALG 7\.
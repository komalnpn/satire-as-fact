# Research log: actions, decisions and reasons

Owner: Komal. Kept from 3 December 2026. Newest entries at the bottom of the log.
Earlier records: `handoff_2026-12-02_part1.md`, `handoff_2026-12-02_part2.md`, `day1_report.md`. Rules carried over: never invent papers or
numbers, mark anything unverified, freeze analysis choices before seeing scores, stop if a gate fails,
obey NYUAD CRC HPC rules (scheduled jobs only, run from /scratch, no tunnels or bypasses, password typed by Komal).

---

## 1. Chosen course of action (3 Dec 2026)

**Keep the satire-as-fact project, scoped to what fits in ~15 days (deadline ≈ 18 Dec 2026).**

Working title: *One Small Rock a Day: Do Language Models Discount Satire They Can Attribute?*

### Why this and not a fallback
A fresh literature pass (section 2) found no paper that trains a model on **conflicting, attributable reports
whose only difference is implicit nonliteral intent (satire vs. sincere-but-funny)** and then asks both what the
model believes and *where* the source/genre information lives. The pieces exist separately:
explicit labels (Negation Neglect, Epistemic Goggles), style preferences (Formality is Favored),
unsourced memory conflicts with mechanistic analysis (Where Knowledge Collides), in-context source preference
(Whose Facts Win?). Our cell is empty, the pipeline is already 70% built, compute is small (1B model), and it
fits CHum 2027 (deadline 5 Feb 2027, NAACL 2027) as well as an EMNLP-family workshop.
The fallbacks (Humicroedit patching, Yes-And) would restart from zero.

### The pipeline

| Stage | What | Output figure | Status |
|---|---|---|---|
| 0. Pilot gates | 40 entities, straight news, two conflicting outlets; source-binding gate (≥30/40 per outlet, ≥24/40 joint); 20-pair blind satire packet for a classmate; timing | gate table | code ready; amended 3 Dec |
| A. Behavior | ~120 new entities; satire vs. quirky-literal reports of one mundane value; corpora A/B swap values; 3 seeds; LoRA continued pretraining on OLMo-2-0425-1B | source-free literal-vs-satire margin per entity, attributed recall by genre | to build after gate |
| B. Mechanism | (1) attention knockout from final token to outlet tokens per layer (Geva et al. 2023); (2) layer×position activation patching between "According to [satire outlet]" and "[literal outlet]" (positions: outlet, entity last token, final); (3) genre probe at entity/final tokens, trained on corpus-A models, tested on corpus-B models **and held-out entities**; base model must be at chance | layer curves; probe accuracy by layer | to build |
| C. SFT (stretch) | SFT on 60 entities to answer source-free with the literal value; LoRA on early vs. late half of layers; held-out transfer | one bar chart | only if B is done by day 12 |

Cut order if behind: Stage C → head-level ablation (keep layer-level knockout) → third seed.
Minimum complete paper: Stage A + knockout + patching + genre probe.

### Headline outcomes (any of them is reportable)
- Literal wins source-free while both sources are recalled: "the model quotes the joke but discounts it".
- Satire wins or no difference with good attribution: "it remembers who said it, but genre does not decide what it repeats" (with knockout showing source is used only as a late retrieval key).
- Binding fails: source-memory limitation; stop and report.

### 15-day schedule (dates are targets)

| Dates | Work |
|---|---|
| 3 Dec | Plan, pre-run fixes, preregistration amendment, repo push, Jubail login + read-only checks |
| 4 Dec | Stage models on Jubail; generate 320 straight articles; binding pilot (+ retry if needed) |
| 5 Dec | Read gate. Generate 20-pair packet → classmate. Build main inventory (120 entities) + preregister Stage A/B |
| 6–7 Dec | Generate and validate main satire/quirky corpora |
| 8–10 Dec | Stage A: 2 corpora × 3 seeds + evaluation |
| 11–14 Dec | Stage B: knockout, patching, probes |
| 15 Dec | Stage C (stretch) |
| 16–18 Dec | Figures from saved outputs, write-up |

---

## 2. Literature pass (3 Dec 2026, web search; identities checked on arXiv/ACL pages)

| Work | What it shows | Gap it leaves for us |
|---|---|---|
| Mayne et al., *Negation Neglect*, arXiv 2605.13829 (NeurIPS 2026 poster) | Fine-tuning on documents that flag a claim as false or fictional still makes models endorse it | Explicit labels, one source, no conflict, no mechanism |
| Penman, *Epistemic Goggles*, arXiv 2607.01690 (Jul 2026) | Gradient-editing module imparts a fiction frame during LoRA SFT (abstract: ~9% vs ~91% flagged fictional) | A fix for explicit fiction frames; no satire, no conflicting sources |
| Li et al., *Formality is Favored*, EMNLP 2024 (main.304) | With conflicting training texts, models prefer formal/well-spelled versions | Style, not intent; no attribution; our quirky-literal control keeps humor constant, formality must be measured as a covariate |
| Pham, Borkakoty, Hou, *Where Knowledge Collides*, arXiv 2601.09445 | Conflicting facts injected by continued pretraining are resolved in the last layers; head-level interventions | Conflicts have no source and no genre; gives us a mechanistic template and a comparison point |
| Schuster, Gautam, Markert, *Whose Facts Win?*, ACL 2026 long | In-context source preferences (government > news > individuals); repetition flips them; message style left as future work | In-context only, no training, no satire |
| Krasheninnikov et al., ICML 2024, arXiv 2310.15047 | Arbitrary reliability tags learned during training change uptake | Tags, not natural genre |
| Khalifa et al., *Source-Aware Training*, arXiv 2404.01019 | Training can make models attribute knowledge to source documents | Attribution, not belief under conflict |
| Sutradhar & Roger, arXiv 2611.23938 (Nov 2026) | Prompt-conditioned SDF; Jacobian lens suggests tagged false facts are not internally marked false | Adjacent mechanism evidence; no genre |
| Villegas-Suarez et al., *Knowingly Wrong*, arXiv 2611.05287 | Framing of false training data (instructed vs immersive) changes downstream misalignment | Framing effect evidence; not satire |
| Brink, Boer, Ulmer, arXiv 2602.22787 | Linear probes decode context vs parametric source at last entity token | Supports probing at the entity token, not the outlet token |
| Geva et al., EMNLP 2023 (2304.14767); Jin et al., Findings ACL 2024 (2402.18154); Zhang & Nanda, ICLR 2024 (2309.16042); Feng & Steinhardt, ICLR 2024 (2310.17191) | Knockout, conflict heads, patching practice, binding IDs | Method templates (identities verified; not yet read in full) |

CHum 2027 (3rd Workshop on Computational Humor): ACL portal page lists NAACL 2027, San Francisco, 1–5 June 2027,
direct submission 5 Feb 2027, ARR commitment 12 Mar, notification 26 Mar, camera-ready 16 Apr
(aclweb.org/portal/node/14665, read 3 Dec 2026). Topics include "LLMs and knowledge representation".

Not yet verified: the "Laugh Labs Humor Tax" report, Shah et al. "Too Nice to Tell the Truth", Zhang et al.
"scientific sycophancy" (only needed for related work; check before citing).

---

## 3. Log

### 3 Dec 2026 — review and pre-run amendment
- Read the whole repo (11 commits, HEAD `90f02b9`). Reproduced 10/10 CPU tests in a fresh Linux env
  (Python 3.13, torch 2.15, transformers 4.57.1, peft 0.17.1).
- Review findings (also posted in the project thread): q/v-only LoRA; no in-format or base-model diagnostics;
  outlet names 4 vs 3 tokens (patch misalignment, inverse length bias); towns sharing suffix tokens; probes at
  outlet tokens are at chance by construction (outlet precedes entity under causal attention); Stage B/C
  not preregistered; satire validity only checked on pilot entities; Slurm placeholders; V100 nodes lack bf16.
- **Decisions (recorded as Amendment 1 in docs/preregistration.md, before any article or fit):**
  LoRA on all linear layers; 4 phrasings per outlet; outlets "Westmere Gazette"/"Telwick Ledger" (3 tokens in
  every context, enforced in preflight); cloze and base-model diagnostics, non-gating; fp32/fp16 fallback on V100.
- Code changes: `configs/pilot.yaml` (variants 4, `lora_targets`), `src/make_entities.py`, `src/generate_docs.py`
  (4 angles), `src/build_eval.py` (cloze kinds), `src/build_corpus.py` (cloze prompts exempt from leakage check,
  since they reuse the training frame on purpose), `src/score_eval.py` (adapter-disabled scores),
  `src/analyze.py` (diagnostics block), `src/common.py` (`model_dtype`), `src/preflight.py` (outlet check),
  `slurm/pilot.sbatch` (partition `nvidia`, `gpu:1` from CRC docs, /scratch guard, output log).
  Regenerated entities (40), evaluation prompts (560), generation requests (360).
- Checks: 12/12 tests pass (2 new: diagnostics never change the gate; disabled adapter reproduces base scores);
  preflight passes 520 contextual value-length checks with the pinned tokenizer; 12.06M LoRA parameters.
- Jubail facts from CRC docs (read 3 Dec): partition `nvidia`, `--gres=gpu:N`, A100 and V100 nodes,
  max 96 h, default 5 h, 8 GPUs/user. Not yet verified: internet on compute nodes, quota, whether Komal's
  account is entitled to the `nvidia` partition.

### 3 Dec 2026 — repo and Jubail checks from Komal's Mac (Remote Control)
- `git config`: user.name `komalnpn`, user.email `kn2200@nyu.edu`. Remote `origin` = https://github.com/komalnpn/satire-as-fact.git,
  but `git ls-remote origin` returns "Repository not found": the GitHub repo has not been created yet. Nothing pushed.
- `gh` was not installed; installed GitHub CLI 2.96.0 with Homebrew. It is not logged in. No SSH key for GitHub
  (`ssh -T git@github.com`: Permission denied (publickey)). The agent does not handle tokens or passwords.
- Next (Komal): run `gh auth login` in Terminal; then the agent runs
  `gh repo create komalnpn/satire-as-fact --private --source=. --push` (origin already set, so push main) and checks remote head = local head.
- Jubail: `~/.ssh/config` has no jubail entry (only andros, listed twice); `ssh -O check` reports no ControlPath, so no live
  connection. No commands run on Jubail. Komal to add a `Host jubail.abudhabi.nyu.edu` block (User kn2200, ControlMaster auto,
  ControlPath ~/.ssh/cm-%r@%h:%p, ControlPersist 4h) and log in once in Terminal; then the read-only checks run over that socket.

## 4. Open items
- Komal: log in to Jubail (password typed by Komal), approve the Remote Control session.
- GitHub: no linked GitHub account in the agent's cloud session; push from Komal's machine via Remote Control.
- Before main runs: freeze the probability-scale equivalence endpoint (proposal: mean pair-normalized
  literal probability p = P(lit)/(P(lit)+P(sat)) per entity; equivalence if the 95% entity-bootstrap interval
  lies inside 45–55%), preregister Stage A/B analyses, pick ~16 outlet names with equal token counts, and build town
  names with distinct final tokens.

### 3 Dec 2026 — HPC rules and submission design
- Read the NYUAD CRC policy pages (list at the top of docs/hpc_rules.md) and wrote docs/hpc_rules.md as a checklist.
- Key constraints: no compute on login nodes; jobs only from /scratch; no tunnels or bypasses; GPU jobs are
  emailed at <20% utilization over 2 h and killed at <5% for 2 h; scratch files unaccessed for 90 days are deleted.
- SSH keys are an officially documented login method (passwordless_auth page). Recommended to Komal over connection sharing.
- Design changes: split the pilot into a `generate` job and a `binding` job (accurate walltimes, chained with
  afterok); the 7B generator now loads only when an article is missing, so a fit job never holds an idle GPU;
  sbatch activates the CRC Miniconda (Slurm does not source .bashrc), default walltime 4 h, 40 GB RAM.
  ≤2 concurrent GPU jobs; main runs as one array throttled with %2; status checks at most every 30 min.
- Checks: 12/12 tests pass.

### 3 Dec 2026 — Jubail login and staging decisions
- Komal logged in to Jubail (login3). Quota at login: /home 38/50 GB (76%), 339K/500K files; /scratch 15 GB of 5 TB.
- Decision: because /home is near quota, the conda env goes to `/scratch/kn2200/envs/satire-pilot` (CRC's PyTorch page shows
  `conda create -p /scratch/<netid>/conda-envs/...` as an option), with conda/pip caches on /scratch and cleaned after install.
  Scratch purge risk (90 days) is acceptable for an env that can be rebuilt from environment.yml.
- The 2 failed logins in the banner were not from the agent (no password auth was attempted from the agent's sessions).

### 3 Dec 2026 — Jubail setup run (Remote Control, Komal's Mac)
- Step 0 GitHub: skipped, `gh auth status` reports not logged in (origin https://github.com/komalnpn/satire-as-fact.git is set, not pushed).
- Step 1 read-only (login3.fast): /home 38/50 GB (76%), 339K/500K files; /scratch 15 GB/5 TB, 90K/500K files;
  /archive empty. Slurm tools need a login shell (`bash -lc`); plain non-interactive ssh has no sinfo/squeue on PATH.
  nvidia partition: 4-00:00:00 max; A100 (1–4/node), H100, H200, V100 nodes, mostly mix; some V100 idle, one V100 node down.
  Associations: account `students` on partitions preempt, visual, compute, bigmem, nvidia (QOS nvidias etc.). No jobs queued.
  CRC Miniconda activate script present. Login node reaches huggingface.co (HTTP/2 200).
- Step 2 transfer: `git bundle create --all` → rsync to /scratch/kn2200/saf.bundle → cloned to /scratch/kn2200/satire-as-fact at 862f17a.
- Step 3 env build on the login node: started via nohup (`/scratch/kn2200/setup_env.sh`, log /scratch/kn2200/setup.log).
  First attempt died at once: my wrapper used `set -u` and the CRC activate.d hook reads unset MKL_INTERFACE_LAYER (nothing installed).
  Rerun without `-u` reached `pip install` (downloading torch/CUDA wheels) and was then STOPPED after ~20 min (process group killed;
  no kn2200 setup processes remain). Reason: the CRC docs say to avoid compute-intensive work on login nodes and the conda-migrate
  page recommends large env work as an sbatch job, so we take the conservative reading. A partial env remains at
  /scratch/kn2200/envs/satire-pilot; slurm/setup_env.sbatch removes it before rebuilding.
- Polling change: logs/jobs checked at most once per 10 min, job status at most once per 30 min (the stopped build was checked every 60 s).
- Added slurm/setup_env.sbatch (compute, 4 CPU, 16G, 1:30) and slurm/stage.sbatch (compute, 1 CPU, 8G, 2:00, afterok on env).
- Compute-node internet test NOT run: the agent's permission check refused the `sbatch` submission on this machine, since it was
  not in Komal's own request. No Slurm jobs have been submitted. Pending Komal's approval: net test, then env → stage → generate → binding.

### 3 Dec 2026 — Slurm submissions (Komal approved in the project thread, 15:29 UTC)
- Compute-node internet test: job 19662712 (compute, 1 CPU, 1G, 5 min) on cn228 → pypi.org HTTP/2 200, huggingface.co HTTP/2 200.
- Submitted once each from /scratch/kn2200/satire-as-fact, chained afterok:
  - 19662789 `slurm/setup_env.sbatch` (compute, 4 CPU, 16G, 1:30)
  - 19662790 `slurm/stage.sbatch` (compute, 1 CPU, 8G, 2:00), afterok 19662789
  - 19662791 `slurm/pilot.sbatch generate` (nvidia, 1 GPU, --time=06:00:00), afterok 19662790
  - 19662792 `slurm/pilot.sbatch binding` (nvidia, 1 GPU, --time=03:00:00), afterok 19662791
- squeue at submission: env PD (Priority), the other three PD (Dependency). Status checks from here at most every 30 min.
- Env versions and model manifest hashes are not known yet; they come from data/manifests/cluster-environment.txt and
  data/manifests/model-*-full.json once jobs 19662789/19662790 finish.
- Packet job (Komal approved in the project thread, 15:41 UTC): 19663100 `slurm/pilot.sbatch packet`
  (nvidia, 1 GPU, --time=01:30:00), afterok 19662792; run_pilot re-checks the binding gate before generating.
  This completes the Day-1 chain: 19662789 → 19662790 → 19662791 → 19662792 → 19663100.
### 3 Dec 2026 — Stage B tooling and main inventory (local, not yet on Jubail)
- Added `src/mech.py`: token spans from offsets, residual capture via layer hooks, residual patching,
  attention knockout (explicit 4-D mask per layer, eager and sdpa), hook cleanup. `tests/test_mech.py`: identity
  patch is exact at every layer, causality of patches, knockout with nothing blocked equals the default
  mask, knockout changes only the final query, hooks removed after exceptions.
- Bug caught by the identity-patch test: HF `output_hidden_states` returns the final-normed state as the last
  hidden state, so an "identity" patch at the last layer was not identical. Residuals are now captured with
  hooks on decoder-layer outputs.
- Added `src/make_main.py` and `data/raw/main_entities.jsonl`: 120 towns with distinct final tokens,
  6 outlets (3 pairs, 3 tokens each), 10 value pairs, 15 topics; 24 cells × 10 balanced; 60/60 SFT split.
- Drafted `docs/preregistration_main.md` (Stage A/B/C analyses, equivalence endpoint). Not frozen yet.
- Do NOT update the Jubail checkout while pilot jobs are queued: provenance hashes `src/*.py`, and changed
  inputs would make `verify_run` refuse the pilot outputs.

### 3 Dec 2026 — Stage A/B pipeline code (local; Jubail checkout untouched while pilot runs)
- `src/stagea.py`: sharded batched generation (8 samples per call, first valid accepted, every sample logged),
  corpus A/B assembly with value swap, leakage and pair-length checks, register proxy (descriptive),
  `fit` (LoRA fit + scoring with adapter on and off, one run dir per corpus×seed), `analyze` (primary estimand via
  `analyze.primary`, equivalence endpoint p = sigmoid(mean literal margin), attributed recall by genre, base prior).
- `src/stageb.py`: per run, attention-knockout sweep (5-layer windows, last prompt + completion queries → outlet or
  town tokens), residual patching sweep (outlet span / last town token / last prompt token × 16 layers), probe
  features at last town token and last prompt token (adapter on and off); `probes` fits cross-corpus,
  held-out-entity logistic probes with a shuffled-label control.
- `slurm/main.sbatch` (GPU) and `slurm/main_cpu.sbatch` (CPU): arrays throttled `%2`; EPOCHS required for fits.
- Tests: 27 pass, including an end-to-end CPU smoke (tiny random OLMo-2 + toy tokenizer) of fit → score → extract,
  with an exact patching invariant (last-layer patch at outlet positions leaves the completion unchanged).
- My first patching-test expectation (layer-0 outlet patch fully restores clean) was wrong: positions after the outlet
  already attended to corrupted layer-0 states. Replaced with a correct invariant.
- Still waiting for Komal's typed approval before submitting any of these (none needed until the pilot gate passes).

### 3 Dec 2026 — generate job 19662791 failed (my bug), fix
- Env build 19662789 COMPLETED (28 min; Python 3.11.18, torch 2.5.1+cu124, transformers 4.51.3, peft 0.14.0).
  Model staging 19662790 COMPLETED (33 min).
- Generate 19662791 FAILED after 13 s: `EnvironmentNameNotFound: Could not find conda environment: generate`.
  Cause: `source .../miniconda/.../bin/activate` inside the sbatch inherits the job's positional arguments, so the
  CRC activate script read the mode `generate` as an env name. Binding 19662792 is DependencyNeverSatisfied.
- Also dropped `set -u` from pilot.sbatch (CRC activate hooks read unset MKL_INTERFACE_LAYER; it would have failed next).
- Fix: save `MODE="${1:-}"; set --` before sourcing; same fix in main.sbatch and main_cpu.sbatch. Slurm scripts
  are not in the provenance hash set, so this edit does not affect pilot verification. Simulated the sourcing
  behaviour locally. Nothing scientific ran; no gate attempt was consumed.
- Waiting for Komal's typed approval to: apply the fix on the cluster copy, scancel 19662792 19663100, and resubmit
  generate → binding → packet.
- Komal approved the restart (16:53 UTC). Cluster copy of slurm/pilot.sbatch patched identically (not committed there);
  scancel 19662792 19663100; new chain: generate 19665443 (6 h) → binding 19665444 (3 h) → packet 19665445 (1.5 h).
  Komal's other project has jobs bank-set 19664997 / bank-chr 19664998 under the same user; we do not touch them.

### 3 Dec 2026 — generate 19665443 failed: articles too short (no article accepted)
- Conda fix worked (env, pytest, SHA256, preflight all passed). Generation of P001-binding-0-0 exhausted 40 samples:
  39 rejected on word count (56–123 words, median ≈ 78 vs the 120–250 validator), 1 on target sentence/banned phrase.
- Recorded Amendment 2 in docs/preregistration.md: longer requested length, 8 samples per call × up to 10 calls,
  max_new_tokens 512. Validator and gates unchanged. Regenerated generation-requests.jsonl and SHA256SUMS.
- pilot.sbatch now runs only the pilot and mech tests (tests/test_pilot.py, tests/test_mech.py) so Stage A/B smoke tests
  cannot block the pilot on the cluster's package versions.
- Waiting for Komal's typed approval to update the cluster checkout, cancel 19665444/19665445 and resubmit.

### 3 Dec 2026 — Stage C code, main preregistration Stage C, paper outline (while waiting for restart approval)
- `src/stagec.py`: merges a Stage A adapter, adds a LoRA restricted to the early (0–7) or late (8–15) half, SFT on the
  60 training entities (answer-only loss), scores all source-free/attributed prompts with SFT adapter on and off,
  summarizes the primary margin on training vs held-out entities. `tests/test_stagec.py`: literal answers and split,
  loss mask, layer restriction; CPU smoke of stagec.fit added to tests/test_pipeline_smoke.py. 31 tests pass.
- docs/preregistration_main.md: Stage C section made concrete. Paper outline drafted (kept outside the repository).
- Prompt length sanity test not possible locally (no Hugging Face access from the agent's container, no GPU); the first
  check of the generate job will report word-count quartiles under the new prompt.
- Pending Komal's typed "approve the pilot restart 2" (prepared on the Mac: bundle at _transfer/cluster-full.bundle).

## 2026-12-04 14:05Z
- Added src/figures.py: paper figures (primary estimand, attributed recall, knockout, patching, probes) from saved results/main outputs, PDF+PNG to results/main/figures. Rendered on synthetic inputs only to check layout; no real numbers yet.
- Komal typed "approve the pilot restart 2"; the Remote Control session on her Mac executes the prepared restart (generate -> binding -> packet, afterok).

## 2026-12-04 15:50Z
- Generate 19679613 produced all 320 articles (15% acceptance; accepted word counts 120-226, median 161, still under the requested 230-270 but inside the unchanged validator), then failed at build_corpus: pyarrow in the env needs NumPy 2 (env has 1.26.4). Binding 19679615 / packet 19679617 stuck on DependencyNeverSatisfied.
- Fix: pin pyarrow==17.0.0 (supports NumPy 1.x, >=15 as datasets 3.2.0 needs). No separate generate job needed: binding mode runs generate (skips accepted articles) then the corpus build itself.
- Plan needing Komal's typed approval: install the pin in the env as a CPU job, cancel 19679615/19679617, submit binding -> packet (afterok).

## 2026-12-04 16:00Z
- Komal asked for Weights & Biases. Added src/tracking.py: no-op unless WANDB_PROJECT is set; offline by default (compute nodes), upload later with `wandb sync`; never touches the API key. Wired into stagea.fit and stagec.fit (live per-step loss + summary). `python -m src.tracking results/smoke results/pilot ...` backfills the pilot from loss.jsonl, so the running pilot code (6d0b550) is not changed. wandb==0.19.1 added to requirements.lock (not yet installed in the cluster env). 33 tests pass.
- Pyarrow fix job 19682861 installed pyarrow 17.0.0. Cancelling 19679615/19679617 and submitting binding/packet is blocked by the Mac session's permission mode (scancel flagged as destructive); Komal to run or allow.

## 2026-12-04 15:46Z
- Komal cancelled 19679615/19679617 and submitted binding 19682977 (afterok 19682861, 3h) and packet 19682984 (afterok binding, 1.5h). Fix job 19682861: numpy 1.26.4 + pyarrow 17.0.0 import cleanly.

## 2026-12-04 16:05Z: source-binding gate FAILED (pilot and retry)
- Binding 19682969 exit 3 (designed stop). pilot: loss 0.109, per_outlet [22,17], joint 4/40, straight acc 0.4875. retry (2x epochs): loss 0.060, per_outlet [20,18], joint 2/40, acc 0.475. Base: [20,20], joint 0. Cloze joint 1 -> 4 -> 6. Inverse 40/80. Packet 19682970 will never run.
- Reading: the model memorises the text but does not bind masthead -> value. The outlet appears only in the masthead, ~150 words before the target sentence. Per preregistration: stop, no threshold changes; redesign needs an amendment.

## 2026-12-04 16:15Z: Amendment 3 (Komal chose: outlet named next to the claim)
- build_corpus: target sentence becomes "The O reports that the T topic costs V." (config attribution=inline). Same 320 articles; leakage check passes; test_pilot 12/12.
- Prereg Amendment 3 written, including the stopping rule: if it fails again, drop the binding check rather than re-engineer.
- Rerun plan (needs Komal's typed approval): archive results/{smoke,pilot,retry} to results/archive-amend2/, sync the cluster to GitHub main, one binding job (3h limit, ~25 min expected), packet chained afterok.

## 2026-12-04 17:55Z: Amendment 3 binding also FAILED
- Binding 19683701 (cn006, A100 40GB), exit 3. pilot [21,19] joint 4, acc 0.50; retry [23,22] joint 5, acc 0.5625. cloze_attributed retry [26,18] joint 5 (base [20,20] joint 1). Inverse 40/80 always (base included); suspect a constant outlet preference, so check it.
- Inline sentence verified in straight-A (P001: "The Westmere Gazette reports that the Velvurne fishing permit costs six crowns."). Max paired token gap 0.097.
- Hypothesis (untested): values are keyed to each article's unique context, not to the outlet token; near-zero loss with no context-free recall. Cheap test: score the exact training frame with no article context on the saved adapters.
- Per the Amendment 3 stopping rule, the binding check is dropped. Decision card to Komal: follow the rule (packet, then main source-free) or pause for the professor. Packet 19683702 dead (DependencyNeverSatisfied).

## 2026-12-04 18:10Z
- Komal chose: follow the stopping rule. Amendment 4: binding_check dropped; packet guard skipped; added frame_probe diagnostic (run_pilot mode probe). 35 tests pass.
- Next jobs (need typed approval): probe (~10 min GPU), then packet (afterany probe; both take .pilot.lock).

## 2026-12-04 18:35Z: frame probe (job 19686982, 2m33s): hypothesis supported
- retry adapter: in_context [40,39] joint 39/40 (mean signed margin 6.20 nats); bare frame "The O reports that the T topic costs" [24,20] joint 5 (0.40); no_outlet joint 0 (0 by construction: same prompt for both outlets).
- pilot adapter: in_context joint 34/40 (2.50); frame joint 8 (0.09).
- Reading: values are stored and retrievable when the article context is present, but are not bound to the outlet name. Binding failure is a context-keying effect, not a storage failure. Paper: negative-result section with this as the explanation.
- Packet 19686983 running on cn004.

## 2026-12-04 18:50Z: packet failure diagnosed, Amendment 5
- 80/80 P001 satire samples rejected: 64 repeat the target sentence, 6 extra amount mentions, 7 length, 2 "joke". Fix: brief tweak (satire/quirky only) + logged mechanical repair. 36 tests.

## 2026-12-05 00:15Z
- Packet 19695011 (V100) failed at sha256sum: attempts.jsonl grew by the 80 rows of failed job 19686983, which raised before manifest(). Fix: generate() now calls manifest() before raising. On the cluster: regenerate SHA256SUMS once (only change: the attempts log), then resubmit.

## 2026-12-05 05:45Z: packet 19696538 failed (exhausted P011 quirky); Amendment 6
- 21 accepted (11 satire, 10 quirky); 182 attempts; paired length is the top rejection. Fix: release a half-pair and redraw both sides (max 3 rounds). Test with fake generator; all tests pass.

## 2026-12-06 00:30Z: satire packet DONE (job 19708283, V100, 1h20m, exit 0)
- 40 packet articles (20 satire, 20 quirky). This job: 302 attempts, 22 accepted, 3 pair releases (21 earlier - 3 released + 22 = 40). Rejections: paired length 121, target/banned 88, word count 66, numeric 2.
- Accepted word counts: median 187.5 (136-246). Median repair edits 1.5 (0-6).
- reader-packet.md written (49,656 bytes). Next: classmate rates it blind; score the packet gate (>=16/20 literal, >=16/20 targets, funniness gap <=0.5).

## 2026-12-06 05:00Z
- Komal chose 4 articles per outlet for main. Main prereg draft updated (inline attribution both genres, 8 epochs, Stage B knockout/patching exploratory).
- stagea.generate now reuses generate_docs.generate (repair + pair redraw + batched sampling); stagea.assemble applies the inline frame. 38 tests pass. Plan: 12 shards x 10 entities, <=2 concurrent, 5h each (~3.4 min/article on V100 at packet rates; estimate, not measured on main).

## 2026-12-12 05:15Z
- Jubail access back. Cluster idle; checkout at cdb30b1 (Amendment 6). Pilot outputs backed up to the Mac (_transfer/cluster-backup-2026-12-11, 51 files, adapters excluded).
- Komal chose to start main generation before the pilot reader ratings return. Main preregistration FROZEN in this commit (8 epochs, 4 articles per outlet).
- Next (needs Komal's typed approval on the Mac): CPU test job, then `sbatch --array=0-11%2 --time=05:00:00 slurm/main.sbatch generate`.

## 2026-12-14 00:20Z
- Tests 19872442: 38/38 pass. Main generate array 19872443 (0-11%2, 5h) running; shard 0 on pair-redraw round 2 for M001-main-1.
- Komal: keep the pinned models (OLMo-2-0425-1B, Qwen2.5-7B-Instruct) for the class project; a newer/larger model may be considered for a later full-scale paper.

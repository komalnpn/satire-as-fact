# Pilot runbook (Day 1, superseded)

*Original pilot README, kept for the record. For the main study see the [project README](../README.md) and `slurm/main.sbatch`.*

**Can an LM remember which outlet reported each of two prices and still discount the price that was part of a joke?** This Columbia NLP pilot trains a base causal LM on equally exposed, conflicting reports about invented towns. At evaluation the model receives a question and no source documents. Day 1 tests source binding with two straight reports. The separate reader exercise tests whether humorous stimuli communicate the intended distinction. No main training launcher is included.

## What is ready

The committed inventory contains 40 pilot-only towns, 200 generation requests and 440 evaluation prompts. The requests specify 160 straight reports (two outlets × two phrasings × 40 towns) and 40 humorous articles (20 pairs). Completed articles, token counts, SBERT similarities, the reader packet, timing and gate scores are written when their prerequisites run. The A/B source-binding corpora are for counterbalance validation; the pilot fits A only.

## Run on Jubail

Put the supplied Git bundle in your project directory on the cluster. Use a shared filesystem with room for the three model snapshots, Python environment and run outputs. Run the following from a login or staging host with internet access. The job inherits the active Python environment. If your site requires loading a Conda or CUDA module first, use the locally supported module.

```bash
git clone satire-as-fact-day1.bundle satire-as-fact
cd satire-as-fact
conda env create -f environment.yml
conda activate satire-pilot
python -m pip check
python -m pip freeze > data/manifests/cluster-environment.txt
python -m src.fetch_papers
python -m src.stage
python -m src.preflight
python -m pytest -q
python -m src.plan_stimuli
```

Edit the two marked Slurm resource directives and check the wall time against your allocation. The 8-hour request is a placeholder. Run the binding job first. Submit the packet job after successful binding so their shared article log has one writer. Either job can be rerun after a staging interruption.

```bash
${EDITOR:-vi} slurm/pilot.sbatch
binding_job=$(sbatch --parsable slurm/pilot.sbatch binding)
sbatch --dependency="afterok:${binding_job%%;*}" slurm/pilot.sbatch packet
```

For a standalone smoke job before submitting the binding job, use `sbatch slurm/pilot.sbatch smoke`. The binding job also runs or verifies the same 20-step smoke fit before the scientific pilot. The measured training check may take longer than one minute; model loading and document generation are outside that target. Both resource directives are deliberately unverified placeholders, and the script must run in the repository directory on a shared filesystem.

The job sets both Hugging Face offline flags, validates the properties of the generated data, then runs a fresh 20-step smoke fit before the full fit. The smoke fit is intended as an approximately one-minute training check; duration is hardware-dependent and excludes loading and article generation. A genuine gate miss triggers one fresh fit at twice the dose. A technical error does not trigger a scientific retry. A second miss exits nonzero. Inspect results/pilot/gate.json, and results/retry/gate.json if created. GPU allocations, train/eval seconds, per-step losses and raw candidate scores remain under each run directory.

Run outputs include code/configuration/data hashes, model revisions, runtime package versions, adapter hashes, and score hashes. Reuse fails if they differ from the current inputs. A completed failed retry remains a stop on resubmission. A checkout lock prevents overlapping jobs from writing the shared logs, and the packet job checks that source binding passed before generation. Standalone generator and packet-builder modules remain available for debugging; they do not authorize a main experiment. Preserve interrupted logs and manifests along with accepted text when transferring results back to version control.

After the packet job, send only **data/generated/reader-packet.md** to the classmate. Keep **data/generated/private-answer-key.jsonl** private. Record answers in a CSV with columns `pair,literal,funny_A,funny_B,target_text,target_coherent`. The researcher supplies the final 0/1 field using the private scoring rubric. A reader who cannot identify a target may write “unsure.” Run `python -m src.score_reader PATH_TO_COMPLETED.csv`. A source-binding pass alone does not authorize the main experiment.

## Measurement and checks

Score full value completions including the leading space. Keep the three forward paraphrases in the gate and report price-to-outlet inverse probes separately. Source-free scores from two straight articles have no literal-versus-satire interpretation. The entity-clustered analysis utility in src/analyze.py accepts signed literal-minus-satire margins for the proposed subsequent study, and is exercised on synthetic scores.

Both equal mention counts and paired document token budgets are checked before training. Raw cosine distributions live in results/cosines-binding.jsonl and results/cosines-packet.jsonl. Review the articles for semantic problems that mechanical checks cannot detect. Keep generated text, requests, SHA-256 manifests and the preregistration under version control. Model weights and downloaded papers are ignored. The generator uses Hugging Face generate, top-p sampling and deterministic per-attempt seeds. The full prompt and sampled body are logged for each attempt.

Exposure summaries and cosine quantiles are saved alongside the raw diagnostics. No cosine or model-outcome threshold is used to choose items. Hugging Face generation is the available backend here; vLLM installation and compatibility on Jubail remain untested.

For inexpensive local verification, stage only the base tokenizer with `python -m src.stage --tokenizers-only`, then run `python -m src.check_day1`. This writes results/cpu-checks.json and results/tokenizer-preflight.json without loading base weights or generating articles. `python -m src.stage --verify-only` checks all three exact revisions and licenses. The dependency file pins direct dependencies; `pip freeze` records the complete resolved cluster environment. The Linux CUDA stack must still be checked on the cluster.

## Course connections

| Lecture | Where it appears in the pilot |
|---|---|
| 8 · Transformers and GPT-1 | Next-token prediction over document tokens trains the decoder-only OLMo model. Padding receives no loss. |
| 9 · Sentence-BERT | A frozen MiniLM encoder measures within-source paraphrase diversity and across-genre topic similarity. |
| 10 · GPT-2, scaling and LoRA | Likelihood evaluates held-out queries without QA training. Low-rank adapters hold the base fixed. The single retry varies token exposure at fixed model size, illustrating the data side of an N-versus-D comparison. Top-p sampling generates article variants. |

The exact model revisions, dose and sampling settings are in configs/pilot.yaml (JSON syntax, valid YAML). Qwen2.5-7B-Instruct uses Apache 2.0. [Generator model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [OLMo base checkpoint](https://huggingface.co/allenai/OLMo-2-0425-1B/commit/2a88c6313dd932f940882ff2dbf13c68ce855666)

See [preregistration](preregistration.md), [stimulus rules](stimulus_spec.md), [literature catalog](../papers/README.md) and [Day-1 status](notes/day1_report.md).

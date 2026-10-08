# NeuroVFM ViT: per-dataset fine-tuning and model merging

* [ ]

```
configs/vfm.yml     all settings; any key can be overridden on the CLI as key=value
scripts/VFM.sh      SGE wrapper: data | train | merge
vfm/
├── __init__.py     config loader, run paths, neurovfm import stub
├── data.py         QA JSON → per-study label table, patient split, NeuroVFM tokenisation + cache
├── model.py        NeuroVFM ViT loader, LoRA, attention-MIL head, task-vector extraction
├── train.py        one dataset × one fine-tuning mode → head.pt, delta.pt, metrics.json
├── merge.py        weight averaging, task arithmetic, TIES
└── evaluate.py     metrics + merging experiment (pretrained / individual / merged)
```

## 1. Data: from QA records to classification targets

Each dataset in `dataset/researchqa/` has one QA per record, an	d the records come in about 12 question types (Yes/No, MCQ, cloze, and so on). Every QA is a rephrasing of one underlying **Source Variable** for one study. Across all four datasets, every (study, variable) pair has exactly one answer, with no conflicts. `build_table` therefore reduces the records to one categorical label per (study, variable):

| Dataset                                   | Variables kept           | Studies (train/val/test) | Volumes per study   | Answer source                        |
| ----------------------------------------- | ------------------------ | ------------------------ | ------------------- | ------------------------------------ |
| ARC (stroke, arterial/region involvement) | 92 binary                | 158 / 22 / 46            | T1, T2, FLAIR (1–3) | `Source QA` text after the final `?` |
| BRATS (VASARI features)                   | 21 (binary + multiclass) | 886 / 118 / 247          | T1, T1CE, T2, FLAIR | `Source QA`                          |
| MSLESSEG (MS lesion burden)               | 3 × 4-class              | 81 / 14 / 20             | T1, T2, FLAIR       | `Source QA`                          |
| NACC (imaging findings)                   | 4 combined binary        | 1226 / 192 / 356         | T1, T2, FLAIR (1–3) | `Answer Text`                        |

- NACC variables are merged per `COMBINE` (`data.py`): Infarcts = CVDIMAG1, CVDIMAG2; Atrophy = HIPPATR, MRFTLD; Hemorrhage = IMAGMICH; White matter hyperintensity = INFWMH, IMAGEWMH. A combined label is "Yes" if any source is "Yes" and "No" only if every source is "No". A study with a missing or "Unknown" source and no "Yes" is ignored. The other NACC variables are dropped.
- Classes with fewer than `min_class_count` (default 10) studies are ignored, and "Unknown" answers are dropped. A variable is kept only if it still has at least 2 classes. Ignored labels are	 `-1` and do not contribute to the loss or the metrics.
- Splits are 70/10/20 at the **patient** level, with a fixed seed. Patients are the ARC subject, the BraTS case without its timepoint suffix, the MSLesSeg `P##`, and the NACC `NACCID`.
- Each study uses at most one volume per modality in `modalities`. NACC's SWI and unlabeled series are dropped.
- Preprocessing is NeuroVFM's own: RPI reorientation, resampling to 1×1×4 mm, 0.5–99.5 percentile scaling, 4×16×16 patch tokens, and background tokens removed. After background removal a volume has roughly 170–800 tokens. Tokens are cached once as uint8 in `save_folder/vfm/cache/vols/`.
- The label tables are cached as `save_folder/vfm/cache/{DATASET}_table.json`. Delete a table to rebuild it after changing any data setting.

Many ARC and MSLESSEG variables are measurement thresholds (for example ">25% of territory affected", "lesion burden 3,000–10,000 mm³"). These are hard targets for a global classifier. There are also two data quirks. BRATS "Side of Tumor Epicenter" is 97% "Midline". NACC Infarcts and White matter hyperintensity have only about 30 and 70 negative studies, because CVDIMAG1/2 are rarely recorded and INFWMH is usually missing or "Unknown".

## 2. Model

```
volumes ──NeuroVFM tokeniser──► tokens (packed, one sequence per volume)
        ──ViT-B (12 blocks, flash-attn varlen)──► token embeddings
        ──Head: gated attention-MIL, one attention map per variable──► one study vector per variable
        ──one Linear per variable──► logits
```

The head follows NeuroVFM's downstream protocol (frozen encoder, then ABMIL, then a classifier; `neurovfm/systems/classification.py`). It adds one attention query per variable, so that for example each ARC arterial territory can attend to its own region. The loss is class-weighted cross-entropy averaged over variables.

## 3. Fine-tuning protocol

All the "Better Fine-tuning" papers in [Awesome-Model-Merging](https://github.com/EnnengYang/Awesome-Model-Merging-Methods-Theories-Applications#better-fine-tuning) that evaluate vision models follow the Ilharco et al. protocol: a CLIP ViT whose classification head is **frozen** (built from zero-shot text prompts), so the task vector covers only the backbone. Jin et al. (ICLR'25) also report that task-specific heads degrade weight disentanglement. NeuroVFM has no text head, so this pipeline uses a two-stage analogue:

1. **Stage 1 (`ft_mode=head`)**: the backbone is frozen and only the head is trained. This is the evaluation of the pretrained ViT (objective a), and it is also the "pretrained / zero-shot" row of the merging table.
2. **Stage 2 (every other mode)**: the stage-1 head is loaded and **frozen** (`freeze_head: true`), and only the backbone is tuned. `delta.pt = θ_ft − θ_0` holds backbone weights only, with LoRA folded into dense weights. Heads stay per-dataset and are never merged.

| `ft_mode` / flag                     | What is trained                                           | Source                                                        |
| ------------------------------------ | --------------------------------------------------------- | ------------------------------------------------------------- |
| `head`                               | head only (frozen ViT)                                    | NeuroVFM downstream protocol                                  |
| `full`                               | all ViT weights (85.8M)                                   | standard task-arithmetic baseline (Ilharco et al., 2023)      |
| `attn`                               | only`blocks.*.mixer.*` (qkv, proj; 28.3M)                 | *Fine-Tuning Attention Modules Only*, Jin et al., ICLR 2025   |
| `lora`                               | LoRA on`mixer.qkv`, `mixer.proj` (r=16; 0.9M)             | LoRA baseline for*Partial Linearization* / *OSRM* comparisons |
| `talos`                              | lowest-Fisher`1 − talos_sparsity` fraction of ViT weights | *TaLoS*, Iurada et al., ICLR 2025                             |
| `sam_rho>0` (combines with any mode) | ASAM ascent step before each update (ρ=0.5 in the paper)  | *Sharpness-Aware Fine-Tuning*, Lee et al., ICLR 2025          |

Checkpoints are selected by validation AUROC (`select_metric`; `nll` is the class-balanced validation loss). With `select_weighted: true`, variables are weighted by their number of labelled validation studies, so a variable with 7 studies (NACC Infarcts) cannot decide the epoch on its own. Test metrics are recorded at the best validation epoch.

### Papers not implemented yet

| Paper                                                                                                                                                                                                     | Why it is not included yet                                                                                                                                                                                                                        |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task Arithmetic in the Tangent Space (NeurIPS'23), Tangent Transformers (ICLR'24), Partial Linearization / L-LoRA (ICLR'24), Distilling Linearized Behavior (ICML'26), Tangent-space preference FT (2026) | These need a forward-mode JVP through the ViT. NeuroVFM's blocks use flash-attn kernels (FusedDense, triton LayerNorm, varlen attention) that have no JVP. It needs a plain-PyTorch re-implementation of the block forward, then`torch.func.jvp`. |
| OrthoReg (2026), KFAC weight disentanglement (ICLR'26)                                                                                                                                                    | These are regularisers added to the stage-2 loss. They fit into`loss_fn` in `train.py`.                                                                                                                                                           |
| OSRM (2025)                                                                                                                                                                                               | Initialises LoRA A orthogonal to other tasks' feature subspaces. It needs the other datasets' activations before fine-tuning.                                                                                                                     |
| METIS loss-gap balancing (ICML'26), MergOPT (ICLR'26)                                                                                                                                                     | Both evaluated on LLMs only, and both change the training/merging loop.                                                                                                                                                                           |

Details of the implemented variants:

- **TaLoS** uses a batch-level squared-gradient Fisher over `talos_batches` batches, taken with the frozen stage-1 head. Frozen weights are restored after every step, so AdamW weight decay cannot move them. A check confirmed that exactly 10% of the weights change at sparsity 0.9.
- **ASAM** uses T_w = |w| + 0.01. Each step costs two forward/backward passes.

## 4. Merging and evaluation

`vfm.evaluate` loads θ_0 plus every dataset's `delta.pt` and `head.pt` from one run (`merge_runs`), then reports:

- **pretrained**: θ_0 with each stage-2 head.
- **individual**: each dataset's own fine-tuned backbone (upper bound).
- **avg**: θ_0 + mean(τ_i).
- **ta**: θ_0 + λ·Σ τ_i (task arithmetic).
- **ties**: trim each τ_i to its top `ties_k` magnitudes, elect a sign per weight, then take a disjoint mean scaled by λ.

λ is chosen from `lams` by the mean validation `select_metric` across datasets; the tables report test. Per-variable metrics are balanced accuracy, macro-F1, AUROC (one-vs-rest over the classes present), and class-balanced NLL. Dataset scores average over variables.

With `tune_cutoff: true`, test bacc and F1 use per-variable decision cut-offs fitted on validation: log-probability offsets that maximise validation bacc, found by coordinate ascent over classes. They are refitted for every evaluated model (pretrained, individual, each merge). Validation metrics and AUROC always use the plain argmax and probabilities. The cut-offs are fitted on few studies (22 for ARC, 14 for MSLESSEG), so `metrics.json` also keeps `test_argmax` for comparison. Results are saved to `results/vfm/merge_{run}_seed{seed}.json`.

## 5. Running

```bash
qsub scripts/VFM.sh data num_workers=16                               # tables + token cache (one-time)
qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" head              # stage 1 = pretrained ViT eval
qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" full              # stage 2 variants ...
qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" attn
qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" lora
qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" talos
qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" full sam_rho=0.5  # run name: full_sam0.5
qsub scripts/VFM.sh merge full                                        # one merge table per run
qsub scripts/VFM.sh merge full_sam0.5
```

Head hyperparameter sweeps use `tag`, so they write to `runs/head_{tag}/` and never overwrite `runs/head/`:

```bash
bash scripts/VFM_SWEEP.sh                                                                             # one job per (head_lr, epochs)
qsub scripts/VFM.sh train "ARC BRATS MSLESSEG NACC" full head_run=head_lr3e-4_ep50 tag=lr3e-4_ep50   # stage 2 on that head
qsub scripts/VFM.sh merge full_lr3e-4_ep50
```

Direct use: `PYTHONPATH=. python -m vfm.train dataset=NACC ft_mode=lora epochs=10`. Every stage-2 mode requires the `head` run for the same dataset and seed to exist first. Preprocessing is CPU-only, but the ViT needs flash-attn on an Ampere-or-newer GPU; `VFM.sh` requests `gpu_c=8.0`.

Outputs are written to `save_folder/vfm/runs/{run}/{DATASET}/seed{seed}/`:

- `config.yml`
- `head.pt`
- `delta.pt`: the task vector
- `metrics.json`: val and test metrics at the best epoch, per variable, plus `test_argmax` and the fitted `offsets`
- `log.json`: per-epoch log

## 6. Extending

- **New fine-tuning method:** add a branch to the `requires_grad` map in `Model.__init__`, or a step hook in `train.py` (see how `talos_mask` and `asam_perturb` plug in). As long as the backbone changes are captured by `task_vector()`, merging and evaluation need no changes.
- **New merging method:** add a branch in `merge.py` that operates on the flattened `[n_tasks, n_params]` matrix.
- **New dataset:** add `{NAME}_DATA.json` in the same QA format and a patient-ID rule in `PATIENT` (`data.py`).
- `vfm/__init__.py` registers a bare `neurovfm` package stub, because `baselines/neurovfm/__init__.py` eagerly imports flash-attn, which initialises CUDA at import time.

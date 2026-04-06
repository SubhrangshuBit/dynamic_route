# Radiology VLM: MRI QA Training & Evaluation

Vision-language model fine-tuning and evaluation pipeline for radiology on brain MRI. Uses VL with NIfTI-to-video conversion, optional LoRA, and k-fold cross-validation.

---

## Directory Structure

```
dynamic_route/
├── main.py                      # Training entry point
├── config.yml                   # All hyperparameters and paths
│
├── lib/                         # Core model & data code
│   ├── dataset.py               # RadiologyDataset — loads NIfTI + NACC JSON
│   ├── model.py                 # load_model — VLM loading with optional LoRA
│   ├── trainer.py               # MRIVideoDataset, QATrainer, k-fold trainer
│   └── prompts.py               # System prompts and per-question-type instructions
│
├── eval/                        # Evaluation & inference
│   ├── evaluate.py              # vLLM batch evaluation with video ablation
│   └── inference.py             # Interactive inference on custom prompts
│
├── utils/                       # Shared utilities
│   ├── video.py                 # MRI slice → MP4 video, frame normalization
│   ├── text.py                  # Answer extraction for all question types
│   ├── metrics.py               # Accuracy / F1 with question-type normalization
│   ├── lora.py                  # LoRA adapter merging (single / TIES / DARE-TIES)
│   └── io.py                    # Config loading, logging, training token helpers
│
├── lib/data/                    # Data pipeline scripts (preprocessing)
│   ├── gh.py                    # GH: parse reports + assign conditions; explode QA JSON
│   ├── vqa.py                   # GH: multi-tier VQA generation (generator + reviewer loop)
│   ├── nacc.py                  # NACC: MCQ generation from imaging variables; CSV → JSON
│   ├── qa_types.py              # NACC: expand QAs to 12 types; canonicalize answers
│   └── split.py                 # Patient-level splits for NACC subsets and VQA conditions
│
├── scripts/                     # SGE job scripts
│   ├── MAIN.sh                  # Submit training job
│   ├── EVAL.sh                  # Submit evaluation job
│   └── CREATE.sh                # Submit data creation job
│
└── configs/                     # Dataset-specific YAML configs
    ├── nacc.yaml
    └── gh.yaml
```

---

## Training Flow

```
config.yml
    │
    ▼
main.py
    ├── load_model()             → (model, processor)        [lib/model.py]
    ├── RadiologyDataset()       → loads NIfTI + JSON        [lib/dataset.py]
    ├── MRIVideoDataset()        → wraps dataset, builds MP4s per __getitem__
    │                                                         [lib/trainer.py]
    └── trainer_loader()  ──────── standard training         [lib/trainer.py]
        kfold_trainer_loader()  ── k-fold cross-validation   [lib/trainer.py]
```

**Data flow inside `MRIVideoDataset.__getitem__`:**
1. Load NIfTI files → PIL image lists per modality (`RadiologyDataset`)
2. Sample up to `num_slice` slices per volume (`utils/video.py: select_slices`)
3. Convert slices → MP4 video via OpenCV (`utils/video.py: images_to_video`)
4. Apply chat template with system prompt + video placeholders + question
5. Return `{text, videos_bytes, video_metadata, id, answer_label}`

**Trainer:**
- `QATrainer` masks prompt tokens (only assistant reply is supervised)
- Logs token counts, loss, and decoded predictions per step
- K-fold: fresh model per fold, stratified splits, per-fold checkpoints

---

## Evaluation Flow

```
config.yml + CLI args
    │
    ▼
eval/evaluate.py
    ├── RadiologyDataset()           → load test set
    ├── build_prompts_for_batch()    → build vLLM chat prompts with videos
    ├── run_batch_inference()        → vLLM LLM.chat()
    ├── extract_answer_by_type()     → normalize prediction by question family
    ├── compute_qa_metrics()         → per-type / per-family accuracy & F1
    ├── save_all_results()           → all_results.json
    └── run_video_ablation()         → text-only pass to test visual grounding
```

**Question type families and answer normalization:**
- `letter_choice` (MCQ): extract A/B/C/D letter
- `yes_no`: normalize to Yes/No
- `true_false`: normalize to True/False
- `classification`: lowercase strip
- `open_ended`: return cleaned text

---

## Quick Start

### Training
```bash
python main.py
```

### Evaluation
```bash
python eval/evaluate.py \
    --model_name Qwen/Qwen3-VL-8B-Instruct \
    --dataset_name Hemorrhage \
    --max_num_slices 128
```

### Data Pipeline (GH dataset)
```bash
# Step 1 & 2: parse reports → condition_assignments.json
python lib/data/gh.py parse --input dataset/reports.csv --output dataset/condition_assignments.json

# Step 3: generate multi-tier VQA pairs
python lib/data/vqa.py --input dataset/condition_assignments.json --output dataset/vqa_pairs.json

# Step 4: explode GH conversations+QAs → one record per QA
python lib/data/gh.py explode --input dataset/gh_conversations.json

# Step 5: build per-condition train/val splits
python lib/data/split.py vqa --input dataset/vqa_pairs.json --output_dir dataset/splits
```

### Data Pipeline (NACC dataset)
```bash
# Step 1: generate MCQ pairs from NACC variables
python lib/data/nacc.py mcq --output dataset/naccqa/nacc_mcq_pairs_0.csv

# Step 2: convert MCQ CSV → conversation JSON
python lib/data/nacc.py convo --input dataset/naccqa/nacc_mcq_pairs_0.csv

# Step 3: expand to 12 question types
python lib/data/qa_types.py expand --input dataset/naccqa/NACC_conversationsQAs_exploded.json

# Step 4: canonicalize answers
python lib/data/qa_types.py review --input <expanded_output>.json

# Step 5: split into per-subset train/val/test
python lib/data/split.py nacc --input dataset/naccqa/NACC_conversationsQAs_exploded.json
```

### Custom Inference
```bash
# Edit PROMPTS in eval/inference.py, then:
python eval/inference.py
```

### SGE Job Submission
```bash
qsub scripts/MAIN.sh   # training
qsub scripts/EVAL.sh   # evaluation
```

---

## Key Configuration Options (`config.yml`)

| Key | Description |
|---|---|
| `model_id` | HuggingFace model ID |
| `use_lora` | Enable LoRA fine-tuning |
| `dataset_name` | Dataset name (used in all paths) |
| `task` | `QA`, `RRG`, or `ALL` |
| `use_kfold` | Enable k-fold cross-validation |
| `num_slice` | Max MRI slices per volume |
| `img_size` | Frame resolution in pixels |
| `train_max_len` | Max token sequence length |
| `learning_rate` | Initial learning rate |

---

## Dependencies

- `torch`, `transformers`, `peft` — model training
- `vllm` — fast inference at evaluation time
- `nibabel` — NIfTI file loading
- `cv2`, `imageio`, `decord` — video I/O
- `sklearn` — k-fold splits and metrics

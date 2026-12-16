# LoRA from scratch, validated on Qwen2.5-0.5B

A from-scratch PyTorch implementation of LoRA (Hu et al. 2021), built to
test the paper's own claims rather than just reproduce its headline
numbers. Implements the adapter module, merge/unmerge, and multi-adapter
switching without using PEFT's LoRA layer, cross-checks it against PEFT
for correctness, then compares full fine-tuning against LoRA on
Qwen2.5-0.5B for citation intent classification on SciCite (3 classes,
about 8,200 training examples).

Hardware: a single RTX 4070 Laptop GPU, 8 GB VRAM.

## Main result: full fine-tuning vs LoRA

3 seeds each (42, 123, 2024), same data, same 3 epochs, same bf16 +
8-bit AdamW setup for both methods, so the only thing that differs
between the two groups of runs is the method itself.

| Method | Val accuracy | Macro F1 | Trainable params | Peak VRAM | Train time |
|---|---|---|---|---|---|
| Full fine-tuning | 84.61% ± 0.39% | 0.8194 ± 0.0022 | 494,035,456 | 6.26 ± 0.27 GB | 410.6 ± 0.7 s |
| LoRA (r=8, Wq+Wv) | 84.54% ± 0.13% | 0.8190 ± 0.0025 | 543,360 | 3.67 ± 0.27 GB | 261.3 ± 0.5 s |

(mean ± sample standard deviation across the 3 seeds)

Accuracy and macro F1 are statistically indistinguishable between the two
methods, a 0.07 point gap with both methods' seed-to-seed spread
overlapping completely. LoRA reaches this with 909x fewer trainable
parameters, about 1.7x less peak VRAM, and in about 1.6x less wall clock
time.

## Key finding: MLP modules matter more than attention rank

The paper's own ablation (Table 5) only compares *which attention
matrices* to adapt, Wq vs Wk vs Wv vs combinations. It never tests
whether adapting the MLP (feedforward) layers helps. We extended that
question:

| Target modules | Trainable params | Val accuracy | Macro F1 | Peak VRAM | Train time |
|---|---|---|---|---|---|
| Attention only (Wq, Wv), r=8 | 543,360 | 84.61% | 0.8198 | 3.40 GB | 274.6 s |
| Attention + MLP, r=8 | 3,861,120 | 85.59% | 0.8356 | 4.28 GB | 376.3 s |

A 0.98 point accuracy gain and a 0.0158 macro F1 gain, both well outside
the noise band seen anywhere else in this project (the widest spread from
seed noise alone was ±0.39 points, and the entire rank sweep below only
spans 0.32 points). Adding LoRA to the MLP projections at r=8 beats every
single rank tested on attention alone, including r=64. The cost is 7.1x
more trainable parameters, 37% longer training, and about 0.9 GB more
VRAM, still a small fraction of full fine-tuning's cost on every axis.

## Rank ablation

Single seed (42), attention only (Wq, Wv), alpha = 2r throughout.

| Rank r | Trainable params | Val accuracy | Macro F1 | Peak VRAM | Train time |
|---|---|---|---|---|---|
| 4 | 273,024 | 84.72% | 0.8167 | 3.40 GB | 262.5 s |
| 8 | 543,360 | 84.61% | 0.8198 | 3.67 GB | 261.7 s |
| 16 | 1,084,032 | 84.72% | 0.8233 | 3.95 GB | 262.1 s |
| 64 | 4,328,064 | 84.93% | 0.8197 | 4.26 GB | 262.8 s |

Accuracy is flat across a 16x range in rank, a 0.32 point spread that's
within the noise seen across seeds elsewhere in this project. Macro F1
peaks at r=16, not the largest rank tested, the same non-monotonic
pattern the paper reports in its own GPT-2 rank sweep (Table 18). VRAM
scales modestly with rank (3.40 to 4.26 GB), training time barely moves,
the LoRA matrices stay tiny relative to the frozen backbone regardless of
rank at this model scale.

## Correctness: cross-check against PEFT

Same seed (42), same r=8, alpha=16, same target modules (Wq, Wv):

| Backend | Trainable params | Val accuracy |
|---|---|---|
| This implementation | 543,360 | 84.61% |
| PEFT | 543,360 | 84.06% |

Trainable parameter counts match exactly, including correctly handling
Qwen2.5-0.5B's grouped query attention, where Wv's output dimension (128,
from 2 key/value heads) is smaller than Wq's (896, from 14 query heads).
The 0.55 point accuracy gap is expected, not a bug: `A` is initialized
with a scaled random Gaussian here versus PEFT's Kaiming uniform init,
so even under the same global seed the two runs diverge from the first
training step.

A 7-test suite (`test_lora_linear.py`) also validates: merged and
unmerged forward passes match numerically, unmerging restores the
original frozen weight, only `A`/`B` and the classification head are
trainable, the trainable parameter count is exactly right, a second
classification head attached outside LoRALinear stays trainable and gets
counted, multi-adapter switching produces different outputs for different
adapters and restores the first adapter's output when switched back, and
merging twice without unmerging raises an error.

## Comparison to the paper's claims

From the claims list drawn up before any training started (see
`CLAIMS.md` if kept in this repo, or the project notes):

**Matched:**
- Trainable parameter reduction (abstract, Section 4.1): 909x fewer
  trainable parameters, not the paper's 10,000x GPT-3 figure, that number
  is scale-dependent and was flagged upfront as out of reach at this
  model size.
- Model quality on par with full fine-tuning (abstract, Tables 2 and 4):
  matched, 84.54% vs 84.61%, statistically indistinguishable.
- Low intrinsic rank is sufficient (Section 7.2, Table 6; Appendix H.2,
  Table 18): matched, accuracy is flat across r = 4 to 64.
- Training throughput speedup (footnote 5): directionally matched, about
  36% faster training here versus the paper's reported 25% on GPT-3.
  Different model and hardware scale, so the magnitude isn't directly
  comparable, only the direction.

**Partially matched:**
- Training memory reduction (abstract, Section 4.2): real but smaller
  than claimed, about 1.7x less VRAM versus the paper's "up to 3x." Both
  methods here already use bf16 and 8-bit AdamW, which already removes
  most of the optimizer-state cost that full fine-tuning would otherwise
  pay, so this setup understates LoRA's memory advantage against a naive
  fp32 full fine-tuning baseline, which is what the paper's own numbers
  describe.

**Not tested:**
- No additional inference latency after merging (abstract, Section 4.1):
  only validated at the level of numerical correctness (merged and
  unmerged outputs match exactly for a single `LoRALinear` layer). Did
  not benchmark actual end-to-end inference latency on the full Qwen
  model before and after merging, that would need a dedicated timing
  benchmark this phase didn't include.
- Which attention matrices to adapt (Section 7.1, Table 5): did not
  reproduce this specific ablation (Wq alone vs Wk alone vs combinations
  within attention). Fixed Wq+Wv throughout, the paper's own best
  combination, and instead ran a different ablation (attention vs
  attention+MLP, see above).
- GPT-3 175B absolute figures (1.2TB to 350GB memory, 10,000x parameters):
  scale-dependent, flagged as out of reach before any training started.
- Subspace similarity / intrinsic rank analysis (Section 7.2 to 7.3): a
  separate research exercise, out of scope for this phase.
- Low-data regime (Appendix F.3): not tested, SciCite's ~8,200 training
  examples were used in full for every run.
- Combining LoRA with prefix tuning (Appendix E): out of scope.

## Limitations

- All ablations (rank, target modules) use a single seed (42), not the
  3-seed averaging used in the main comparison. Trends are consistent
  with the main comparison's noise levels but individual ablation numbers
  carry more uncertainty than the main result.
- The DistilBERT baseline (about 86%, from an earlier phase of this
  project) is included only as a reference point. It is a different
  model entirely and was never run through this project's controlled
  comparison, it should not be read as "DistilBERT beats LoRA" or
  anything like that.
- The VRAM comparison, as noted above, uses 8-bit AdamW for full
  fine-tuning too, which is the right choice for a fair same-precision
  comparison, but means the absolute VRAM gap undersells what LoRA's
  advantage would look like against a more naive full fine-tuning setup.
- Inference latency after merging was validated for numerical
  correctness only, not benchmarked for speed.

## Reproduce the main result

```
python preprocess.py --model_name Qwen/Qwen2.5-0.5B --output_dir data/tokenized_qwen
python train_comparison.py --method full_ft
python train_comparison.py --method lora
```

## Full reproduction

```
# unit tests for the from-scratch LoRALinear module
python test_lora_linear.py

# cross-check against PEFT (single seed)
python train_qwen_lora.py --backend custom --seed 42
python train_qwen_lora.py --backend peft --seed 42

# rank ablation
python train_ablation.py --study rank

# target module ablation
python train_ablation.py --study target_modules
```

All runs log to MLflow. Run `mlflow ui` from this directory to compare
runs visually.

## Notes on environment

This was built and run on Windows. Two environment-specific issues came
up that are worth knowing if running this elsewhere:

- `transformers` tries to auto-fetch optimized kernel implementations
  (Liger kernels) the first time a model's `.train()` is called. These
  need `triton`, which has poor native Windows support. Fixed by setting
  `os.environ["USE_HUB_KERNELS"] = "0"` before importing `transformers`.
- Plain fp32 full fine-tuning appeared to "succeed" at 9.98 GB peak
  memory on an 8 GB card, this is almost certainly the Windows NVIDIA
  driver silently falling back to slow shared system memory rather than
  erroring, not a sign that fp32 actually fits. bf16 + 8-bit AdamW
  (confirmed at 4.78 GB peak) is what this project actually trains with.

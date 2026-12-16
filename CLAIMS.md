# Claims to test, from the LoRA paper

Drawn up before any training in this project started. Page and section
references are to Hu et al. 2021 (arXiv:2106.09685v2).

1. **Trainable parameter reduction.** Abstract (p.1): "LoRA can reduce
   the number of trainable parameters by 10,000 times" (GPT-3 175B case).
   Mechanism in Section 4.1 (p.4): trainable params scale as
   `2 x L x d_model x r`. Testable directly, exact count from our own
   `LoRALinear`.

2. **Training memory reduction.** Abstract (p.1): "GPU memory requirement
   by 3 times." Section 4.2 (p.5): "up to 2/3 if r << d_model," with a
   GPT-3 example of 1.2TB to 350GB. Partially testable, relative ratio at
   our own scale, not the absolute GPT-3 numbers.

3. **Model quality on par with or better than full fine-tuning.**
   Abstract (p.1), demonstrated on RoBERTa/DeBERTa/GPT-2 (Table 2, p.6)
   and GPT-3 (Table 4, p.8). Testable only for our one model and task,
   not as a generalization across architectures.

4. **No additional inference latency after merging.** Abstract (p.1) and
   Section 4.1 (p.4). Testable directly: forward pass timing before and
   after `merge()` should be statistically indistinguishable.

5. **Low intrinsic rank is sufficient.** Section 7.2 (p.10, Table 6) and
   Appendix H.2 (p.26, Table 18): performance is roughly flat or peaks at
   small r, not monotonically improving with larger r. Testable directly
   via a rank sweep.

6. **Which weight matrices to adapt matters more than rank.** Section 7.1
   (p.10, Table 5): adapting both Wq and Wv at a fixed parameter budget
   beats putting the same budget into one matrix type. Testable, though
   the paper's own ablation is about which matrices *within* attention,
   not attention vs MLP.

7. **Training throughput speedup.** Footnote 5 (p.5): a 25% speedup on
   GPT-3 175B, since gradients aren't computed for most parameters.
   Partially testable, our own wall-clock time per run, not comparable in
   magnitude to the GPT-3 number.

## Not realistically testable at this project's scale

- The GPT-3 175B absolute numbers specifically (1.2TB to 350GB, 10,000x
  parameter reduction), scale-dependent.
- The subspace similarity / SVD overlap analysis (Section 7.2 to 7.3,
  p.10 to 12) arguing ∆W has low intrinsic rank in a deeper sense, a
  separate research exercise.
- Combining LoRA with prefix tuning (Appendix E, p.20).
- The low-data regime study (Appendix F.3, p.22 to 23, MNLI-100/1k/10k),
  not attempted with SciCite's ~8,200 examples.

See `README.md` for what actually happened against each of these.

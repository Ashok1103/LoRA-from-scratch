"""
Step 7 ablations: effect of LoRA rank, and effect of which modules get LoRA.

Single seed (42) per config, this is an ablation looking for trends across
configs, not a re-run of the full 3-seed statistical comparison from step 6.

Rank study: r in [4, 8, 16, 64], alpha = 2 * r to keep the same ratio used
in steps 5 and 6 (r=8, alpha=16), attention only (Wq, Wv).

Target module study: r=8, alpha=16, attention only (Wq, Wv) vs attention
plus MLP (Wq, Wv, gate_proj, up_proj, down_proj).

Run as:
    python train_ablation.py --study rank
    python train_ablation.py --study target_modules
"""

import argparse
import os
os.environ["USE_HUB_KERNELS"] = "0"

import time

import numpy as np
import mlflow
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed,
)

from lora_utils import apply_lora, count_trainable_parameters

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DATA_DIR = "data/tokenized_qwen"
NUM_LABELS = 3
SEED = 42

RANKS = [4, 8, 16, 64]
ATTENTION_ONLY = ["q_proj", "v_proj"]
ATTENTION_PLUS_MLP = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]

device = "cuda" if torch.cuda.is_available() else "cpu"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


class MLflowEpochLogger(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = int(state.epoch) if state.epoch is not None else state.global_step
        for key in ["loss", "eval_loss", "eval_accuracy", "eval_macro_f1"]:
            if key in logs:
                mlflow.log_metric(key, logs[key], step=step)


def run_one(label, target_modules, r, alpha, tokenizer, dataset):
    set_seed(SEED)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS, dtype=torch.bfloat16
    )
    model = apply_lora(model, target_modules, r=r, alpha=alpha)
    model.score.weight.requires_grad = True
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    trainable, total = count_trainable_parameters(model)

    training_args = TrainingArguments(
        output_dir=f"models/ablation_{label}",
        learning_rate=2e-4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        eval_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        bf16=True,
        optim="adamw_bnb_8bit",
        report_to="none",
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
        callbacks=[MLflowEpochLogger()],
    )

    with mlflow.start_run(run_name=label):
        mlflow.log_params({
            "label": label,
            "r": r,
            "alpha": alpha,
            "target_modules": target_modules,
            "seed": SEED,
            "trainable_params": trainable,
            "total_params": total,
        })

        torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        trainer.train()
        train_time_sec = time.time() - start_time
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

        eval_results = trainer.evaluate()

        mlflow.log_metric("final_val_accuracy", eval_results["eval_accuracy"])
        mlflow.log_metric("final_val_macro_f1", eval_results["eval_macro_f1"])
        mlflow.log_metric("peak_vram_gb", peak_vram_gb)
        mlflow.log_metric("train_time_sec", train_time_sec)

    print(f"\n{label}:")
    print(f"  r={r}, alpha={alpha}, target_modules={target_modules}")
    print(f"  trainable params: {trainable:,}")
    print(f"  val accuracy:     {eval_results['eval_accuracy']:.4f}")
    print(f"  val macro F1:     {eval_results['eval_macro_f1']:.4f}")
    print(f"  peak VRAM:        {peak_vram_gb:.2f} GB")
    print(f"  train time:       {train_time_sec:.1f} s")

    del model, trainer
    torch.cuda.empty_cache()


def main(study):
    dataset = load_from_disk(DATA_DIR)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mlflow.set_experiment("scicite-qwen-ablations")

    if study == "rank":
        for r in RANKS:
            alpha = 2 * r
            run_one(f"rank_r{r}", ATTENTION_ONLY, r, alpha, tokenizer, dataset)

    elif study == "target_modules":
        run_one("target_attention_only", ATTENTION_ONLY, r=8, alpha=16,
                 tokenizer=tokenizer, dataset=dataset)
        run_one("target_attention_plus_mlp", ATTENTION_PLUS_MLP, r=8, alpha=16,
                 tokenizer=tokenizer, dataset=dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["rank", "target_modules"], required=True)
    args = parser.parse_args()
    main(args.study)
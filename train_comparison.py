"""
Step 6, main comparison: full fine-tuning vs our from-scratch LoRA on
Qwen2.5-0.5B, 3 seeds each. Everything but the method is identical between
the two groups of runs, same seeds, same data, same epochs, same bf16 +
8-bit AdamW setup, so the only thing that can explain a difference in the
numbers is the method itself.

Logs accuracy, macro F1, trainable params, peak VRAM, and training time
to MLflow for every run.

Run as:
    python train_comparison.py --method full_ft
    python train_comparison.py --method lora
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
TARGET_MODULES = ["q_proj", "v_proj"]
R = 8
ALPHA = 16

# same 3 seeds used for both methods, this is what makes the comparison fair
SEEDS = [42, 123, 2024]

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


def build_model(method):
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS, dtype=torch.bfloat16
    )
    if method == "lora":
        model = apply_lora(model, TARGET_MODULES, r=R, alpha=ALPHA)
        model.score.weight.requires_grad = True
    # full_ft needs nothing extra here, every parameter is trainable by default
    return model


def run_one(method, seed, tokenizer, dataset):
    set_seed(seed)

    model = build_model(method)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    trainable, total = count_trainable_parameters(model)

    # LoRA generally wants a higher lr than full fine-tuning, same choice
    # we validated in step 5's cross-check against PEFT
    learning_rate = 2e-4 if method == "lora" else 2e-5
    run_name = f"{method}_seed{seed}"

    training_args = TrainingArguments(
        output_dir=f"models/compare_{run_name}",
        learning_rate=learning_rate,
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
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
        callbacks=[MLflowEpochLogger()],
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "method": method,
            "seed": seed,
            "learning_rate": learning_rate,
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

    print(f"\n{run_name}:")
    print(f"  trainable params: {trainable:,}")
    print(f"  val accuracy:     {eval_results['eval_accuracy']:.4f}")
    print(f"  val macro F1:     {eval_results['eval_macro_f1']:.4f}")
    print(f"  peak VRAM:        {peak_vram_gb:.2f} GB")
    print(f"  train time:       {train_time_sec:.1f} s")

    # free the model before the next run, we reuse one process for all 3 seeds
    del model, trainer
    torch.cuda.empty_cache()


def main(method):
    dataset = load_from_disk(DATA_DIR)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mlflow.set_experiment("scicite-qwen-main-comparison")

    for seed in SEEDS:
        run_one(method, seed, tokenizer, dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["full_ft", "lora"], required=True)
    args = parser.parse_args()
    main(args.method)
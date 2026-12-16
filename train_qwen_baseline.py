"""
Baseline: full fine-tune Qwen2.5-0.5B for sequence classification on SciCite.

This is step 2 of the LoRA project, confirm the full fine-tuning baseline
actually trains and gives a reasonable accuracy, before building LoRA on
top of it. Only one run here (lr=2e-5, batch size 16, 3 epochs), the
multi-seed comparison against LoRA happens later.

Uses bf16 + bitsandbytes 8-bit AdamW since check_vram.py showed this
comfortably fits our 8GB card (about 4.8 GB peak), while plain fp32
training did not actually fit.
"""

import os
os.environ["USE_HUB_KERNELS"] = "0"

import numpy as np
import mlflow
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DATA_DIR = "data/tokenized_qwen"
NUM_LABELS = 3
OUTPUT_DIR = "models/qwen_full_baseline"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}


class MLflowEpochLogger(TrainerCallback):
    """Same pattern as the DistilBERT training script, logs train loss,
    val loss, and val accuracy to MLflow after each epoch."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = int(state.epoch) if state.epoch is not None else state.global_step
        for key in ["loss", "eval_loss", "eval_accuracy"]:
            if key in logs:
                mlflow.log_metric(key, logs[key], step=step)


def main():
    dataset = load_from_disk(DATA_DIR)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS, dtype=torch.bfloat16
    )
    # the classification head (score.weight) is randomly initialized, it was
    # never part of the pretrained causal LM checkpoint, that is expected
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=2e-5,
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
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
        callbacks=[MLflowEpochLogger()],
    )

    mlflow.set_experiment("scicite-qwen-baseline")
    with mlflow.start_run(run_name="full_ft_lr2e-5_bs16"):
        mlflow.log_params({
            "learning_rate": 2e-5,
            "batch_size": 16,
            "num_epochs": 3,
            "model": MODEL_NAME,
            "method": "full_fine_tune",
        })

        trainer.train()
        eval_results = trainer.evaluate()
        mlflow.log_metric("final_val_accuracy", eval_results["eval_accuracy"])

        trainer.save_model(f"{OUTPUT_DIR}/final")

    print(f"\nFinal val accuracy: {eval_results['eval_accuracy']:.4f}")


if __name__ == "__main__":
    main()
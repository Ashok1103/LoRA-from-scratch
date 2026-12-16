"""
Train LoRA on Qwen2.5-0.5B for SciCite, using either our from-scratch
LoRALinear or the PEFT library, with everything else identical. This is
step 5 of the LoRA project: the two backends should land on similar
accuracy if our LoRALinear is correct.

Only the query and value projections get LoRA (Wq, Wv), matching the
paper's best result for a given parameter budget (Table 5, page 10).
"""

import argparse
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
    set_seed,
)

from lora_utils import apply_lora, count_trainable_parameters

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DATA_DIR = "data/tokenized_qwen"
NUM_LABELS = 3
TARGET_MODULES = ["q_proj", "v_proj"]
R = 8
ALPHA = 16

device = "cuda" if torch.cuda.is_available() else "cpu"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}


class MLflowEpochLogger(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = int(state.epoch) if state.epoch is not None else state.global_step
        for key in ["loss", "eval_loss", "eval_accuracy"]:
            if key in logs:
                mlflow.log_metric(key, logs[key], step=step)


def build_custom_model():
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS, dtype=torch.bfloat16
    )
    model = apply_lora(model, TARGET_MODULES, r=R, alpha=ALPHA)
    model.score.weight.requires_grad = True  # the classification head, train it too
    return model


def build_peft_model():
    from peft import LoraConfig, get_peft_model

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS, dtype=torch.bfloat16
    )
    config = LoraConfig(
        r=R,
        lora_alpha=ALPHA,
        target_modules=TARGET_MODULES,
        task_type="SEQ_CLS",
        modules_to_save=["score"],  # PEFT's way of saying "also train this layer"
    )
    model = get_peft_model(model, config)
    return model


def main(backend, seed):
    set_seed(seed)

    dataset = load_from_disk(DATA_DIR)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if backend == "custom":
        model = build_custom_model()
    elif backend == "peft":
        model = build_peft_model()
    else:
        raise ValueError(f"unknown backend: {backend}")

    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    trainable, total = count_trainable_parameters(model)
    print(f"Backend: {backend}")
    print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    training_args = TrainingArguments(
        output_dir=f"models/qwen_lora_{backend}_seed{seed}",
        learning_rate=2e-4,  # LoRA generally wants a higher lr than full fine-tuning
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

    mlflow.set_experiment("scicite-qwen-lora-crosscheck")
    with mlflow.start_run(run_name=f"{backend}_seed{seed}"):
        mlflow.log_params({
            "backend": backend,
            "seed": seed,
            "r": R,
            "alpha": ALPHA,
            "target_modules": TARGET_MODULES,
            "learning_rate": 2e-4,
            "trainable_params": trainable,
        })

        trainer.train()
        eval_results = trainer.evaluate()
        mlflow.log_metric("final_val_accuracy", eval_results["eval_accuracy"])

    print(f"\n{backend} final val accuracy: {eval_results['eval_accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["custom", "peft"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.backend, args.seed)
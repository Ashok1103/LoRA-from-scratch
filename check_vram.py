"""
Quick check: does full fine-tuning of Qwen2.5-0.5B fit on our 8GB GPU?

This does not train on real data. It just builds the model, runs one
forward pass, one backward pass, and one optimizer step with dummy
inputs shaped like our actual SciCite batches, then reports the peak
VRAM used. We try a few configs, worst case to best case, so we know
exactly which tricks we actually need instead of guessing.

Run this in the torch_env environment:
    python check_vram.py
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
NUM_LABELS = 3
SEQ_LEN = 128
BATCH_SIZE = 16  # same as our lr2e-5_bs16 DistilBERT run


def make_dummy_batch(vocab_size, batch_size, seq_len, device):
    # random token ids, this is just to stress-test memory, not to learn anything
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    attention_mask = torch.ones(batch_size, seq_len, device=device, dtype=torch.long)
    labels = torch.randint(0, NUM_LABELS, (batch_size,), device=device)
    return input_ids, attention_mask, labels


def try_config(name, use_bf16, use_8bit_adam, use_grad_checkpoint, batch_size):
    print(f"\n=== {name} (batch_size={batch_size}) ===")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dtype = torch.bfloat16 if use_bf16 else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=NUM_LABELS, torch_dtype=dtype
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.to("cuda")

        if use_grad_checkpoint:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False

        if use_8bit_adam:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=2e-5)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

        input_ids, attention_mask, labels = make_dummy_batch(
            tokenizer.vocab_size, batch_size, SEQ_LEN, "cuda"
        )

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        outputs.loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"Peak VRAM = {peak_gb:.2f} GB")

    except torch.cuda.OutOfMemoryError:
        print("OUT OF MEMORY at this config")
    finally:
        # drop everything from this config so the next one starts clean
        for var in ["model", "optimizer", "input_ids", "attention_mask", "labels", "outputs"]:
            if var in dir():
                del locals()[var]
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # worst case: fp32 weights, plain AdamW, no tricks
    try_config("fp32, plain AdamW", use_bf16=False, use_8bit_adam=False,
                use_grad_checkpoint=False, batch_size=BATCH_SIZE)

    # bf16 weights, plain AdamW (optimizer states still fp32 internally)
    try_config("bf16, plain AdamW", use_bf16=True, use_8bit_adam=False,
                use_grad_checkpoint=False, batch_size=BATCH_SIZE)

    # bf16 weights, 8-bit AdamW
    try_config("bf16, 8-bit AdamW", use_bf16=True, use_8bit_adam=True,
                use_grad_checkpoint=False, batch_size=BATCH_SIZE)

    # bf16 weights, 8-bit AdamW, gradient checkpointing
    try_config("bf16, 8-bit AdamW, grad checkpointing", use_bf16=True, use_8bit_adam=True,
                use_grad_checkpoint=True, batch_size=BATCH_SIZE)
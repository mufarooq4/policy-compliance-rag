"""Phase 3 - QLoRA fine-tuning with peft + trl + bitsandbytes (one run = one LoRA rank / target set).

LoRA: h = W0 x + (alpha / r) * B A x,   W0 frozen (4-bit NF4), A in R^{r x k}, B in R^{d x r}, B initialised to 0.
Run as a separate process pinned to one GPU (no DataParallel on Kaggle's 2xT4), e.g.
    CUDA_VISIBLE_DEVICES=0 python phase3_peft/train_qlora.py --r 8 --alpha 16 --target attn_mlp \
        --train data/sft_train.jsonl --val data/sft_val.jsonl --out phase3_peft/rank_r8
"""
import argparse
import json
import os
import time

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer

TARGETS = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],                                    # where to look
    "attn_mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # + what to write
}


class EfficiencyLogger(TrainerCallback):
    """Wall-clock time per epoch and peak GPU memory (allocated / reserved) during training."""

    def __init__(self):
        self.epoch_times, self._t0, self.train_t0 = [], None, None

    def on_train_begin(self, args, state, control, **kw):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.train_t0 = time.time()

    def on_epoch_begin(self, args, state, control, **kw):
        self._t0 = time.time()

    def on_epoch_end(self, args, state, control, **kw):
        self.epoch_times.append(time.time() - self._t0)
        print(f"epoch {len(self.epoch_times)} time {self.epoch_times[-1]:.0f}s | peak VRAM {peak_mb():.0f} MB")


def peak_mb(reserved=False):
    if not torch.cuda.is_available():
        return 0.0
    return (torch.cuda.max_memory_reserved() if reserved else torch.cuda.max_memory_allocated()) / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="phase3_peft/rank_r16")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--target", choices=list(TARGETS), default="attn_mlp")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # 1) frozen 4-bit NF4 base (QLoRA), fp16 compute because the T4 has no bf16 support
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, dtype=torch.float16,
                                                 device_map={"": 0})
    model.config.use_cache = False
    base_mb = peak_mb()

    # 2) LoRA config: rank r, scaling alpha/r, which projections get adapters
    lora = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=TARGETS[a.target],
                      bias="none", task_type="CAUSAL_LM")

    # 3) prompt-completion chat data -> loss only on the assistant JSON (completion_only_loss)
    ds = load_dataset("json", data_files={"train": a.train, "validation": a.val})
    ds = ds.remove_columns([c for c in ds["train"].column_names if c not in ("prompt", "completion")])
    n_steps = max(1, int(len(ds["train"]) * a.epochs / (a.bs * a.grad_accum)))
    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_steps=0.05, weight_decay=0.0, max_grad_norm=1.0,
        fp16=True, bf16=False, gradient_checkpointing=True, optim="paged_adamw_8bit",
        max_length=a.max_len, packing=False, completion_only_loss=True,
        logging_steps=max(1, n_steps // 40), eval_strategy="steps", eval_steps=max(1, n_steps // 8),
        save_strategy="no", report_to="none", seed=a.seed)
    eff = EfficiencyLogger()
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["validation"],
                         processing_class=tok, peft_config=lora, callbacks=[eff])

    if hasattr(trainer.model, "get_nb_trainable_parameters"):     # PEFT counts packed 4-bit weights correctly
        trainable, total = trainer.model.get_nb_trainable_parameters()
    else:
        trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in trainer.model.parameters())
    print(f"[r={a.r} alpha={a.alpha} {a.target}] trainable params: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.3f}%)")
    print(f"examples after tokenisation/truncation: train {len(trainer.train_dataset)}, val {len(trainer.eval_dataset)}")

    trainer.train()
    final_eval = trainer.evaluate()
    adapter_dir = os.path.join(a.out, "adapter")
    trainer.save_model(adapter_dir)
    tok.save_pretrained(adapter_dir)
    adapter_mb = sum(os.path.getsize(os.path.join(adapter_dir, f)) for f in os.listdir(adapter_dir)
                     if f.startswith("adapter_model")) / 2 ** 20
    train_time = time.time() - eff.train_t0
    log = {"run": os.path.basename(a.out.rstrip("/")), "base_model": a.model,
           "quantization": "4-bit NF4 + double quant, fp16 compute",
           "lora_r": a.r, "lora_alpha": a.alpha, "lora_scaling_alpha_over_r": a.alpha / a.r,
           "target": a.target, "target_modules": TARGETS[a.target], "lora_dropout": a.dropout,
           "learning_rate": a.lr, "epochs": a.epochs, "effective_batch": a.bs * a.grad_accum, "max_length": a.max_len,
           "train_examples": len(trainer.train_dataset), "val_examples": len(trainer.eval_dataset),
           "trainable_params": trainable, "total_params": total, "trainable_pct": 100 * trainable / total,
           "adapter_size_mb": adapter_mb, "base_model_load_mb": base_mb,
           "peak_vram_mb": peak_mb(), "peak_vram_reserved_mb": peak_mb(reserved=True),
           "train_time_s": train_time, "epoch_times_s": eff.epoch_times,
           "time_per_epoch_s": train_time / max(a.epochs, 1e-9),
           "final_eval_loss": final_eval.get("eval_loss"),
           "log_history": trainer.state.log_history}
    with open(os.path.join(a.out, "training_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"saved adapter to {adapter_dir} | {adapter_mb:.1f} MB | peak VRAM {log['peak_vram_mb']:.0f} MB | "
          f"{train_time / 60:.1f} min")


if __name__ == "__main__":
    main()

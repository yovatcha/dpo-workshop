#!/usr/bin/env python3
"""
    python preference_finetuning_dpo.py                 # ค่าเริ่มต้น (60 steps)
    python preference_finetuning_dpo.py --max-steps 300 # เทรนนานขึ้น ผลชัดขึ้น
    python preference_finetuning_dpo.py --device cpu     # บังคับใช้ CPU
"""
import os
# ต้องตั้งก่อน import torch: ให้ op ที่ MPS ยังไม่รองรับ fall back ไป CPU แทน error
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

TEST_PROMPTS = [
    "Explain why the sky is blue to a 10-year-old.",
    "I feel stressed about my exams. Any advice?",
    "Write a short, friendly email asking my professor for a deadline extension.",
]


def pick_device(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def chat(model, tokenizer, prompt: str, max_new_tokens: int = 200) -> str:
    # greedy เพื่อให้เทียบ before/after บน prompt เดิมได้คงที่
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def parse_args():
    p = argparse.ArgumentParser(description="Preference fine-tuning (DPO) — local/VSCode")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    p.add_argument("--subset", type=int, default=2000, help="จำนวนตัวอย่างที่ใช้เทรน (เพิ่ม=ผลดีขึ้นแต่ช้าลง)")
    p.add_argument("--data", default=None, help="ไฟล์ .jsonl คู่ chosen/rejected ที่สร้างเอง (ไม่ใส่ = ใช้ ultrafeedback)")
    p.add_argument("--max-steps", type=int, default=60, help="จำนวน step (เพิ่มเป็น 300+ เพื่อผลชัดขึ้น)")
    p.add_argument("--beta", type=float, default=0.1, help="ความยึดติดกับ reference model")
    p.add_argument("--batch-size", type=int, default=1, help="micro-batch ต่อ step (เพิ่มได้ถ้าแรมเหลือ)")
    p.add_argument("--grad-accum", type=int, default=8, help="effective batch = batch-size x grad-accum")
    p.add_argument("--max-length", type=int, default=512, help="ความยาว prompt+คำตอบสูงสุด (ลดเป็น 256 ถ้า MPS แรมไม่พอ)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-new-tokens", type=int, default=600)
    p.add_argument("--out", default="qwen-dpo-adapter", help="โฟลเดอร์เซฟ LoRA adapter")
    return p.parse_args()


def main():
    args = parse_args()
    device = pick_device(args.device)

    print("=" * 80)
    print(f"Device: {device}")
    if device == "mps":
        print("→ Apple Silicon (MPS) + fp32 — รันได้ แต่ช้ากว่า NVIDIA GPU")
    elif device == "cpu":
        print("⚠️  CPU ล้วน จะช้ามาก — แนะนำลด --subset และ --max-steps (เช่น --subset 500 --max-steps 30)")
    print("=" * 80)

    print(f"\n[1/5] โหลดโมเดล: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)   # fp32 เพื่อความเสถียรบน MPS/CPU
    model.to(device)

    print("\n[2/5] คำตอบก่อนเทรน (BEFORE)\n")
    before = {}
    for prompt in TEST_PROMPTS:
        before[prompt] = chat(model, tokenizer, prompt, args.max_new_tokens)
        print("Q:", prompt)
        print("BEFORE:", before[prompt])
        print("-" * 80)

    if args.data:
        print(f"\n[3/5] โหลด dataset จากไฟล์: {args.data}")
        train = load_dataset("json", data_files=args.data, split="train")
    else:
        print(f"\n[3/5] โหลด dataset (subset = {args.subset})")
        full = load_dataset("trl-lib/ultrafeedback_binarized", split="train")
        train = full.shuffle(seed=42).select(range(args.subset))
    ex = train[0]
    print("\nตัวอย่างข้อมูล 1 แถว (แต่ละ field เป็น list ของ {'role','content'}):")
    print("  PROMPT   :", ex["chosen"][0]["content"][:160])
    print("  CHOSEN   :", ex["chosen"][-1]["content"][:160])
    print("  REJECTED :", ex["rejected"][-1]["content"][:160])

    print(f"\n[4/5] เทรน DPO + LoRA — steps={args.max_steps}, effective batch={args.batch_size * args.grad_accum}, max_length={args.max_length}")
    on_cuda = device == "cuda"
    use_bf16 = on_cuda and torch.cuda.is_bf16_supported()

    peft_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM",
    )

    training_args = DPOConfig(
        output_dir="qwen-dpo",
        beta=args.beta,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        warmup_steps=max(5, args.max_steps // 10),
        logging_steps=10,
        max_length=args.max_length,
        gradient_checkpointing=False,    # โมเดลเล็ก ไม่ต้องใช้ + เลี่ยงปัญหา grad กับ PEFT
        bf16=use_bf16,                   # True เฉพาะ A100/L4
        fp16=on_cuda and not use_bf16,   # True เฉพาะ NVIDIA เก่า (T4) — บน MPS/CPU = fp32
        dataloader_pin_memory=False,     # ปิดบน MPS/CPU (กัน warning)
        report_to="none",
        save_strategy="no",
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()

    # rewards/margins กว้างขึ้น = หลักฐานว่าโมเดลเรียน preference
    margins = [l for l in trainer.state.log_history if "rewards/margins" in l]
    if margins:
        last = margins[-1]
        print(
            f"\n📊 ล่าสุด: rewards/margins={last.get('rewards/margins'):.3f} "
            f"(ยิ่งกว้าง=ดี) · rewards/accuracies={last.get('rewards/accuracies'):.3f} (เข้าใกล้ 1.0=ดี)"
        )

    print("\n[5/5] เทียบ BEFORE vs AFTER\n")
    for prompt in TEST_PROMPTS:
        print("Q:", prompt)
        print("  BEFORE:", before[prompt])
        print("  AFTER :", chat(model, tokenizer, prompt, args.max_new_tokens))
        print("=" * 90)

    trainer.save_model(args.out)
    print(f"\n✅ เสร็จ! เซฟ LoRA adapter ไว้ที่: {args.out}/")
    print("โหลดกลับมาใช้:  PeftModel.from_pretrained(base_model, '%s')" % args.out)


if __name__ == "__main__":
    main()

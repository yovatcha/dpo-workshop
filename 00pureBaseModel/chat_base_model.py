#!/usr/bin/env python3
"""
    python chat_base_model.py                      # โหมดคุยโต้ตอบ
    python chat_base_model.py --prompt "..."       # ถามครั้งเดียว
    python chat_base_model.py --device cpu          # บังคับใช้ CPU
"""
import os
# ต้องตั้งก่อน import torch: ให้ op ที่ MPS ยังไม่รองรับ fall back ไป CPU แทน error
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def chat(model, tokenizer, prompt: str, max_new_tokens: int = 200) -> str:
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


def main():
    p = argparse.ArgumentParser(description="คุยกับ base model ก่อนเทรน DPO")
    p.add_argument("--model", default=BASE_MODEL, help="ชื่อ/โฟลเดอร์ base model")
    p.add_argument("--prompt", default=None, help="ถามครั้งเดียว; ถ้าไม่ใส่จะเข้าโหมดคุยโต้ตอบ")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    p.add_argument("--max-new-tokens", type=int, default=1000)
    args = p.parse_args()

    device = pick_device(args.device)
    print(f"Device: {device}")
    print(f"โหลด base model (ยังไม่เทรน): {args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(device).eval()

    if args.prompt:
        print("\n🤖", chat(model, tokenizer, args.prompt, args.max_new_tokens))
        return

    print("\nโหมดคุยโต้ตอบ — พิมพ์คำถามอะไรก็ได้ (พิมพ์ 'exit' เพื่อออก)")
    while True:
        try:
            q = input("\n🟢 คุณ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in ("exit", "quit", "ออก", ""):
            break
        print("🤖 โมเดล:", chat(model, tokenizer, q, args.max_new_tokens))


if __name__ == "__main__":
    main()

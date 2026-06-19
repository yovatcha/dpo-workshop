#!/usr/bin/env python3
"""
    python use_trained_model.py                      # โหมดคุยโต้ตอบ
    python use_trained_model.py --prompt "..."       # ถามครั้งเดียว
    python use_trained_model.py --merge              # รวม adapter เข้า base ให้ inference เร็วขึ้น
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # ต้องตรงกับตอนเทรน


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
    p = argparse.ArgumentParser(description="ใช้โมเดล DPO ที่เทรนไว้")
    p.add_argument("--adapter", default="qwen-dpo-adapter", help="โฟลเดอร์ LoRA adapter ที่เทรนไว้")
    p.add_argument("--prompt", default=None, help="ถามครั้งเดียว; ถ้าไม่ใส่จะเข้าโหมดคุยโต้ตอบ")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    p.add_argument("--max-new-tokens", type=int, default=1000)
    p.add_argument("--merge", action="store_true", help="รวม adapter เข้า base (inference เร็วขึ้น)")
    args = p.parse_args()

    device = pick_device(args.device)
    print(f"Device: {device}")
    print(f"โหลด base: {BASE_MODEL}  +  adapter: {args.adapter}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(base, args.adapter)   # แปะ adapter ที่เทรนไว้เข้า base
    if args.merge:
        model = model.merge_and_unload()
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

#!/usr/bin/env python3
"""
    python build_preference_data.py
    python build_preference_data.py --judge-model Qwen/Qwen2.5-3B-Instruct   # judge เก่งขึ้น (~3GB)
    python build_preference_data.py --prompts-file my_prompts.txt --out my_pref.jsonl
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import random
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SAMPLE_PROMPTS = [
    "Explain why the sky is blue to a 10-year-old.",
    "I feel stressed about my exams. Any advice?",
    "What are three practical tips for saving money as a student?",
    "Summarize the water cycle in 3 sentences.",
    "ช่วยแนะนำวิธีเริ่มต้นออกกำลังกายสำหรับมือใหม่",
]

# rubric: บอกผู้ตัดสินให้ดู helpfulness/accuracy/clarity และห้ามให้รางวัลกับความยาว (กัน length bias)
JUDGE_TEMPLATE = (
    "You are an impartial judge. Two answers were written for the same question. "
    "Decide which answer is better based on: helpfulness, accuracy, clarity, and relevance. "
    "Do NOT reward an answer just for being longer or more formatted.\n\n"
    "Question:\n{q}\n\n"
    "Answer A:\n{a}\n\n"
    "Answer B:\n{b}\n\n"
    "Respond in EXACTLY this format:\n"
    "Winner: A\n"
    "Reason: <one short sentence>"
)


def pick_device(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_lm(model_id: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()
    return model, tok


def generate(model, tok, prompt, max_new_tokens=800, temperature=0.9, seed=0):
    # sample (temperature) เพื่อให้เรียก 2 ครั้งได้คำตอบต่างกัน
    torch.manual_seed(seed)
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=True, temperature=temperature, top_p=0.9,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def judge(model, tok, prompt, ans_a, ans_b, max_new_tokens=600):
    # greedy เพื่อให้ผลตัดสินคงที่
    text = tok.apply_chat_template(
        [{"role": "user", "content": JUDGE_TEMPLATE.format(q=prompt, a=ans_a, b=ans_b)}],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    verdict = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    # หาบรรทัด "Winner: A/B" ก่อน ถ้าไม่เจอค่อย fallback หา A/B เดี่ยว ๆ
    m = re.search(r"^\s*winner\s*[:\-]?\s*\*?\s*([AB])\b", verdict, re.IGNORECASE | re.MULTILINE)
    if not m:
        m = re.search(r"\b([AB])\b", verdict)
    pick = m.group(1).upper() if m else None

    rm = re.search(r"reason\s*[:\-]?\s*(.+)", verdict, re.IGNORECASE)
    reason = rm.group(1).strip().splitlines()[0][:140] if rm else verdict.replace("\n", " ")[:140]
    return pick, reason


def as_pair(prompt, chosen, rejected):
    # รูปแบบ conversational ที่ DPOTrainer โหลดได้ตรง ๆ
    return {
        "chosen": [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}],
        "rejected": [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}],
    }


def main():
    p = argparse.ArgumentParser(description="สร้างคู่ preference ด้วย LLM-as-judge")
    p.add_argument("--gen-model", default="Qwen/Qwen2.5-0.5B-Instruct", help="โมเดลที่ใช้สร้างคำตอบ")
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-0.5B-Instruct",
                   help="โมเดลผู้ตัดสิน — รุ่นใหญ่ขึ้น เช่น Qwen/Qwen2.5-3B-Instruct จะแม่นกว่า")
    p.add_argument("--prompts-file", default=None, help="ไฟล์ .txt prompt บรรทัดละอัน (ไม่ใส่ = ใช้ชุดตัวอย่าง)")
    p.add_argument("--num-prompts", type=int, default=0, help="จำกัดจำนวน prompt (0 = ทั้งหมด)")
    p.add_argument("--out", default="preference_data.jsonl")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    p.add_argument("--gen-temperature", type=float, default=0.9)
    p.add_argument("--max-new-tokens", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    device = pick_device(args.device)
    print(f"Device: {device}")

    if args.prompts_file:
        with open(args.prompts_file, encoding="utf-8") as f:
            prompts = [ln.strip() for ln in f if ln.strip()]
    else:
        prompts = list(SAMPLE_PROMPTS)
    if args.num_prompts > 0:
        prompts = prompts[:args.num_prompts]

    print(f"โหลด generator: {args.gen_model}")
    gen_model, gen_tok = load_lm(args.gen_model, device)
    if args.judge_model == args.gen_model:
        judge_model, judge_tok = gen_model, gen_tok
        print("ใช้โมเดลเดียวกันเป็น judge (เร็ว แต่ตัดสินอ่อน — ใส่ --judge-model รุ่นใหญ่ขึ้นจะดีกว่ามาก)")
    else:
        print(f"โหลด judge: {args.judge_model}")
        judge_model, judge_tok = load_lm(args.judge_model, device)

    pairs, skipped = [], 0
    for i, prompt in enumerate(prompts, 1):
        a = generate(gen_model, gen_tok, prompt, args.max_new_tokens, args.gen_temperature, seed=args.seed + 2 * i)
        b = generate(gen_model, gen_tok, prompt, args.max_new_tokens, args.gen_temperature, seed=args.seed + 2 * i + 1)

        print("\n" + "=" * 90)
        print(f"[{i}/{len(prompts)}] PROMPT: {prompt}")
        print(f"\n  ── Answer A ──\n  {a[:300]}")
        print(f"\n  ── Answer B ──\n  {b[:300]}")

        if not a or not b or a == b:
            print("  ⚠️  สองคำตอบเหมือนกัน/ว่าง — ข้าม")
            skipped += 1
            continue

        # สลับ A/B แบบสุ่ม เพื่อกัน position bias ของผู้ตัดสิน
        swap = random.random() < 0.5
        first, second = (b, a) if swap else (a, b)
        pick, reason = judge(judge_model, judge_tok, prompt, first, second)

        if pick is None:
            print("  ⚠️  อ่านคำตัดสินไม่ออก — ข้าม")
            skipped += 1
            continue

        winner_text = first if pick == "A" else second
        loser_text = second if pick == "A" else first
        chosen_label = "A" if winner_text == a else "B"        # label ตามที่โชว์ให้ผู้ใช้เห็น
        print(f"\n  ⚖️  Judge เลือก: {chosen_label}  |  เหตุผล: {reason}")
        pairs.append(as_pair(prompt, winner_text, loser_text))

    with open(args.out, "w", encoding="utf-8") as f:
        for r in pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n" + "=" * 90)
    print(f"✅ สร้างคู่ได้ {len(pairs)} คู่ (ข้าม {skipped}) → เซฟที่ {args.out}")
    print("เอาไปเทรนต่อ (จากโฟลเดอร์ 02buildPreferenceModel):")
    print(f"  python preference_finetuning_dpo.py --data ../01chooseAndReject/{args.out} --max-steps 60")


if __name__ == "__main__":
    main()

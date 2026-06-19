# 01 · Choose & Reject — สร้าง preference data

ดูว่าโมเดลสร้างคำตอบ 2 แบบ แล้ว "ผู้ตัดสิน" (LLM-as-judge) เลือก **chosen / rejected** ยังไง

## รัน

```bash
# activate venv ที่ root ก่อน (ถ้ายังไม่ได้ทำ):  source ../.venv/bin/activate
python build_preference_data.py
# อยากให้ judge แม่นขึ้น (โหลดเพิ่ม ~3GB):
python build_preference_data.py --judge-model Qwen/Qwen2.5-3B-Instruct
```

ผลลัพธ์: ไฟล์ `preference_data.jsonl` → ส่งต่อให้สเตจ **02** เอาไปเทรน

> เปลี่ยน prompt ได้ในตัวแปร `SAMPLE_PROMPTS` (ตอนนี้มี 5 อัน) หรือใส่ไฟล์เอง `--prompts-file my_prompts.txt`

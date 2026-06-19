# 00 — Pure Base Model (ก่อนเทรน)

คุยกับโมเดลตั้งต้น **Qwen2.5-0.5B-Instruct** แบบล้วน ๆ ที่ยังไม่ผ่าน DPO
ใช้เป็นตัวเทียบ **BEFORE** กับโมเดลหลังเทรนใน `02buildPreferenceModel/use_trained_model.py`

## วิธีรัน

ใช้ venv เดิมของ workshop (มี transformers + torch อยู่แล้ว):

```bash
python chat_base_model.py                                    # โหมดคุยโต้ตอบ
python chat_base_model.py --prompt "แนะนำวิธีจัดการความเครียดหน่อย"   # ถามครั้งเดียว
python chat_base_model.py --device cpu                       # บังคับ CPU ถ้า MPS มีปัญหา
```

## ความต่างจาก `use_trained_model.py`

| | base model (โปรเจกต์นี้) | trained model (02...) |
|---|---|---|
| โหลด adapter | ❌ ไม่มี | ✅ `qwen-dpo-adapter/` |
| ใช้ `peft` | ❌ | ✅ `PeftModel.from_pretrained` |
| ใช้ดู | คำตอบ "ก่อนเทรน" | คำตอบ "หลังเทรน" |

ถามคำถามเดียวกันทั้งสองฝั่งแล้วเทียบกัน จะเห็นผลของ DPO ชัดขึ้น

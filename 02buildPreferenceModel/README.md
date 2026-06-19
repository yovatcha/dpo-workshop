# 02 · Build Preference Model — เทรน + ใช้งาน

นำ preference data จากสเตจ **01** มาเทรนเพิ่มกับ base model (DPO + LoRA) แล้วลองคุยกับโมเดลที่ได้

## รัน

```bash
# activate venv ที่ root ก่อน (ถ้ายังไม่ได้ทำ):  source ../.venv/bin/activate

# 1) เทรนบนข้อมูลที่สร้างเองจากสเตจ 01
python preference_finetuning_dpo.py --data ../01chooseAndReject/preference_data.jsonl --max-steps 60

# (หรือ) เทรนบนชุดมาตรฐาน ultrafeedback
python preference_finetuning_dpo.py --max-steps 60

# 2) คุยกับโมเดลที่เทรนแล้ว
python use_trained_model.py
```

- adapter ที่เทรนได้จะอยู่ในโฟลเดอร์ `qwen-dpo-adapter/`
- ถ้า MPS แรมไม่พอ: เพิ่ม `--max-length 256` หรือใช้ `--device cpu`
- ข้อมูลจากสเตจ 01 มีไม่กี่คู่ → ใช้ `--max-steps` น้อย ๆ พอ (ไม่งั้น overfit)

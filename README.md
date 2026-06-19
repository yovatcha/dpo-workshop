# Workshop 1 — Preference Fine-tuning (DPO) บน IDE · Apple Silicon

รันการเทรน DPO จากเครื่อง Mac (M-series) ผ่าน VSCode แทน Colab

---

## ⚡ Quick start

**ติดตั้งครั้งแรก — ทำครั้งเดียว** (เปิด Terminal ใน IDE):

```bash
cd "/to/your/projects/Dir"
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

**ทุกครั้งที่จะรัน — ต้อง activate venv ก่อนเสมอ** (ให้เห็น `(.venv)` นำหน้าบรรทัด):

```bash
cd "/Users/vatcharamai/Documents/Claude/Projects/fine-tune model TA"
source .venv/bin/activate     
# activate ครั้งเดียว ใช้ได้ทั้ง 2 สเตจ

# สเตจ 1 — สร้าง preference data (choose/reject)
cd 01chooseAndReject
python build_preference_data.py            # ได้ไฟล์ preference_data.jsonl

# สเตจ 2 — เทรน + ใช้งาน
cd ../02buildPreferenceModel
python preference_finetuning_dpo.py --data ../01chooseAndReject/preference_data.jsonl --max-steps 60
python use_trained_model.py                # คุยกับโมเดลที่เทรนแล้ว
```

ออกจาก venv: พิมพ์ `deactivate`

---

## สิ่งที่ต้องมี
- macOS + Apple Silicon (M1/M2/M3/M4) — แนะนำ RAM 16GB ขึ้นไป
- Python 3.10+ (`python3 --version`)
- VSCode + extension **Python** (ของ Microsoft)

---

## ติดตั้ง (ทำครั้งเดียว)

1. เปิดโฟลเดอร์นี้ใน VSCode: **File → Open Folder**
2. เปิด Terminal ใน VSCode (เมนู Terminal → New Terminal) แล้วรัน:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -U pip
   pip install -r requirements.txt
   ```

3. เลือก interpreter ให้ VSCode: กด **Cmd+Shift+P → "Python: Select Interpreter" → เลือก `.venv`**

> รอบแรกจะดาวน์โหลด PyTorch + โมเดล (~1GB) + dataset ครั้งต่อไปจะเร็วเพราะ cache ไว้แล้ว

---

## รัน

- **จาก Terminal:** `cd` เข้าโฟลเดอร์สเตจ (`01chooseAndReject` หรือ `02buildPreferenceModel`) แล้วรันสคริปต์ในนั้น
- **กด F5 เพื่อ debug** — มี config ให้แล้วใน `.vscode/launch.json` เลือกได้ 4 แบบ:
  `01 · สร้าง preference data` / `02 · เทรนบนข้อมูลที่สร้างเอง` / `02 · เทรนบน ultrafeedback` / `02 · คุยกับโมเดลที่เทรนแล้ว`

---

## ปรับค่าได้ (CLI options)

| flag | ค่าเริ่มต้น | ความหมาย |
|---|---|---|
| `--max-steps` | 60 | จำนวน step — เพิ่มเป็น 300+ เพื่อผลชัดขึ้น |
| `--subset` | 2000 | จำนวนตัวอย่างที่ใช้เทรน |
| `--beta` | 0.1 | ความยึดติดกับ reference model (สูง=ขยับน้อย) |
| `--batch-size` | 2 | ลดเป็น 1 ถ้าแรมไม่พอ |
| `--device` | auto | `auto` / `mps` / `cpu` / `cuda` |
| `--out` | qwen-dpo-adapter | โฟลเดอร์เซฟ LoRA adapter |

ตัวอย่าง: `python preference_finetuning_dpo.py --max-steps 300 --subset 4000`

---

## หมายเหตุสำหรับ Apple Silicon (สำคัญ)

- สคริปต์ใช้ **MPS (Apple GPU) อัตโนมัติ** + **fp32** — ไม่ใช้ fp16/bf16 เพราะ MPS ยังไม่เสถียรกับ mixed precision
- ตั้ง `PYTORCH_ENABLE_MPS_FALLBACK=1` ให้แล้วในสคริปต์ — ถ้ามี op ไหนที่ MPS ยังไม่รองรับ จะหล่นไปทำบน CPU ให้เองแทนที่จะ error
- **ความเร็ว:** ~60 steps ประมาณ 10–20 นาที (แล้วแต่ชิป) ช้ากว่า NVIDIA GPU เล็กน้อย ถือว่ารับได้สำหรับ workshop
- โมเดล 0.5B + fp32 ใช้แรมราว 2–4GB — ถ้าเครื่องแรมน้อยให้ `--batch-size 1`

---

## อ่านผลยังไงว่า "เทรนได้ผล"

- ดู log ระหว่างเทรน: ค่า **`rewards/margins`** ที่ค่อย ๆ กว้างขึ้น = โมเดลกำลังเรียน preference จริง
- ท้ายรัน สคริปต์จะพิมพ์ **BEFORE vs AFTER** บน prompt เดิมให้เทียบ + สรุป margins/accuracies
- บนโมเดล 0.5B + step น้อย ความต่างของ "ข้อความ" อาจยังไม่ดราม่า แต่ margins คือหลักฐานหลัก — เพิ่ม `--max-steps` เพื่อเห็นชัดขึ้น

---

## Troubleshooting

| อาการ | วิธีแก้ |
|---|---|
| `No module named 'torch'` + เห็น `[Running]`/`[Done]` ใน output | กำลังใช้ extension **Code Runner** ที่รันด้วย system python ไม่ใช่ venv — ให้รันใน Terminal ที่ activate `.venv` แล้ว (`python preference_finetuning_dpo.py`) หรือกด **F5** แทน อย่าใช้ปุ่ม "Run Code" |
| ติดตั้ง torch ช้า/ไฟล์ใหญ่ | ปกติ — ทำครั้งเดียว |
| `mps not available` | อัป `torch>=2.3` และ macOS ให้ใหม่พอ หรือใช้ `--device cpu` |
| `MPS backend out of memory` | ลด `--max-length 256` (ตัวคุมแรมหลัก) และ `--batch-size 1` — สาเหตุคือ logits ของ vocab ใหญ่ × ความยาว seq |
| ช้ามาก | ลด `--subset 1000 --max-steps 40` |
| error เรื่อง **torchao** | `pip uninstall -y torchao` (เราไม่ได้ใช้มัน) |
| MPS op ไม่รองรับ | สคริปต์ตั้ง fallback ให้แล้ว ถ้ายังพังให้ `--device cpu` |
| AFTER เหมือน BEFORE เป๊ะ | เพิ่ม `--max-steps`; ดู `rewards/margins` เป็นหลักฐานแทน |

---

## สร้าง dataset เองด้วย LLM-as-judge (ออปชัน)

อยากเห็นว่าคู่ chosen/rejected ถูกสร้างยังไง — รัน:

```bash
cd 01chooseAndReject
python build_preference_data.py                                        # prompt ตัวอย่าง + โมเดลเดิมเป็น judge
python build_preference_data.py --judge-model Qwen/Qwen2.5-3B-Instruct  # judge แม่นขึ้น (โหลดเพิ่ม ~3GB)
```

มันจะโชว์ทีละ prompt: คำตอบ A vs B → ผู้ตัดสินเลือกอันไหน + เหตุผล แล้วเซฟเป็น `preference_data.jsonl`
จากนั้นไปสเตจ 02 เทรนบนข้อมูลที่สร้างเองด้วย `--data`:

```bash
cd ../02buildPreferenceModel
python preference_finetuning_dpo.py --data ../01chooseAndReject/preference_data.jsonl --max-steps 60
```

> judge ตัวเล็ก (0.5B) ตัดสินอ่อน เหมาะดู "กลไก" เฉย ๆ — ของจริงควรใช้ judge รุ่นใหญ่หรือ API
> ถ้าข้อมูลที่สร้างเองมีไม่กี่คู่ ให้ลด `--max-steps` (ข้อมูลน้อย วนซ้ำเยอะจะ overfit)

## โครงโฟลเดอร์

```
fine-tune model TA/
├─ 01chooseAndReject/          # สเตจ 1 — สร้าง preference data (choose/reject)
│  ├─ build_preference_data.py
│  └─ preference_data.jsonl    # ผลลัพธ์ → ส่งให้สเตจ 02
├─ 02buildPreferenceModel/     # สเตจ 2 — เทรน + ใช้งาน
│  ├─ preference_finetuning_dpo.py   # รองรับ --data
│  ├─ use_trained_model.py
│  └─ qwen-dpo-adapter/        # โมเดลที่เทรนได้
├─ .venv/                      # environment (ใช้ร่วมกันทั้ง 2 สเตจ)
├─ requirements.txt
└─ .vscode/launch.json         # ปุ่ม Run/Debug (F5)
```

→ **ตอนต่อไป: Workshop 2 — Reasoning fine-tuning** (รางวัลจากการเช็คคำตอบถูก/ผิด ด้วย RL)

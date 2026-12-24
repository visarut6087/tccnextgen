# DramaRAG Agentic Studio

ระบบเว็บแปลซับไตเติลละครจีน → ไทย แบบ Agentic AI ใช้โมเดล **`Qwen3.8-Flash-Next`** ผ่าน `.nenv/.env` (พัฒนาต่อยอดจากผลทดลอง E0/P4-A4 ใน `reports/phases/`)

## โครงสร้างโปรเจกต์

```text
tccnextgen/
├── frontend/              # Next.js 16 + React 19 + TypeScript (static export -> frontend/out/)
│   ├── app/               # UI 4 แท็บ: Workbench, SRT Editor, Glossary & Excel, Scene Thinking
│   ├── next.config.ts
│   └── package.json
├── backend/               # FastAPI Server + Agentic AI Pipeline + Local SQLite
│   ├── server.py          # REST API + เสิร์ฟหน้าเว็บ static จาก frontend/out/
│   ├── pipeline.py        # Pre-pass Glossary, Scene Thinking, Translator, Guardrail, Selective Critic
│   ├── db.py              # จัดการ Local SQLite (jobs, job_cues, scenes, glossary)
│   ├── excel.py           # นำเข้า/ส่งออกไฟล์ Excel (.xlsx / .csv) สำหรับล็อกชื่อตัวละคร
│   ├── core/              # โมดูลพื้นฐาน (SRT parser, API client, config, metrics)
│   ├── prompts/           # Prompt ต้นฉบับ (translation.txt)
│   └── data/
│       └── studio_app.sqlite
├── input/                 # ไฟล์ .srt ภาษาจีนขาเข้า
├── output/                # ไฟล์ .srt ภาษาไทยขาออก
├── reports/               # รายงานผลการวิจัยและประเมินผล (reports/phases/phase_00–09)
├── .nenv/                 # Python virtualenv และไฟล์ตั้งค่า API (.nenv/.env)
├── start.ps1              # สคริปต์เปิดระบบในคำสั่งเดียว
├── requirements.txt
└── README.md
```

## การตั้งค่า `.nenv/.env`

คัดลอกจาก `.env.example` ไปที่ `.nenv/.env` แล้วระบุค่า API ของ `Qwen3.8-Flash-Next`:

- `OLLAMA_URL` — endpoint (`/api/chat` หรือ `/v1/chat/completions`)
- `OLLAMA_MODEL` — ชื่อโมเดล (`Qwen3.8-Flash-Next`)
- `OLLAMA_API_KEY` — API key (ถ้าต้องใช้)

## วิธีเปิดใช้งาน

```powershell
.\start.ps1
```

จากนั้นเปิดเบราว์เซอร์ไปที่ **`http://127.0.0.1:8000`**

## ฟีเจอร์หลัก

1. **ศูนย์แปลหลัก (Workbench):** เลือก/อัปโหลด `.srt` จาก `input/`, ตั้งค่า `Temperature` / `Concurrency` / `Context`, แสดงเวลาทำงาน, ETA, % ความคืบหน้า, จำนวน Tokens, และแก้คำแปลใน Log ล่าสุดได้ทันที
2. **ดู/แก้ไฟล์ `.SRT`:** เปิดดูและแก้ไขไฟล์จาก `input/` และ `output/` แบบ real-time พร้อมปุ่มบันทึกและดาวน์โหลด
3. **ล็อกชื่อตัวละคร & Excel:** นำเข้า `.xlsx`/`.csv`, ดาวน์โหลด template, กรอกเพิ่มเอง และล็อกคำทับศัพท์ชื่อคน/องค์กร/สถานที่ข้ามตอน
4. **Scene Thinking:** สรุปสถานที่/เหตุการณ์/อารมณ์ของแต่ละฉากเป็นบริบทภายในเท่านั้น (**ไม่ถูกเขียนลงไฟล์ `.srt` ภาษาไทย**)

## ค่าแนะนำที่ผ่านการทดสอบจริง

- `Temperature = 0.2`, `Concurrency = 3`, `Context = 3`
- Rate pacing: `API_MIN_INTERVAL_SEC = 0.45s` แบบ **Sliding Window** พร้อมพักอัตโนมัติ `35s` เมื่อเจอ `HTTP 429`
- ผลประเมินบน Held-out Test (Phase 9, 3,192 คู่): COMET `0.8314`, P95 `2,703 ms` — ดูรายงานเต็มได้ที่ `reports/phases/phase_09/phase9_final_report.md`

## Build Frontend ใหม่ (กรณีแก้ไข UI)

```powershell
cd frontend
npm run typecheck
npm run build
```

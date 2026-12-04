# DramaRAG Phase 1

ส่วนทดลองใหม่ของ DramaRAG ใช้ CLI เดิมและแยกผลไว้ใต้ `research/` ดูคำสั่งติดตั้ง โครงสร้างข้อมูล และวิธีรันต่อใน [คู่มือวิจัย](docs/research.md)

โปรเจกต์ทดลองแปลซับไตเติลจีนเป็นไทย ใช้ Qwen ผ่าน Ollama Native หรือ OpenAI-compatible API และใช้ Thai Gold เฉพาะขั้นประเมินและวิเคราะห์ข้อผิดพลาด

## โครงสร้าง

```text
tccnextgen/
  run_experiment.py       CLI
  core/                   SRT, alignment, split, context, API, checkpoint, evaluation, reporting
  .env.example            ตัวอย่างค่าตั้งต้นสำหรับ .nenv/.env
  configs/                B0–B6, settings, legacy pair manifest
  prompts/                Translation, emotion, adaptive context, judge, error analysis
  dataset/
    chinese/              Optional name-matched Chinese input files
    thai_gold/            Optional name-matched human Gold input files
    aligned/              Timelines, alignment groups, review queue and statistics
    splits/               Split manifests, frozen pilot and separate Gold index
  experiments/B0–B6/      Created as experiments start
  reports/                Source audit, verification and generated reports
  tests/                  Unit tests and mock API smoke test
```

## ติดตั้งบน Windows PowerShell

เปิด PowerShell ในโฟลเดอร์นี้และตรวจ Python ก่อนสร้าง environment

```powershell
python --version
python -m venv .nenv
. ./.nenv/Scripts/Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

เครื่องที่ตรวจสอบมี Python 3.12.10 นอก PATH จึงใช้ executable ที่ติดตั้งจริงในสองคำสั่งแรก จากนั้น activate ตามปกติ

```powershell
$dramaPython = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python312/python.exe'
& $dramaPython --version
& $dramaPython -m venv .nenv
```

ถ้าต้องเลือก CUDA wheel ให้ใช้คำสั่งด้านล่างก่อนติดตั้ง `requirements.txt` เครื่อง RTX 3070 Ti ที่ตรวจสอบใช้ CUDA 13.0 wheel ได้ กรณีติดตั้งแบบ CPU ให้ใช้ index `https://download.pytorch.org/whl/cpu`

```powershell
python -m pip install 'torch==2.12.1' --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
python -m pip install -r requirements.txt
```

PowerShell เครื่องนี้บล็อก `Activate.ps1` จึงเรียก Python ใน `.nenv` โดยตรง ใช้ `& $p -m pip` แทน `python -m pip` ในขั้นติดตั้งได้ด้วย

```powershell
$p = './.nenv/Scripts/python.exe'
& $p -m unittest discover -s tests -v
& $p run_experiment.py environment
```

COMET โหลด `Unbabel/wmt22-comet-da` เมื่อประเมินครั้งแรก `EVAL_DEVICE=auto` เลือก CUDA เมื่อใช้ได้ รองรับ `cuda` และ `cpu` ด้วย ตั้งขนาด batch ที่ `EVAL_BATCH_SIZE` ซึ่งเริ่มที่ 2 ระบบลด batch เมื่อ CUDA OOM และลอง CPU เมื่อ GPU ใช้งานไม่ได้ โมเดลเก็บใต้ `.nenv/model_cache` หรือใช้ `HF_HOME` ที่ระบุไว้ ผลที่ประเมินไม่สำเร็จจะแสดงเป็น `unavailable` พร้อมเหตุผล [PyTorch installation](https://pytorch.org/get-started/locally/) · [Unbabel COMET](https://github.com/Unbabel/COMET)

## เตรียม Dataset

Pilot เดิมที่เตรียมไว้แล้วใช้คู่ `ex0.srt` ตามรายงานเดิม มี 1,948 คู่แบบ 1:1 และสุ่ม Pilot ได้ 200 คู่จาก Validation ด้วย seed 42 มีตอนเดียวจึงแบ่งเป็นช่วงต่อเนื่องตามช่องว่างเวลา ในชุดใหม่ที่มีข้อมูลเพียงพอ ระบบเลือกแยกตามซีรีส์ก่อน แล้วแยกตามตอนเป็นทางเลือกถัดไป

คำสั่งสำหรับสร้างชุดเดิมใหม่ในที่เก็บแยก และคำสั่งสำหรับ Dataset ใหม่ที่ตั้งชื่อไฟล์ตรงกัน

```powershell
& $p run_experiment.py prepare --manifest configs/legacy_gold.json --artifacts-dir ./runs/legacy
& $p run_experiment.py split --artifacts-dir ./runs/legacy --seed 42 --pilot-size 200

& $p run_experiment.py prepare --chinese-dir ./my_chinese --gold-dir ./my_thai_gold --dataset-dir ./dataset_new --artifacts-dir ./runs/new
& $p run_experiment.py split --dataset-dir ./dataset_new --artifacts-dir ./runs/new --seed 42 --pilot-size 200
```

ใช้ `--manifest` เมื่อต้องจับคู่คนละชื่อหรือระบุซีรีส์และตอน ตัวอย่างอยู่ที่ `configs/legacy_gold.json` ค่า `chinese` และ `thai_gold` ที่เป็น path สัมพัทธ์จะอ้างจากโฟลเดอร์ของ manifest ส่วน path CLI อ้างจาก working directory ตรวจรายการที่ไม่มั่นใจใน `alignment_review.jsonl` กลุ่ม 1:N, N:1 และ N:M เก็บ Cue IDs และข้อความรวมไว้ เฉพาะ 1:1 ที่ผ่านเกณฑ์เท่านั้นจะมีสิทธิ์เข้าชุด Pilot

Pilot ถูกตรึงหลัง split และ `--limit` เลือกจากลำดับเดิม หากเปลี่ยน Dataset, seed หรือขนาด Pilot ให้ระบุ `--dataset-dir` ใหม่ ใช้ `--artifacts-dir` ใหม่สำหรับผลของชุดข้อมูลหรือการตั้งค่าคนละชุด Context ดึงจากไทม์ไลน์ภาษาจีนจริงและตัดที่ขอบฉากหรือขอบตอน

`split` ใช้ `PILOT_SIZE=200` และ `RANDOM_SEED=42` จาก environment เมื่อไม่ได้ระบุ `--pilot-size` หรือ `--seed`

## ตั้งค่า Remote Qwen

```powershell
$p = './.nenv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath .nenv/.env)) {
    Copy-Item -LiteralPath .env.example -Destination .nenv/.env
}
notepad .nenv/.env
& $p run_experiment.py test-api
```

ใส่ URL ของ chat endpoint แบบเต็มใน `OLLAMA_URL` ใช้ `/api/chat` สำหรับ Ollama Native หรือ `/v1/chat/completions` สำหรับ OpenAI-compatible แล้วตั้ง `OLLAMA_MODEL` ตาม Model ID บนเซิร์ฟเวอร์ ใส่ `OLLAMA_API_KEY` เมื่อ endpoint ต้องยืนยันตัวตน Backend เดิมกำหนด `qwen3:4b` และ `http://localhost:11434/api/chat` ให้เปลี่ยนเป็น URL จริงของ Remote Server ก่อนรัน B0–B6 และใช้ Model ID เดียวกันทั้งหมด URL ที่กำหนดจะถูกใช้ตรงตามค่าและไม่มีการสลับไปยัง localhost เมื่อการเชื่อมต่อล้มเหลว

CLI โหลด `.nenv/.env` ด้วย python-dotenv และให้ environment variables ที่ตั้งจาก PowerShell มีลำดับก่อน ใช้ `--env-file` เพื่อระบุไฟล์ที่ตำแหน่งอื่น Git เก็บได้เฉพาะ template `.env.example` ส่วนไฟล์ค่าจริงอยู่ใต้ไดเรกทอรีที่ถูก ignore

`test-api` ตรวจ model listing, chat, JSON mode, token usage และลองส่ง temperature กับ seed แยกกัน รายงานอยู่ที่ `reports/api_probe.json` สถานะ `accepted` หมายถึงเซิร์ฟเวอร์รับพารามิเตอร์ การบังคับใช้จริงยังต้องอาศัยข้อมูลจากผู้ดูแลเซิร์ฟเวอร์ หากไม่รองรับ temperature ให้เว้น `TEMPERATURE=` หากไม่รองรับ seed ให้คัดลอก `configs/settings.json` แล้วตั้ง `seed` เป็น `null` เมื่อเปิดใช้ seed ระบบใช้ `RANDOM_SEED` สำหรับ generation ด้วย หากเซิร์ฟเวอร์ไม่รองรับ JSON mode ให้ตั้ง `structured` เป็น `false` ระบบยังตรวจ JSON ที่ได้ ใช้ `--settings` ไฟล์เดียวกันทั้งช่วง probe, smoke และรันจริง

## Smoke และ Full Experiment

เมื่อ `test-api` ผ่าน ให้รัน 5 คู่จาก Pilot และตรวจ `experiments/B0–B6/predictions.jsonl` โดยเทียบ Sample IDs, บริบทของแต่ละ config, emotion evidence และสถานะใน checkpoint

```powershell
& $p run_experiment.py run --experiments B0 B1 B2 B3 B4 B5 B6 --limit 5
```

เมื่อยืนยันผล Smoke แล้ว คำสั่งด้านล่างใช้เพิ่มจนครบ 200 คู่ต่อ config และเก็บผลเดิมที่สำเร็จแล้ว

```powershell
& $p run_experiment.py run --experiments all --limit 200 --resume
& $p run_experiment.py evaluate --experiments all
& $p run_experiment.py analyze --experiments all
& $p run_experiment.py report
```

`evaluate --skip-judge` ใช้เฉพาะการประเมินในเครื่อง `--skip-comet` ข้ามการโหลด COMET คำสั่ง judge และ analyze ส่งทั้งคำแปล AI กับ Gold และบริบทจีน/ไทยไปยัง Remote Qwen โดยไม่ส่งรหัส Experiment

งานที่ใช้ API รองรับ `--request-budget` และ `--token-budget` ต่อคำสั่ง จำนวน request รวม retry ส่วน token ใช้ยอดจาก API เมื่อมี และกันงบโดยประมาณจาก UTF-8 bytes ของข้อความบวกเพดาน output ก่อนเรียก ใช้ `API_CONCURRENCY=1` สำหรับ smoke และปรับตามความจุที่เซิร์ฟเวอร์รองรับ เมื่อหยุดกลางทางให้ใช้ `--resume` กับ `run` และเรียก `evaluate` หรือ `analyze` ซ้ำเพื่อเก็บเฉพาะส่วนที่ค้าง ผลเดิมผูกกับ endpoint, protocol และ Model ID หากเปลี่ยนค่าเหล่านี้ให้ใช้ `--artifacts-dir` ใหม่

## รายงานและข้อจำกัด

- `reports/report_bundle.zip` สร้างจากคำสั่ง `report` มีสรุป CSV/JSON กราฟจากข้อมูลที่มี ผลการวิเคราะห์ รายการตรวจโดยมนุษย์ และ metadata สำหรับทำซ้ำ นำ ZIP นี้ส่งให้ ChatGPT วิเคราะห์ได้ ไฟล์ต้นฉบับ SRT และไฟล์ `.env` อยู่นอก ZIP
- คะแนนคุณภาพเปรียบเทียบบน Sample IDs ที่สำเร็จร่วมกันทั้ง 7 configurations ส่วน Coverage นับผลที่มีข้อความแปล เทียบกับจำนวนที่สั่งรันและขนาด Pilot แยกกัน ค่า Judge ที่เป็น `null` ไม่ถูกนำมาคิดเป็นศูนย์
- BLEU ใช้ Unicode code points หลัง normalize แบบ NFC และตัด whitespace จึงควรเปรียบเทียบเฉพาะกับการตัด token แบบเดียวกัน chrF++ ใช้ SacreBLEU word order 2 และ normalize แบบ NFC เช่นกัน ความยาวซับและ CPS นับ code points ที่ไม่ใช่ whitespace ส่วน character edit distance วัดความต่างจาก Gold
- การจัดอันดับ Pilot ต้องมีคำแปลครบทุกคู่ในทั้ง 7 configs ใช้ COMET หากมีครบ แล้วจึงใช้ chrF++ เมื่อ COMET ไม่พร้อม คะแนน Judge เป็นการประเมินเบื้องต้นสำหรับให้มนุษย์ตรวจต่อ กฎที่สกัดได้มีสถานะ `pending_validation`
- ความเชื่อมั่นจาก B6 เป็นสัญญาณจากโมเดลและเพดาน context tokens เป็นค่าประมาณจาก UTF-8 bytes ของบริบทที่ serialize แล้ว การแบ่งฉากจากตอนเดียวจำกัดการสรุปข้ามตอน และเกณฑ์ temporal alignment ไม่ยืนยันความหมายแทนการตรวจโดยมนุษย์

ผลตรวจการติดตั้ง Dataset และ Smoke อยู่ที่ `reports/verification.md` ที่มาของข้อมูลและรายละเอียดระบบเดิมอยู่ที่ `reports/source_audit.md`

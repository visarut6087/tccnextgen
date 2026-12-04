"use client";

import { FormEvent, useEffect, useState } from "react";

const pages = [
  ["Overview", "ภาพรวม"], ["Dataset", "ชุดข้อมูล"], ["Knowledge", "ฐานความรู้"],
  ["Translation", "แปลซับไตเติล"], ["Experiments", "การทดลอง"],
  ["Optimization", "ปรับการตั้งค่า"], ["Reports", "รายงาน"], ["Feedback", "ตรวจคำแปล"],
] as const;
type Page = typeof pages[number][0];
type Upload = { id: string; name: string; kind: "gold" | "chinese"; cues: number; issues: number };
type Job = { id: string; kind: string; status: string; parameters: Record<string, string | number> };
type Checkpoint = { requested_ids?: string[]; successful_ids?: string[]; failed_ids?: string[] };
type Status = {
  model: string | null; api: string | null; gpu: string | null;
  splits: Record<string, number>; knowledge: Record<string, number>;
  stages: Record<string, {status: string; reason?: string}>;
  baseline: Record<string, Checkpoint>; selection: Record<string, string>;
};
type Metric = { phase: string; experiment_id: string; result_status: string; successful_samples?: number;
  chrf?: number; semantic_accuracy?: number; thai_naturalness?: number; emotion_score?: number;
  context_consistency?: number; average_latency_ms?: number; total_api_calls?: number };
type Results = { metrics: Metric[]; files: string[]; ranker: Record<string, unknown>;
  optimization: Record<string, unknown>[]; rules: Record<string, unknown>[]; rejected_rules: Record<string, unknown>[] };
type Cue = { position: number; cue_id: number; start_time: number; end_time: number; original_text: string;
  prediction?: { prediction_th?: string; termination_reason?: string; retrieved_records?: unknown[];
    emotion_analysis?: unknown; agent_actions?: unknown[] };
  review?: { translation: string; decision: string } };
type Search = { record_id: string; chinese: string; example_th: string; evidence: string };

const stages = ["run-all", "benchmark-embedding-translation", "run-rag", "run-agentic",
  "learn-errors", "optimize", "run-optimized", "final-test", "build-knowledge", "train-ranker"];
const stateNames: Record<string, string> = {
  complete: "เสร็จ", evaluated: "ประเมินแล้ว", partial: "บางส่วน", unavailable: "รอผล",
  running: "กำลังรัน", pausing: "กำลังพัก", paused: "พักแล้ว", cancelled: "ยกเลิกแล้ว",
  cancelling: "กำลังยกเลิก", blocked: "ติดขัด", pending: "รอดำเนินการ",
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch("/api/" + path, init);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : "ดำเนินการไม่สำเร็จ");
  }
  return response.json();
}

const json = (data: unknown, method = "POST") => ({
  method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
});
const fmt = (value?: number) => value == null ? "—" : value.toLocaleString("en", { maximumFractionDigits: 2 });

export default function Studio() {
  const [page, setPage] = useState<Page>("Overview");
  const [status, setStatus] = useState<Status>();
  const [results, setResults] = useState<Results>();
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [episode, setEpisode] = useState("");
  const [configuration, setConfiguration] = useState("B0");
  const [cues, setCues] = useState<Cue[]>([]);
  const [selected, setSelected] = useState(0);
  const [edit, setEdit] = useState("");
  const [hits, setHits] = useState<Search[]>();
  const [alignment, setAlignment] = useState<Record<string, unknown>>();

  async function refresh() {
    const [nextStatus, nextUploads, nextJobs, nextResults] = await Promise.all([
      request<Status>("status"), request<Upload[]>("uploads"), request<Job[]>("jobs"), request<Results>("results"),
    ]);
    setStatus(nextStatus); setUploads(nextUploads); setJobs(nextJobs); setResults(nextResults);
  }

  useEffect(() => {
    refresh().catch((reason: Error) => setError(reason.message));
    const timer = setInterval(() => {
      refresh().catch((reason: Error) => setError(reason.message));
    }, 7000);
    return () => clearInterval(timer);
  }, []);

  const current = cues[selected];
  async function act(action: () => Promise<void>) {
    setBusy(true); setError(""); setNotice("");
    try { await action(); } catch (reason) {
      setError(reason instanceof Error ? reason.message : "ดำเนินการไม่สำเร็จ");
    } finally { setBusy(false); }
  }
  async function inspect(nextEpisode = episode, nextConfiguration = configuration, position = 0) {
    if (!nextEpisode) throw new Error("เลือกไฟล์ภาษาจีน");
    const data = await request<{ cues: Cue[] }>(`episode/${nextEpisode}?configuration=${nextConfiguration}`);
    setCues(data.cues); setSelected(position);
    const item = data.cues[position];
    setEdit(item?.review?.translation ?? item?.prediction?.prediction_th ?? "");
  }
  function choose(index: number) {
    setSelected(index);
    const item = cues[index];
    setEdit(item?.review?.translation ?? item?.prediction?.prediction_th ?? "");
  }
  function submit(event: FormEvent<HTMLFormElement>, handler: (data: FormData) => Promise<void>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    void act(() => handler(data));
  }
  const chinese = uploads.filter((item) => item.kind === "chinese");
  const corpusSize = Object.values(status?.splits ?? {}).reduce((a, b) => a + b, 0);
  const activeJob = jobs.find((job) => job.status === "running");
  return <>
    <header className="top"><a className="skip" href="#work">ข้ามไปยังพื้นที่ทำงาน</a>
      <div className="brand"><span className="mark" aria-hidden="true">文</span>DramaRAG Studio</div>
      <div className="status-line"><i className={status?.api === "ok" ? "online" : ""} />
        {status?.model ?? "รอสถานะโมเดล"}</div></header>
    <div className="shell">
      <nav aria-label="เครื่องมือ">
        {pages.map(([id, label]) => <button key={id} className={page === id ? "nav active" : "nav"}
          aria-current={page === id ? "page" : undefined} onClick={() => setPage(id)}>{label}</button>)}
      </nav>
      <main id="work" data-enter>
        <div className="page-heading"><h1>{page === "Overview" ? "งานวิจัยซับไตเติลจีน–ไทย" : pages.find(([id]) => id === page)?.[1]}</h1>
          <button className="quiet" disabled={busy} onClick={() => void act(refresh)}>อัปเดตสถานะ</button>
        </div>
        <div aria-live="polite">{error && <p role="alert" className="error">{error}</p>}{notice && <p className="notice">{notice}</p>}</div>
        {page === "Overview" && <section className="workspace" aria-label="ภาพรวมการทดลอง">
          <div className="workspace-intro">
            <h2>สถานะโครงการ</h2>
            <button className="primary" onClick={() => setPage("Translation")}>เปิดพื้นที่แปล</button>
          </div>
          {status ? <><dl className="stats">
            <div><dt>คู่ SRT ในชุดวิจัย</dt><dd>{fmt(corpusSize)}</dd></div>
            <div><dt>รายการฐานความรู้</dt><dd>{fmt(status.knowledge.sentence_memory)}</dd></div>
            <div><dt>สถานะ API</dt><dd>{status.api === "ok" ? "เชื่อมต่อได้" : (status.api ?? "รอตรวจสอบ")}</dd></div>
          </dl><div className="table-wrap"><table><thead><tr><th>Baseline</th><th>บันทึกแล้ว</th><th>ร้องขอ</th><th>ล้มเหลว</th></tr></thead>
            <tbody>{Object.entries(status.baseline).map(([id, cp]) => <tr key={id}><th>{id}</th>
              <td>{cp.successful_ids?.length ?? 0}</td><td>{cp.requested_ids?.length ?? 0}</td><td>{cp.failed_ids?.length ?? 0}</td></tr>)}</tbody></table></div>
          <p className="meta">{status.gpu ?? "GPU ยังไม่มีข้อมูล"}{activeJob && " · มีงานแปลหรือทดลองกำลังรัน"}</p>
          </> : <p>กำลังโหลดสถานะโครงการ</p>}
        </section>}
        {page === "Dataset" && <section className="workspace">
          <h2>ตรวจไฟล์ SRT</h2>
          <form className="row" onSubmit={(event) => submit(event, async (data) => {
            await request("uploads", { method: "POST", body: data }); await refresh(); setNotice("เพิ่มไฟล์แล้ว");
          })}>
            <label>ภาษา<select name="kind"><option value="chinese">จีนต้นฉบับ</option><option value="gold">ไทย Gold</option></select></label>
            <label>ไฟล์ SRT<input required name="file" type="file" accept=".srt" /></label>
            <button className="primary" disabled={busy}>เพิ่มไฟล์ SRT</button>
          </form>
          <table><thead><tr><th>ไฟล์</th><th>คิว</th><th>จุดตรวจ</th></tr></thead><tbody>{uploads.map((item) =>
            <tr key={item.id}><th>{item.name}</th><td>{item.cues}</td><td>{item.issues}</td></tr>)}</tbody></table>
          <form className="row" onSubmit={(event) => submit(event, async (data) => {
            setAlignment(await request("alignment?" + new URLSearchParams({chinese: String(data.get("chinese")), gold: String(data.get("gold"))})));
          })}>
            <label>จีน<select name="chinese" required><option value="">เลือกไฟล์</option>{chinese.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
            <label>ไทย Gold<select name="gold" required><option value="">เลือกไฟล์</option>{uploads.filter((item) => item.kind === "gold").map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
            <button disabled={busy}>ตรวจการจับคู่</button>
          </form>
          {alignment && <pre>{JSON.stringify(alignment, null, 2)}</pre>}
        </section>}
        {page === "Knowledge" && <section className="workspace">
          <h2>ค้นตัวอย่างจากฐานความรู้</h2>
          <form className="row" onSubmit={(event) => submit(event, async (data) => {
            setHits(await request("search?" + new URLSearchParams({text: String(data.get("text")), model: String(data.get("model"))})));
          })}>
            <label>ข้อความภาษาจีน<input name="text" required maxLength={500} /></label>
            <label>Embedding<select name="model"><option>E0</option><option>E1</option><option>E2</option></select></label>
            <button className="primary" disabled={busy}>ค้นตัวอย่าง</button>
          </form>
          {hits?.map((item) => <article key={item.record_id}><p lang="zh">{item.chinese}</p><p>{item.example_th}</p><p className="meta">{item.evidence}</p></article>)}
          {hits?.length === 0 && <p>ไม่พบรายการตรงกับคำค้น</p>}
        </section>}
        {(page === "Translation" || page === "Feedback") && <section className="workspace">
          <h2>พื้นที่ตรวจคิวซับไตเติล</h2>
          {page === "Feedback" && <div className="row exports"><a href="/api/feedback/export">ส่งออกคู่ที่อนุมัติแล้ว</a></div>}
          <div className="row">
            <label>ไฟล์ภาษาจีน<select value={episode} onChange={(event) => {setEpisode(event.target.value); setCues([]);}}>
              <option value="">เลือกไฟล์</option>{chinese.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
            </select></label>
            <label>การตั้งค่า<select value={configuration} onChange={(event) => {setConfiguration(event.target.value); setCues([]);}}>
              {[...Array.from({length: 7}, (_, i) => "B"+i), ...(status?.selection.optimization ? ["validated"] : [])].map((id) => <option key={id}>{id}</option>)}
            </select></label>
            <button disabled={busy || !episode} onClick={() => void act(() => inspect())}>เปิดไฟล์</button>
            {page === "Translation" && <button className="primary" disabled={busy || !episode || !!activeJob} onClick={() => void act(async () => {
              await request("translate", json({episode, configuration})); await refresh(); setNotice("เริ่มงานแปลแล้ว");
            })}>แปลทั้งตอน</button>}
          </div>
          {current && <><div className="row cue-nav">
            <button disabled={selected === 0} onClick={() => choose(selected - 1)}>คิวก่อนหน้า</button>
            <span>คิว {current.cue_id} · {selected + 1}/{cues.length}</span>
            <button disabled={selected + 1 === cues.length} onClick={() => choose(selected + 1)}>คิวถัดไป</button>
          </div><div className="editor">
            <div><h3>จีนต้นฉบับ</h3><p className="meta" lang="zh">{cues[selected - 1]?.original_text}</p>
              <p lang="zh">{current.original_text}</p><p className="meta" lang="zh">{cues[selected + 1]?.original_text}</p></div>
            <div><label>ซับไตเติลไทย<textarea value={edit} onChange={(event) => setEdit(event.target.value)} rows={5} /></label>
              <div className="row">{[["approved","อนุมัติคิว"],["rejected","ปฏิเสธคิว"],["draft","บันทึกร่าง"]].map(([decision,label]) =>
                <button key={decision} disabled={busy} onClick={() => void act(async () => {
                  await request(`episode/${episode}/review/${current.position}`, json({translation: edit, decision}, "PUT"));
                  await inspect(episode, configuration, selected); setNotice("บันทึกการตรวจแล้ว");
                })}>{label}</button>)}</div></div>
          </div>
          {current.prediction && <details><summary>อารมณ์ ตัวอย่างอ้างอิง และการตัดสินใจ</summary>
            <pre>{JSON.stringify(current.prediction, null, 2)}</pre></details>}
          <div className="row exports">
            <a href={`/api/episode/${episode}/export?configuration=${configuration}`}>ดาวน์โหลด Thai SRT</a>
            <a href={`/api/episode/${episode}/export?configuration=${configuration}&review_only=true`}>ดาวน์โหลด Review SRT</a>
          </div></>}
        </section>}
        {(page === "Experiments" || page === "Optimization") && <section className="workspace">
          <h2>{page === "Experiments" ? "งานทดลองและ checkpoint" : "ผลการคัดเลือกการตั้งค่า"}</h2>
          <form className="row" onSubmit={(event) => submit(event, async (data) => {
            await request("jobs", json({stage: String(data.get("stage")), max_calls: Number(data.get("calls"))}));
            await refresh(); setNotice("เริ่มงานแล้ว");
          })}>
            <label>ขั้นตอน<select name="stage">{(page === "Optimization" ? ["learn-errors","optimize","run-optimized","train-ranker"] : stages).map((stage) => <option key={stage}>{stage}</option>)}</select></label>
            <label>เพดาน API calls<input name="calls" type="number" min={2} max={250} defaultValue={250} required /></label>
            <button className="primary" disabled={busy || !!activeJob}>เริ่มงาน</button>
          </form>
          <table><thead><tr><th>งาน</th><th>สถานะ</th><th>ควบคุม</th></tr></thead><tbody>
            {jobs.map((job) => <tr key={job.id}><th>{job.parameters.stage ?? job.parameters.configuration}</th>
              <td>{stateNames[job.status] ?? job.status}</td><td><div className="row">{(job.status === "running" ? ["pause","cancel"] :
                ["paused","cancelled","blocked"].includes(job.status) ? ["resume"] : []).map((action) =>
                  <button key={action} disabled={busy} onClick={() => void act(async () => {
                    await request(`jobs/${job.id}/${action}`, {method:"POST"}); await refresh();
                  })}>{{pause:"พัก",cancel:"ยกเลิก",resume:"รันต่อ"}[action]}</button>)}</div></td>
            </tr>)}</tbody></table>
          {page === "Optimization" && <><h3>ผลคัดเลือกและกฎ</h3><pre>{JSON.stringify({selection:status?.selection,
            ranker:results?.ranker, trials:results?.optimization, approved:results?.rules, rejected:results?.rejected_rules}, null, 2)}</pre></>}
        </section>}
        {page === "Reports" && <section className="workspace">
          <h2>ผลเปรียบเทียบการทดลอง</h2>
          <div className="row exports">{results?.files.map((file) => <a key={file} href={"/api/reports/"+file}>{file}</a>)}</div>
          <div className="table-wrap"><table><thead><tr><th>ชุดทดลอง</th><th>สถานะ</th><th>คิว</th><th>chrF++</th><th>ความหมาย</th>
            <th>ภาษาไทย</th><th>อารมณ์</th><th>บริบท</th><th>ms</th><th>Calls</th></tr></thead><tbody>
            {results?.metrics.map((item) => <tr key={item.phase + item.experiment_id}><th>{item.experiment_id}</th>
              <td>{stateNames[item.result_status] ?? item.result_status}</td>
              {[item.successful_samples,item.chrf,item.semantic_accuracy,item.thai_naturalness,item.emotion_score,
                item.context_consistency,item.average_latency_ms,item.total_api_calls].map((n,i) => <td key={i}>{fmt(n)}</td>)}</tr>)}
          </tbody></table></div>
        </section>}
      </main>
    </div>
  </>;
}

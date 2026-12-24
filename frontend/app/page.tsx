"use client";

import React, { useCallback, useEffect, useState } from "react";

type Tab = "workbench" | "srt" | "glossary" | "scenes";

interface ConfigInfo {
  model: string;
  endpoint: string;
  api_key_set: boolean;
  env_file: string;
  db_path: string;
  active_job_id: string | null;
  defaults: { temperature: number; concurrency: number; context_window: number; scene_gap_ms: number };
}

interface SrtFileInfo { name: string; size: number; cues: number; modified: number; }
interface JobInfo {
  id: string; series: string; input_file: string; output_file: string;
  status: string; stage: string; percent: number;
  parameters: Record<string, any>;
  total_cues: number; completed_cues: number; flagged_cues: number; critic_calls: number;
  prompt_tokens: number; comp_tokens: number;
  elapsed_sec: number; eta_sec: number | null; last_error: string | null; updated_at: string;
}
interface LogCue {
  position: number; cue_id: number; start_ms: number; end_ms: number; scene_index: number;
  source_zh: string; draft_th: string; final_th: string; status: string;
  flags: string[]; glossary_hit: { zh: string; th: string }[];
  critic_used: number; latency_ms: number; user_edited: number; updated_at: string;
}
interface GlossaryRow {
  id: number; series: string; zh: string; th: string;
  entity_type: string; policy: string; notes: string; source: string; locked: number;
}
interface SceneRow {
  scene_index: number; start_pos: number; end_pos: number;
  start_ms: number; end_ms: number; location: string; event: string; emotion: string;
}

function fmtSec(sec: number | null | undefined): string {
  if (sec == null || !isFinite(sec) || sec < 0) return "--:--";
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h > 0 ? `${h}h ${String(m).padStart(2, "0")}m ${String(r).padStart(2, "0")}s` : `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function fmtMs(ms: number): string {
  const s = Math.floor(Math.max(0, ms) / 1000);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

const STATUS_LABEL: Record<string, { text: string; cls: string }> = {
  idle: { text: "รอเริ่ม", cls: "" },
  prepass: { text: "กำลังสกัดบริบท/Glossary", cls: "blue" },
  running: { text: "กำลังแปล", cls: "blue" },
  paused: { text: "หยุดชั่วคราว", cls: "warn" },
  complete: { text: "เสร็จสมบูรณ์", cls: "ok" },
  error: { text: "เกิดข้อผิดพลาด", cls: "err" },
  cancelled: { text: "ยกเลิกแล้ว", cls: "warn" },
};

export default function Page() {
  const [tab, setTab] = useState<Tab>("workbench");
  const [toast, setToast] = useState<string | null>(null);
  const [config, setConfig] = useState<ConfigInfo | null>(null);
  const [files, setFiles] = useState<{ input: SrtFileInfo[]; output: SrtFileInfo[] }>({ input: [], output: [] });
  const [jobs, setJobs] = useState<JobInfo[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [jobDetail, setJobDetail] = useState<{ job: JobInfo; latest_logs: LogCue[] } | null>(null);
  const [scenes, setScenes] = useState<SceneRow[]>([]);
  const [editingCue, setEditingCue] = useState<Record<number, string>>({});

  // Job form
  const [series, setSeries] = useState("default");
  const [inputFile, setInputFile] = useState("");
  const [outputFile, setOutputFile] = useState("");
  const [temp, setTemp] = useState(0.2);
  const [concurrency, setConcurrency] = useState(3);
  const [ctxWin, setCtxWin] = useState(3);
  const [enablePrepass, setEnablePrepass] = useState(true);
  const [enableScene, setEnableScene] = useState(true);
  const [enableCritic, setEnableCritic] = useState(true);

  // Glossary state
  const [glossary, setGlossary] = useState<GlossaryRow[]>([]);
  const [gFilter, setGFilter] = useState("");
  const [gForm, setGForm] = useState({ zh: "", th: "", entity_type: "character", policy: "transliterate", notes: "", locked: true });
  const [editingGId, setEditingGId] = useState<number | null>(null);
  const [gEdit, setGEdit] = useState({ zh: "", th: "", entity_type: "character", policy: "transliterate", notes: "", locked: true });

  // SRT Editor state
  const [srtFolder, setSrtFolder] = useState<"input" | "output">("output");
  const [srtName, setSrtName] = useState("");
  const [srtRaw, setSrtRaw] = useState("");
  const [srtDirty, setSrtDirty] = useState(false);

  const notify = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 3200);
  };

  const loadBase = useCallback(async () => {
    const [cfgRes, fRes, jRes] = await Promise.all([
      fetch("/api/config"), fetch("/api/files"), fetch("/api/jobs"),
    ]);
    if (cfgRes.ok) setConfig(await cfgRes.json());
    if (fRes.ok) {
      const f = await fRes.json();
      setFiles(f);
      setInputFile((prev) => prev || f.input[0]?.name || "");
    }
    if (jRes.ok) {
      const list: JobInfo[] = await jRes.json();
      setJobs(list);
      setSelectedJobId((prev) => prev || list[0]?.id || null);
    }
  }, []);

  const loadGlossary = useCallback(async () => {
    const res = await fetch(`/api/glossary?series=${encodeURIComponent(series)}`);
    if (res.ok) setGlossary(await res.json());
  }, [series]);

  const loadJobDetail = useCallback(async (id: string) => {
    const [dRes, sRes] = await Promise.all([
      fetch(`/api/jobs/${id}?limit=50`),
      fetch(`/api/jobs/${id}/scenes`),
    ]);
    if (dRes.ok) setJobDetail(await dRes.json());
    if (sRes.ok) setScenes(await sRes.json());
  }, []);

  useEffect(() => { loadBase(); loadGlossary(); }, [loadBase, loadGlossary]);
  useEffect(() => { if (selectedJobId) loadJobDetail(selectedJobId); }, [selectedJobId, loadJobDetail]);

  // Poll live status every 2.5s when a job is running/prepass
  useEffect(() => {
    const st = jobDetail?.job.status || jobs.find((j) => j.id === selectedJobId)?.status;
    if (!selectedJobId || !["prepass", "running", "idle"].includes(st || "")) return;
    const t = setInterval(() => {
      loadJobDetail(selectedJobId);
      fetch("/api/jobs").then((r) => { if (r.ok) r.json().then(setJobs); });
    }, 2500);
    return () => clearInterval(t);
  }, [selectedJobId, jobDetail?.job.status, jobs, loadJobDetail]);

  const startJob = async () => {
    if (!inputFile) return notify("กรุณาเลือกไฟล์ .srt ขาเข้า");
    const res = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        input_file: inputFile,
        output_file: outputFile.trim() || undefined,
        series: series.trim() || "default",
        temperature: temp,
        concurrency,
        context_window: ctxWin,
        enable_prepass_glossary: enablePrepass,
        enable_scene_summary: enableScene,
        enable_selective_critic: enableCritic,
      }),
    });
    const data = await res.json();
    if (!res.ok) return notify(data.detail || "เริ่มงานไม่สำเร็จ");
    setSelectedJobId(data.id);
    notify(`เริ่มงาน ${data.id} → output/${data.output_file}`);
    loadBase();
    loadJobDetail(data.id);
  };

  const controlJob = async (action: "pause" | "cancel" | "resume") => {
    if (!selectedJobId) return;
    const res = await fetch(`/api/jobs/${selectedJobId}/${action}`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) return notify(data.detail || "ดำเนินการไม่สำเร็จ");
    notify(`ส่งคำสั่ง ${action} แล้ว`);
    loadBase();
    loadJobDetail(selectedJobId);
  };

  const saveInlineCue = async (pos: number) => {
    if (!selectedJobId) return;
    const val = editingCue[pos];
    if (val == null) return;
    const res = await fetch(`/api/jobs/${selectedJobId}/cues/${pos}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ final_th: val }),
    });
    if (!res.ok) return notify("บันทึกไม่สำเร็จ");
    const next = { ...editingCue };
    delete next[pos];
    setEditingCue(next);
    notify(`บันทึก Cue #${pos} และอัปเดตไฟล์ .srt แล้ว`);
    loadJobDetail(selectedJobId);
  };

  const uploadSrt = async (file: File, folder: "input" | "output") => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("folder", folder);
    const res = await fetch("/api/files/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) return notify(data.detail || "อัปโหลดไม่สำเร็จ");
    notify(`อัปโหลด ${data.name} (${data.cues} cues) เรียบร้อย`);
    await loadBase();
    if (folder === "input") setInputFile(data.name);
  };

  const openSrt = async (folder: "input" | "output", name: string) => {
    const res = await fetch(`/api/files/${folder}/${encodeURIComponent(name)}`);
    if (!res.ok) return notify("เปิดไฟล์ไม่สำเร็จ");
    const data = await res.json();
    setSrtFolder(folder);
    setSrtName(name);
    setSrtRaw(data.content);
    setSrtDirty(false);
  };

  const saveSrt = async () => {
    if (!srtName) return;
    const res = await fetch("/api/files/save", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder: srtFolder, name: srtName, content: srtRaw }),
    });
    if (!res.ok) return notify("บันทึกไฟล์ไม่สำเร็จ");
    setSrtDirty(false);
    notify(`บันทึก ${srtFolder}/${srtName} เรียบร้อย`);
    loadBase();
  };

  const addGlossary = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!gForm.zh.trim() || !gForm.th.trim()) return notify("กรอกคำจีนและคำไทยให้ครบ");
    const res = await fetch("/api/glossary", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...gForm, series: series.trim() || "default" }),
    });
    if (!res.ok) return notify("เพิ่ม Glossary ไม่สำเร็จ");
    setGForm({ ...gForm, zh: "", th: "", notes: "" });
    notify("บันทึกคำศัพท์เรียบร้อย");
    loadGlossary();
  };

  const importExcel = async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("series", series.trim() || "default");
    const res = await fetch("/api/glossary/import", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) return notify(data.detail || "นำเข้า Excel ไม่สำเร็จ");
    notify(`นำเข้าสำเร็จ: เพิ่ม ${data.inserted}, อัปเดต ${data.updated} รายการ`);
    loadGlossary();
  };

  const startEditGlossary = (g: GlossaryRow) => {
    setEditingGId(g.id);
    setGEdit({
      zh: g.zh,
      th: g.th,
      entity_type: g.entity_type,
      policy: g.policy,
      notes: g.notes || "",
      locked: Boolean(g.locked),
    });
  };

  const saveEditGlossary = async (id: number) => {
    if (!gEdit.zh.trim() || !gEdit.th.trim()) return notify("กรอกคำจีนและคำไทยให้ครบ");
    const res = await fetch(`/api/glossary/${id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...gEdit, series: series.trim() || "default" }),
    });
    const data = await res.json();
    if (!res.ok) return notify(data.detail || "แก้ไขไม่สำเร็จ");
    setEditingGId(null);
    notify("บันทึกการแก้ไข Glossary เรียบร้อย");
    loadGlossary();
  };

  const toggleLock = async (id: number) => {
    await fetch(`/api/glossary/${id}/toggle-lock`, { method: "POST" });
    loadGlossary();
  };

  const deleteGlossary = async (id: number) => {
    await fetch(`/api/glossary/${id}`, { method: "DELETE" });
    loadGlossary();
  };

  const activeJob = jobDetail?.job || null;
  const filteredGlossary = glossary.filter(
    (g) => !gFilter || g.zh.includes(gFilter) || g.th.includes(gFilter) || g.notes.includes(gFilter)
  );

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="logo">DR</div>
          <div>
            <h1>DramaRAG Agentic Studio</h1>
            <p>ระบบแปลซับละครจีน → ไทย (ฐาน E0/P4-A4 · Pre-pass Glossary · Internal Scene Thinking)</p>
          </div>
        </div>
        <div className="chips">
          <span className="chip ok">Model: {config?.model || "loading..."}</span>
          <span className={`chip ${config?.api_key_set ? "ok" : "warn"}`}>
            API Key: {config?.api_key_set ? "loaded (.nenv)" : "none"}
          </span>
          <span className="chip">Glossary: {glossary.filter((g) => g.locked).length} locked</span>
          <span className="chip">DB: local SQLite</span>
        </div>
      </header>

      <nav className="tabs">
        <button className={`tab ${tab === "workbench" ? "active" : ""}`} onClick={() => setTab("workbench")}>
          ⚡ ศูนย์แปลหลัก (Workbench)
        </button>
        <button className={`tab ${tab === "srt" ? "active" : ""}`} onClick={() => setTab("srt")}>
          📝 ดู/แก้ไฟล์ .SRT (input / output)
        </button>
        <button className={`tab ${tab === "glossary" ? "active" : ""}`} onClick={() => setTab("glossary")}>
          🔒 ล็อกชื่อตัวละคร & Excel ({glossary.length})
        </button>
        <button className={`tab ${tab === "scenes" ? "active" : ""}`} onClick={() => setTab("scenes")}>
          🧠 Scene Thinking ({scenes.length})
        </button>
      </nav>

      {/* ==================== TAB 1: WORKBENCH ==================== */}
      {tab === "workbench" && (
        <div className="grid-2">
          <div>
            <div className="card">
              <div className="card-title">
                <span>ตั้งค่างานแปลใหม่</span>
                <label className="btn btn-sm" style={{ cursor: "pointer" }}>
                  + อัปโหลด .srt
                  <input
                    type="file"
                    accept=".srt"
                    hidden
                    onChange={(e) => e.target.files?.[0] && uploadSrt(e.target.files[0], "input")}
                  />
                </label>
              </div>
              <div className="field">
                <label>ชุดซีรีส์ / Glossary Group</label>
                <input type="text" value={series} onChange={(e) => setSeries(e.target.value)} placeholder="default" />
              </div>
              <div className="field">
                <label>ไฟล์จีนขาเข้า (input/)</label>
                <select
                  value={inputFile}
                  onChange={(e) => {
                    setInputFile(e.target.value);
                    if (e.target.value) setOutputFile(e.target.value.replace(/\.srt$/i, "_th.srt"));
                  }}
                >
                  <option value="">-- เลือกไฟล์ --</option>
                  {files.input.map((f) => (
                    <option key={f.name} value={f.name}>
                      {f.name} ({f.cues.toLocaleString()} cues)
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>ชื่อไฟล์ไทยขาออก (output/)</label>
                <input
                  type="text"
                  value={outputFile}
                  onChange={(e) => setOutputFile(e.target.value)}
                  placeholder="ชื่ออัตโนมัติ _th.srt"
                />
              </div>
              <div className="row">
                <div className="field">
                  <label>Temperature</label>
                  <input type="number" step="0.05" min="0" max="1.5" value={temp} onChange={(e) => setTemp(parseFloat(e.target.value) || 0)} />
                </div>
                <div className="field">
                  <label>Concurrency</label>
                  <input type="number" min="1" max="4" value={concurrency} onChange={(e) => setConcurrency(parseInt(e.target.value) || 1)} />
                </div>
                <div className="field">
                  <label>Context</label>
                  <input type="number" min="0" max="8" value={ctxWin} onChange={(e) => setCtxWin(parseInt(e.target.value) || 3)} />
                </div>
              </div>
              <label className="check">
                <input type="checkbox" checked={enablePrepass} onChange={(e) => setEnablePrepass(e.target.checked)} />
                Pre-pass Glossary (สกัดชื่อคน/องค์กร/สถานที่ ไม่ทับที่ล็อกไว้)
              </label>
              <label className="check">
                <input type="checkbox" checked={enableScene} onChange={(e) => setEnableScene(e.target.checked)} />
                Scene & Event Summarizer (thinking เท่านั้น ไม่ลงไฟล์ .srt)
              </label>
              <label className="check">
                <input type="checkbox" checked={enableCritic} onChange={(e) => setEnableCritic(e.target.checked)} />
                Selective Critic (เรียกแก้เฉพาะบรรทัดที่มีตัวจีน/ชื่อไม่ตรง)
              </label>
              <button className="btn btn-primary" style={{ width: "100%", marginTop: 8 }} onClick={startJob}>
                ▶ เริ่มแปลด้วย Qwen3.8-Flash-Next
              </button>
            </div>

            <div className="card">
              <div className="card-title">ประวัติงานล่าสุด ({jobs.length})</div>
              {jobs.length === 0 && <div className="empty">ยังไม่มีงานแปล</div>}
              {jobs.map((j) => {
                const st = STATUS_LABEL[j.status] || { text: j.status, cls: "" };
                return (
                  <div
                    key={j.id}
                    className={`job-pill ${selectedJobId === j.id ? "sel" : ""}`}
                    onClick={() => setSelectedJobId(j.id)}
                  >
                    <div>
                      <div style={{ fontWeight: 600, fontSize: 12.5 }}>{j.input_file}</div>
                      <div className="muted mono">{j.id} · {j.completed_cues}/{j.total_cues} ({j.percent}%)</div>
                    </div>
                    <span className={`badge ${st.cls}`}>{st.text}</span>
                  </div>
                );
              })}
            </div>
          </div>

          <div>
            {!activeJob ? (
              <div className="card empty">เลือกไฟล์ทางซ้ายและกด “เริ่มแปล” หรือเลือกงานจากประวัติเพื่อดูสถานะสด</div>
            ) : (
              <>
                <div className="card">
                  <div className="card-title">
                    <div>
                      <span>งาน {activeJob.id}</span>
                      <span className="muted" style={{ marginLeft: 8 }}>
                        {activeJob.input_file} → output/{activeJob.output_file}
                      </span>
                    </div>
                    <div className="row-wrap">
                      <span className={`badge ${(STATUS_LABEL[activeJob.status] || {}).cls}`}>
                        {(STATUS_LABEL[activeJob.status] || { text: activeJob.status }).text} · {activeJob.stage}
                      </span>
                      {["prepass", "running"].includes(activeJob.status) && (
                        <>
                          <button className="btn btn-sm" onClick={() => controlJob("pause")}>⏸ พัก</button>
                          <button className="btn btn-sm btn-danger" onClick={() => controlJob("cancel")}>■ หยุด</button>
                        </>
                      )}
                      {["paused", "error", "cancelled"].includes(activeJob.status) && (
                        <button className="btn btn-sm btn-ok" onClick={() => controlJob("resume")}>▶ ทำต่อ</button>
                      )}
                      <a className="btn btn-sm" href={`/api/jobs/${activeJob.id}/export`}>⬇ โหลด .SRT</a>
                    </div>
                  </div>

                  <div className="progress-wrap">
                    <div className="progress-bar" style={{ width: `${Math.min(100, activeJob.percent)}%` }} />
                  </div>
                  <div className="muted" style={{ display: "flex", justifyContent: "space-between", marginBottom: 14 }}>
                    <span>ความคืบหน้า: {activeJob.completed_cues.toLocaleString()} / {activeJob.total_cues.toLocaleString()} cues ({activeJob.percent}%)</span>
                    <span>Critic: {activeJob.critic_calls} · Flagged: {activeJob.flagged_cues} · Tokens: {(activeJob.prompt_tokens + activeJob.comp_tokens).toLocaleString()}</span>
                  </div>

                  <div className="kpi-grid">
                    <div className="kpi"><div className="label">เสร็จแล้ว</div><div className="val">{activeJob.percent}%</div></div>
                    <div className="kpi"><div className="label">เวลาทำงาน</div><div className="val">{fmtSec(activeJob.elapsed_sec)}</div></div>
                    <div className="kpi"><div className="label">เวลาประมาณการ (ETA)</div><div className="val">{fmtSec(activeJob.eta_sec)}</div></div>
                    <div className="kpi"><div className="label">Prompt / Output</div><div className="val" style={{ fontSize: 13 }}>{activeJob.prompt_tokens.toLocaleString()} / {activeJob.comp_tokens.toLocaleString()}</div></div>
                    <div className="kpi"><div className="label">Parameters</div><div className="val" style={{ fontSize: 12 }}>T={activeJob.parameters.temperature} C={activeJob.parameters.concurrency} W={activeJob.parameters.context_window}</div></div>
                  </div>
                  {activeJob.last_error && (
                    <div className="badge err" style={{ padding: "6px 10px", borderRadius: 8 }}>{activeJob.last_error}</div>
                  )}
                </div>

                <div className="card">
                  <div className="card-title">
                    <span>Log ล่าสุดที่แปลแล้ว (แก้คำแปลและกดบันทึกได้ทันที)</span>
                    <button className="btn btn-sm" onClick={() => loadJobDetail(activeJob.id)}>↻ รีเฟรช</button>
                  </div>
                  <div className="table-wrap" style={{ maxHeight: 540, overflowY: "auto" }}>
                    <table>
                      <thead>
                        <tr>
                          <th style={{ width: 70 }}>Cue</th>
                          <th style={{ width: "30%" }}>จีน (Source)</th>
                          <th>ไทย (แก้ไขได้ทันที)</th>
                          <th style={{ width: 130 }}>สถานะ / QC</th>
                          <th style={{ width: 78 }}></th>
                        </tr>
                      </thead>
                      <tbody>
                        {(jobDetail?.latest_logs || []).length === 0 && (
                          <tr><td colSpan={5} className="empty">ยังไม่มีผลแปลล่าสุด</td></tr>
                        )}
                        {(jobDetail?.latest_logs || []).map((c) => {
                          const val = editingCue[c.position] ?? c.final_th;
                          const changed = editingCue[c.position] !== undefined && editingCue[c.position] !== c.final_th;
                          return (
                            <tr key={c.position}>
                              <td className="mono">
                                #{c.cue_id}
                                <div className="muted">{fmtMs(c.start_ms)}</div>
                                <div className="muted">{Math.round(c.latency_ms)} ms</div>
                              </td>
                              <td>
                                <div>{c.source_zh}</div>
                                {c.glossary_hit.length > 0 && (
                                  <div style={{ marginTop: 4 }}>
                                    {c.glossary_hit.map((h) => (
                                      <span key={h.zh} className="badge blue">{h.zh}→{h.th}</span>
                                    ))}
                                  </div>
                                )}
                              </td>
                              <td>
                                <textarea
                                  rows={2}
                                  value={val}
                                  onChange={(e) => setEditingCue({ ...editingCue, [c.position]: e.target.value })}
                                />
                              </td>
                              <td>
                                {c.user_edited ? <span className="badge ok">แก้โดยผู้ใช้</span> : null}
                                {c.critic_used ? <span className="badge blue">Critic</span> : null}
                                {c.flags.length === 0 ? (
                                  <span className="badge ok">ผ่าน</span>
                                ) : (
                                  c.flags.map((f, i) => <span key={i} className="badge warn">{f}</span>)
                                )}
                              </td>
                              <td>
                                <button
                                  className={`btn btn-sm ${changed ? "btn-primary" : ""}`}
                                  disabled={!changed}
                                  onClick={() => saveInlineCue(c.position)}
                                >
                                  บันทึก
                                </button>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* ==================== TAB 2: SRT EDITOR ==================== */}
      {tab === "srt" && (
        <div className="grid-2">
          <div className="card">
            <div className="card-title">
              <span>ไฟล์ .SRT ทั้งหมด</span>
              <button className="btn btn-sm" onClick={loadBase}>↻</button>
            </div>
            <div className="muted" style={{ marginBottom: 6, fontWeight: 600 }}>INPUT/ (ภาษาจีน)</div>
            {files.input.map((f) => (
              <div
                key={`in-${f.name}`}
                className={`file-item ${srtFolder === "input" && srtName === f.name ? "sel" : ""}`}
                onClick={() => openSrt("input", f.name)}
              >
                <span>{f.name}</span>
                <span className="muted mono">{f.cues}</span>
              </div>
            ))}
            <div className="muted" style={{ margin: "14px 0 6px", fontWeight: 600 }}>OUTPUT/ (ภาษาไทย)</div>
            {files.output.map((f) => (
              <div
                key={`out-${f.name}`}
                className={`file-item ${srtFolder === "output" && srtName === f.name ? "sel" : ""}`}
                onClick={() => openSrt("output", f.name)}
              >
                <span>{f.name}</span>
                <span className="muted mono">{f.cues}</span>
              </div>
            ))}
          </div>

          <div className="card">
            <div className="card-title">
              <span>{srtName ? `${srtFolder}/${srtName}` : "เลือกไฟล์ทางซ้ายเพื่อดูและแก้ไขแบบ Real-time"}</span>
              {srtName && (
                <div className="row-wrap">
                  <button className="btn btn-sm btn-primary" disabled={!srtDirty} onClick={saveSrt}>💾 บันทึกไฟล์</button>
                  <a className="btn btn-sm" href={`/api/files/${srtFolder}/${encodeURIComponent(srtName)}/download`}>⬇ ดาวน์โหลด</a>
                </div>
              )}
            </div>
            {!srtName ? (
              <div className="empty">เลือกไฟล์ .srt จาก input/ หรือ output/ ทางซ้าย</div>
            ) : (
              <textarea
                className="mono"
                rows={28}
                value={srtRaw}
                onChange={(e) => { setSrtRaw(e.target.value); setSrtDirty(true); }}
              />
            )}
          </div>
        </div>
      )}

      {/* ==================== TAB 3: GLOSSARY & EXCEL ==================== */}
      {tab === "glossary" && (
        <div className="grid-2">
          <div>
            <div className="card">
              <div className="card-title">นำเข้าจาก Excel (.xlsx / .csv)</div>
              <p className="muted" style={{ marginBottom: 12 }}>
                ระบบรองรับคอลัมน์: <span className="mono">zh, th, entity_type, policy, notes, locked</span> (รองรับหัวตารางภาษาไทย)
              </p>
              <div className="row-wrap">
                <label className="btn btn-primary" style={{ cursor: "pointer" }}>
                  📤 อัปโหลด Excel / CSV
                  <input
                    type="file"
                    accept=".xlsx,.xlsm,.csv"
                    hidden
                    onChange={(e) => e.target.files?.[0] && importExcel(e.target.files[0])}
                  />
                </label>
                <a className="btn" href={`/api/glossary/template?series=${encodeURIComponent(series)}`}>
                  ⬇ โหลดไฟล์ตัวอย่าง .xlsx
                </a>
              </div>
            </div>

            <div className="card">
              <div className="card-title">เพิ่ม / ล็อกชื่อด้วยตัวเอง</div>
              <form onSubmit={addGlossary}>
                <div className="field">
                  <label>คำจีนต้นฉบับ (zh)</label>
                  <input type="text" value={gForm.zh} onChange={(e) => setGForm({ ...gForm, zh: e.target.value })} placeholder="เช่น 顾总 หรือ 天盛集团" />
                </div>
                <div className="field">
                  <label>คำทับศัพท์ / คำแปลไทย (th)</label>
                  <input type="text" value={gForm.th} onChange={(e) => setGForm({ ...gForm, th: e.target.value })} placeholder="เช่น ประธานกู้ หรือ เทียนเซิ่งกรุ๊ป" />
                </div>
                <div className="row">
                  <div className="field">
                    <label>ประเภท</label>
                    <select value={gForm.entity_type} onChange={(e) => setGForm({ ...gForm, entity_type: e.target.value })}>
                      <option value="character">ตัวละคร (character)</option>
                      <option value="organization">องค์กร/บริษัท (organization)</option>
                      <option value="location">สถานที่ (location)</option>
                      <option value="term">ศัพท์เฉพาะ (term)</option>
                    </select>
                  </div>
                  <div className="field">
                    <label>นโยบาย</label>
                    <select value={gForm.policy} onChange={(e) => setGForm({ ...gForm, policy: e.target.value })}>
                      <option value="transliterate">ทับศัพท์ (transliterate)</option>
                      <option value="translate">แปลความหมาย (translate)</option>
                      <option value="keep">คงเดิม (keep)</option>
                    </select>
                  </div>
                </div>
                <div className="field">
                  <label>หมายเหตุ / ความสัมพันธ์</label>
                  <input type="text" value={gForm.notes} onChange={(e) => setGForm({ ...gForm, notes: e.target.value })} placeholder="เช่น พระเอก เรียกแทนตัวเองว่าผม" />
                </div>
                <label className="check">
                  <input type="checkbox" checked={gForm.locked} onChange={(e) => setGForm({ ...gForm, locked: e.target.checked })} />
                  ล็อกคำนี้ (AI จะไม่เปลี่ยนทับในรอบ Pre-pass)
                </label>
                <button className="btn btn-primary" style={{ width: "100%", marginTop: 6 }} type="submit">
                  + บันทึกลงฐานข้อมูล Local SQLite
                </button>
              </form>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>รายการ Glossary (Series: {series}) — {filteredGlossary.length} คำ</span>
              <input
                type="text"
                style={{ width: 220 }}
                placeholder="ค้นหาคำจีน/ไทย..."
                value={gFilter}
                onChange={(e) => setGFilter(e.target.value)}
              />
            </div>
            <div className="table-wrap" style={{ maxHeight: 560, overflowY: "auto" }}>
              <table>
                <thead>
                  <tr>
                    <th>จีน</th>
                    <th>ไทย</th>
                    <th>ประเภท</th>
                    <th>ที่มา</th>
                    <th>สถานะ</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {filteredGlossary.length === 0 && (
                    <tr><td colSpan={6} className="empty">ยังไม่มีข้อมูล Glossary — นำเข้าจาก Excel หรือกรอกเพิ่มทางซ้าย</td></tr>
                  )}
                  {filteredGlossary.map((g) => {
                    const isEditing = editingGId === g.id;
                    if (isEditing) {
                      return (
                        <tr key={g.id}>
                          <td>
                            <input
                              type="text"
                              value={gEdit.zh}
                              onChange={(e) => setGEdit({ ...gEdit, zh: e.target.value })}
                              style={{ minWidth: 90 }}
                            />
                          </td>
                          <td>
                            <input
                              type="text"
                              value={gEdit.th}
                              onChange={(e) => setGEdit({ ...gEdit, th: e.target.value })}
                              placeholder="คำไทย / ทับศัพท์"
                              style={{ marginBottom: 4 }}
                            />
                            <input
                              type="text"
                              value={gEdit.notes}
                              onChange={(e) => setGEdit({ ...gEdit, notes: e.target.value })}
                              placeholder="หมายเหตุ / ความสัมพันธ์"
                            />
                          </td>
                          <td>
                            <select
                              value={gEdit.entity_type}
                              onChange={(e) => setGEdit({ ...gEdit, entity_type: e.target.value })}
                              style={{ marginBottom: 4 }}
                            >
                              <option value="character">character</option>
                              <option value="organization">organization</option>
                              <option value="location">location</option>
                              <option value="term">term</option>
                            </select>
                            <select
                              value={gEdit.policy}
                              onChange={(e) => setGEdit({ ...gEdit, policy: e.target.value })}
                            >
                              <option value="transliterate">transliterate</option>
                              <option value="translate">translate</option>
                              <option value="keep">keep</option>
                            </select>
                          </td>
                          <td className="mono muted">{g.source}</td>
                          <td>
                            <label className="check" style={{ marginBottom: 0 }}>
                              <input
                                type="checkbox"
                                checked={gEdit.locked}
                                onChange={(e) => setGEdit({ ...gEdit, locked: e.target.checked })}
                              />
                              ล็อก
                            </label>
                          </td>
                          <td>
                            <div className="row-wrap" style={{ gap: 4 }}>
                              <button className="btn btn-sm btn-primary" onClick={() => saveEditGlossary(g.id)}>บันทึก</button>
                              <button className="btn btn-sm" onClick={() => setEditingGId(null)}>ยกเลิก</button>
                            </div>
                          </td>
                        </tr>
                      );
                    }
                    return (
                      <tr key={g.id}>
                        <td style={{ fontWeight: 600 }}>{g.zh}</td>
                        <td>
                          <div>{g.th}</div>
                          {g.notes && <div className="muted">{g.notes}</div>}
                        </td>
                        <td>
                          <span className="badge blue">{g.entity_type}</span>
                          <div className="muted mono" style={{ fontSize: 10.5 }}>{g.policy}</div>
                        </td>
                        <td className="mono muted">{g.source}</td>
                        <td>
                          <button className={`btn btn-sm ${g.locked ? "btn-ok" : ""}`} onClick={() => toggleLock(g.id)}>
                            {g.locked ? "🔒 ล็อก" : "🔓 ปลด"}
                          </button>
                        </td>
                        <td>
                          <div className="row-wrap" style={{ gap: 4 }}>
                            <button className="btn btn-sm" onClick={() => startEditGlossary(g)}>แก้ไข</button>
                            <button className="btn btn-sm btn-danger" onClick={() => deleteGlossary(g.id)}>ลบ</button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ==================== TAB 4: SCENES & THINKING ==================== */}
      {tab === "scenes" && (
        <div className="card">
          <div className="card-title">
            <span>Internal Scene & Event Summaries (Thinking Context เท่านั้น)</span>
            <span className="badge ok">ไม่ถูกเขียนลงไฟล์ .SRT</span>
          </div>
          {scenes.length === 0 ? (
            <div className="empty">เลือกงานที่มีการรัน Scene Summarizer ในหน้า Workbench เพื่อดูสรุปฉาก</div>
          ) : (
            scenes.map((s) => (
              <div key={s.scene_index} className="scene-card">
                <div className="row-wrap" style={{ marginBottom: 6, justifyContent: "space-between" }}>
                  <strong>ฉากที่ {s.scene_index + 1}</strong>
                  <span className="mono muted">{fmtMs(s.start_ms)} – {fmtMs(s.end_ms)} (Cue #{s.start_pos}–#{s.end_pos})</span>
                </div>
                <div><span className="muted">สถานที่:</span> {s.location || "-"}</div>
                <div><span className="muted">เหตุการณ์:</span> {s.event || "-"}</div>
                <div><span className="muted">อารมณ์/น้ำเสียง:</span> {s.emotion || "-"}</div>
              </div>
            ))
          )}
        </div>
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}

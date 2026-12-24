# DramaRAG phase reporting

Apply this policy to every phase report, including resume reports.

- Report the active or just-completed phase only. Verify required dependencies and refer to prior artifacts by filename or configuration ID when needed.
- Preserve historical results. Reuse the current phase's reports, checkpoints, journals, metrics, and database summaries. Keep detailed evidence in CSV, JSONL, or SQLite.
- Keep the main Markdown report concise. Include phase ID and status, work performed, actual configuration, requested/successful/reused/pending/failed/blocked counts, current-phase metrics, issues and fixes, database and test results, remaining work, and next-phase readiness.
- Separate the latest resume results from cumulative phase totals. Use PARTIAL or BLOCKED when some work remains and explain the specific cause.
- Publish the phase report bundle after phase completion. Avoid combined historical reports, repeated prior benchmark tables, duplicate reports, repeated architecture descriptions, and unsolicited roadmaps.

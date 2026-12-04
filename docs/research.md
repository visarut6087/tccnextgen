# DramaRAG research pipeline

Use PowerShell from the repository. The existing baseline commands continue to use the original B0–B6 definitions, prompts, translator, and API adapters.

```powershell
$p = './.nenv/Scripts/python.exe'
& $p -m pip install -r requirements.txt
& $p -m pip check
& $p -m unittest discover -s tests -v
```

Keep the approved full chat endpoint, model ID, and bearer credential in `.nenv/.env` under `OLLAMA_URL`, `OLLAMA_MODEL`, and `OLLAMA_API_KEY`. Copy `.env.example` when creating a new environment. Research commands check the configured model in the endpoint's model list. If the model does not appear there, they make a small authenticated chat request to confirm the served model ID. Set `API_PROTOCOL` to `auto`, `ollama-native`, or `openai-compatible` to validate the endpoint path.

## Preparing baseline and research data

Pair manifests are JSON arrays. Each record has `series_id`, `episode_id`, `chinese`, and `thai_gold`. Relative SRT paths resolve from the manifest directory. When file names agree, choose the paired-directory options instead. Label series only when the provenance can be verified.

```powershell
& $p run_experiment.py prepare --manifest research/inputs/baseline.json
& $p run_experiment.py split --seed 42 --pilot-size 200
& $p run_experiment.py audit --manifest research/inputs/audit.json
& $p run_experiment.py build-knowledge
& $p run_experiment.py benchmark-embeddings --limit 200 --resume
& $p run_experiment.py train-ranker --limit 200
```

The baseline and wider corpus are independent. The audit removes equivalent SRT episodes using raw file hashes and canonical cue hashes, flags near duplicates using adjacent cue-text Jaccard similarity, and reserves episodes represented in the baseline pilot. The corpus is frozen by file hashes. Splits use whole series or episodes where enough are available. Scene fallback clips source context to each split boundary. Knowledge excludes cues whose normalized Chinese text occurs in any held-out sequence or baseline pilot episode, and records duplicate pairs by their normalized Chinese and Thai texts.

Sentence, context, source pattern, and text-inferred emotion memory are generated from Knowledge examples. Speaker, style, and relationship fields remain null when evidence is missing. The source pattern index provides evidence examples without assigning a universal Thai rendering. Qdrant Local stores named sentence, context, and emotion vectors in versioned directories keyed by model revision and memory version. Chinese lexical search uses character unigrams and bigrams with BM25. Hybrid retrieval uses reciprocal rank fusion. The first reranker uses context token overlap. Logistic regression and LightGBM LambdaMART are fitted on Development proxy labels, scored on Validation proxy labels, and require downstream translation validation for promotion.

E0 uses the installed Ollama Nomic model and records its digest. E1 and E2 can use the corresponding Ollama FP16 artifacts or Hugging Face snapshots with pinned revision IDs. Pass `--allow-model-download` to fetch embedding weights, or omit it to use installed or cached weights. Set `EMBEDDING_DEVICE=cpu` to select the Hugging Face backend for E1/E2 and run without CUDA. The benchmark loads encoders sequentially. The Hugging Face backend reduces the batch size on CUDA memory pressure and can switch to CPU. Ollama manages its own device. [Nomic model](https://ollama.com/library/nomic-embed-text) · [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [BGE-M3](https://huggingface.co/BAAI/bge-m3)

## Running and resuming experiments

```powershell
& $p run_experiment.py test-api --request-budget 5
& $p run_experiment.py run-all --pilot-size 200 --resume
& $p run_experiment.py status
& $p run_experiment.py research-report
```

`run-all` verifies inputs and begins with a five-cue smoke phase for each baseline. API limits apply per invocation across remote stages. Adjust `--max-api-calls`, `--max-tokens`, and `--max-runtime` to the service quota. An in-flight request or local operation can finish after the deadline. Interrupt with Ctrl+C and use `--resume` with the original cohort size and configuration. Changing the corpus, recipes, dependencies, or model revisions may require a separate artifacts directory. The legacy `run --resume` command still supports extending its smoke cohort to 200.

Individual stages are available under `benchmark-embedding-translation`, `run-rag`, `learn-errors`, `run-agentic`, `optimize`, `run-optimized`, and `final-test`. Agent supervision and critique use validated JSON actions over bounded context and retrieval tools. The agent returns its best completed draft with a review flag when its per-cue budget expires. Gold is loaded separately for contextual judging and learning. Rule discovery uses Development Gold. Rules need positive paired chrF++ evidence on separate Development and Validation cues. Optimization screens parameter candidates on Development and re-scores the finalists on Validation. The final stage records a fixed test plan before loading reference translations for evaluation.

## Artifacts and interpretation

The existing `report` command continues to handle baseline reports. `research-report` collects experiment status, the frozen manifests, available measured metrics, and the retrieval chart in a ZIP. The research data and checkpoints under `research/` remain local. Human review files produced after evaluation use blinded labels and keep the assignment key separately.

Character-bigram relevance labels are a retrieval proxy. They can favor lexical matches and leave many queries unlabeled. A single episode per split supports an unseen-episode test, while cross-series conclusions require verified series metadata and independent series. The judge and translator share a model family. Human post-editing time requires a separate study.

## Changes to existing files

- `run_experiment.py` registers and dispatches research subcommands through the existing CLI.
- `README.md` links to the research installation and execution instructions.
- `.env.example` documents research controls and keeps the API key field empty.
- `.gitignore` protects local SRT input, output, and research artifacts while allowing the source audit.

The study reuses the original `core/` modules and configuration for B0–B6.

## Local Studio

The main Python requirements include the Studio backend. Install the frontend packages from the npm lockfile with Node.js on PATH.

```powershell
npm.cmd --prefix studio/web ci
npm.cmd --prefix studio/web run build
& $p -m uvicorn studio.app:app --host 127.0.0.1 --port 8787
```

Open [DramaRAG Studio on loopback](http://127.0.0.1:8787/) to inspect live baseline checkpoints, upload SRT files, compare alignments, search the indexed knowledge, run bounded jobs, and review or export episode subtitles. SQLite stores Studio jobs and reviews under `research/studio/`. Approved edits remain reference candidates for a future knowledge version; the frozen research corpus stays separate.

A supervised continuation runs successive checkpoint windows within an explicit API-call and elapsed-time ceiling. Each window retains a maximum of 250 calls, 1,000,000 tokens, and 900 seconds. It pauses if new authorization, quota, or connection failures appear or if a window adds no successful records. See `research/supervisor_status.json` and the experiment checkpoint files for progress.

Studio verification covered a Next.js production export, a loopback FastAPI response, and automated upload, alignment, review, held-out feedback export and SRT export checks. The Design Taste gate finished with 17 open findings. Its remaining checks concern hero height, section height and spacing, container alignment, the lack of a decorative moment, and classification of the Thai heading. The mobile page overflow and competing button styles were corrected. Review of live optimized translation depends on a validated configuration.

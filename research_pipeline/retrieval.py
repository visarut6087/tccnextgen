import dataclasses
import json
import math
import os
import subprocess
import sys
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from core.config import environment_int
from core.dataset import episode_index
from core.report import write_csv
from core.storage import Journal, digest, read_json, read_rows, write_json

from .corpus import load_corpus, source_payload
from .evaluation import paired_statistics
from .memory import features, load, tokens

FIELDS = ("sentence", "context", "emotion")
REPRESENTATIONS = ("V1", "V2", "V3", "V4", "V5")


@dataclasses.dataclass(frozen=True)
class Model:
    name: str
    provider: str
    license: str


MODELS = {
    "E0": Model("nomic-embed-text:latest", "ollama", "apache-2.0"),
    "E1": Model("Qwen/Qwen3-Embedding-0.6B", "hf", "apache-2.0"),
    "E2": Model("BAAI/bge-m3", "hf", "mit"),
}
OLLAMA_ARTIFACTS = {
    "Qwen/Qwen3-Embedding-0.6B": "qwen3-embedding:0.6b-fp16",
    "BAAI/bge-m3": "bge-m3:567m-fp16",
}


class ModelUnavailable(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class Embedder:
    def __init__(self, model, allow_download=False, deadline=None):
        self.model = model
        self.encoder = None
        self.local_name = None
        self.ollama_vram_bytes = None
        self.deadline = deadline
        self.batch = environment_int("EMBEDDING_BATCH_SIZE", 8, 1)
        self.device = os.environ.get("EMBEDDING_DEVICE", "auto").strip().lower()
        if self.device not in {"auto", "cuda", "cpu"}:
            raise ValueError("EMBEDDING_DEVICE must be auto, cuda or cpu.")
        os.environ.setdefault("HF_HOME", str(Path(sys.prefix) / "model_cache"))
        if model.provider == "ollama" or (model.name in OLLAMA_ARTIFACTS and self.device != "cpu"):
            if self.device == "cpu":
                raise ModelUnavailable("Ollama manages the embedding device. Use a Hugging Face model for explicit CPU mode.")
            alias = OLLAMA_ARTIFACTS.get(model.name, model.name)
            if self.open_ollama(alias, allow_download and model.provider != "ollama"):
                return
            if model.provider == "ollama":
                raise ModelUnavailable("The requested Nomic model is absent from the local Ollama registry.")
            if allow_download:
                raise ModelUnavailable("The pinned FP16 Ollama embedding download was unavailable or timed out.")
        try:
            import torch
            from huggingface_hub import HfApi, try_to_load_from_cache
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ModelUnavailable("Install the optional Hugging Face embedding dependencies.") from None
        self.torch = torch
        self.device = "cuda" if self.device != "cpu" and torch.cuda.is_available() else "cpu"
        if allow_download:
            try:
                self.revision = HfApi().model_info(model.name, timeout=15).sha
            except Exception as exc:
                raise ModelUnavailable("Could not verify the model revision with Hugging Face.") from exc
            if not self.revision:
                raise ModelUnavailable("Hugging Face did not report a model revision.")
        else:
            cached = try_to_load_from_cache(model.name, "config.json")
            if not isinstance(cached, str):
                raise ModelUnavailable("Model weights are not cached. Enable model download explicitly.")
            self.revision = Path(cached).parent.name
        try:
            self.encoder = SentenceTransformer(
                model.name, revision=self.revision, device=self.device, trust_remote_code=False,
                local_files_only=not allow_download,
                model_kwargs={"use_safetensors": model.name != "BAAI/bge-m3"},
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelUnavailable(f"Model loading failed ({type(exc).__name__}).") from None

    def open_ollama(self, alias, allow_download):
        try:
            models = self.ollama("/api/tags").get("models", [])
            if alias not in {row["name"] for row in models} and allow_download:
                timeout = 900 if self.deadline is None else max(1, min(900, self.deadline - time.monotonic()))
                subprocess.run(["ollama", "pull", alias], check=True, timeout=timeout,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                models = self.ollama("/api/tags").get("models", [])
            match = next((row for row in models if row["name"] == alias), None)
        except (ModelUnavailable, OSError, subprocess.SubprocessError):
            return False
        if match is None:
            return False
        self.revision = match["digest"]
        self.device = "ollama-managed"
        self.local_name = alias
        return True

    @staticmethod
    def ollama(endpoint, payload=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request("http://127.0.0.1:11434" + endpoint, data=body,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except (OSError, URLError, ValueError) as exc:
            status = getattr(exc, "code", None)
            reason = f"HTTP {status}" if status else type(exc).__name__
            raise ModelUnavailable(f"Local Ollama embedding API unavailable ({reason}).", status) from None

    def encode(self, texts, query=False):
        prepared = [text or " " for text in texts]
        result = []
        start = 0
        failures = 0
        while start < len(prepared):
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise ModelUnavailable("Embedding runtime budget exhausted. Resume from the persisted vector index.")
            batch = prepared[start:start + self.batch]
            if self.local_name:
                prefix = ""
                if self.model == MODELS["E0"]:
                    prefix = "search_query: " if query else "search_document: "
                elif query and self.model == MODELS["E1"]:
                    prefix = "Instruct: Retrieve relevant Chinese drama subtitle examples for the query.\nQuery:"
                payload = {"model": self.local_name, "input": [prefix + text for text in batch],
                           "keep_alive": "1m"}
                try:
                    vectors = self.ollama("/api/embed", payload).get("embeddings", [])
                except ModelUnavailable as exc:
                    if failures >= 3 or exc.status not in {None, 400, 408, 429, 500, 502, 503, 504}:
                        raise
                    failures += 1
                    if self.batch > 1 and exc.status in {400, 500, 503}:
                        self.batch = max(1, self.batch // 2)
                    time.sleep(failures)
                    continue
            else:
                prompt = {"prompt_name": "query"} if query and self.model == MODELS["E1"] else {}
                try:
                    vectors = self.encoder.encode(batch, batch_size=self.batch,
                                                  normalize_embeddings=True, **prompt).tolist()
                except self.torch.cuda.OutOfMemoryError:
                    self.torch.cuda.empty_cache()
                    if self.batch > 1:
                        self.batch = max(1, self.batch // 2)
                    elif self.device != "cpu":
                        self.encoder.to("cpu")
                        self.device = "cpu"
                    else:
                        raise
                    continue
            if len(vectors) != len(batch) or not vectors or not vectors[0]:
                raise ModelUnavailable("The embedding provider returned an incomplete batch.")
            dimension = len(vectors[0])
            if any(len(vector) != dimension or not all(math.isfinite(value) for value in vector)
                   for vector in vectors):
                raise ModelUnavailable("The embedding provider returned invalid vector dimensions or values.")
            result.extend(vectors)
            start += len(batch)
            failures = 0
        return result

    def capture_device_memory(self):
        if self.local_name:
            try:
                live = self.ollama("/api/ps").get("models", [])
                self.ollama_vram_bytes = next((model.get("size_vram") for model in live
                                               if model["name"] == self.local_name), None)
            except ModelUnavailable:
                self.ollama_vram_bytes = None

    def close(self):
        if self.encoder is not None:
            del self.encoder
            self.torch.cuda.empty_cache()
        elif self.local_name:
            try:
                self.ollama("/api/embed", {"model": self.local_name, "input": [], "keep_alive": 0})
            except ModelUnavailable:
                pass


class LexicalIndex:
    def __init__(self, records):
        self.records = records
        self.postings = defaultdict(dict)
        self.lengths = {}
        for row in records:
            sid = row["record_id"]
            symbols = Counter(tokens(row["source"]))
            self.lengths[sid] = sum(symbols.values())
            for symbol, count in symbols.items():
                self.postings[symbol][sid] = count
        self.average = sum(self.lengths.values()) / max(1, len(records)) or 1

    def search(self, query, limit):
        scores = Counter()
        for word in set(tokens(query)):
            postings = self.postings.get(word, {})
            idf = math.log1p((len(self.records) - len(postings) + 0.5) / (len(postings) + 0.5))
            for sid, frequency in postings.items():
                norm = 1.2 * (0.25 + 0.75 * self.lengths[sid] / self.average)
                scores[sid] += idf * frequency * 2.2 / (frequency + norm)
        return sorted(scores, key=lambda sid: (-scores[sid], sid))[:limit]

    def proxy_relevance(self, query):
        bigrams = {term for term in tokens(query) if len(term) == 2 and not term.isascii()}
        if len(bigrams) < 2:
            return {}
        counts = Counter(sid for term in bigrams for sid in self.postings.get(term, {}))
        return {sid: 2 if count / len(bigrams) >= 0.70 else 1
                for sid, count in counts.items() if count >= 2 and count / len(bigrams) >= 0.35}


def fuse(*rankings):
    scores = Counter()
    for ranking in rankings:
        for i, sid in enumerate(ranking, 1):
            scores[sid] += 1 / (60 + i)
    return sorted(scores, key=lambda sid: (-scores[sid], sid))


def memory_payload(row):
    return {"target_zh": row["source"], "previous_zh": row["previous_zh"], "next_zh": row["next_zh"]}


def vector_id(sid):
    return str(uuid.uuid5(uuid.NAMESPACE_OID, sid))


@contextmanager
def vector_store(root, memory, model_id, embedder, records):
    try:
        from qdrant_client import QdrantClient, models
    except ImportError:
        raise ModelUnavailable("Install qdrant-client for persistent vector indexing.") from None
    identity = digest([memory, model_id, embedder.model.name, embedder.revision, FIELDS, 1])
    path = root / "vectors" / identity
    path.mkdir(parents=True, exist_ok=True)
    store = QdrantClient(path=str(path))
    try:
        collection = "memory"
        if not store.collection_exists(collection):
            dimension = len(embedder.encode([records[0]["source"]])[0])
            store.create_collection(collection, vectors_config={
                field: models.VectorParams(size=dimension, distance=models.Distance.COSINE) for field in FIELDS
            })
        for offset in range(0, len(records), 32):
            batch = records[offset:offset + 32]
            ids = [vector_id(row["record_id"]) for row in batch]
            indexed = {point.id for point in store.retrieve(collection, ids, with_payload=False)}
            new = [row for row, point in zip(batch, ids) if point not in indexed]
            if not new:
                continue
            items = [features(memory_payload(row)) for row in new]
            vectors = {field: embedder.encode([item[field] for item in items]) for field in FIELDS}
            store.upsert(collection, points=[
                models.PointStruct(id=vector_id(row["record_id"]),
                                   vector={field: vectors[field][i] for field in FIELDS},
                                   payload={"record_id": row["record_id"], "split": "knowledge",
                                            "series_id": row["series_id"], "episode_id": row["episode_id"]})
                for i, row in enumerate(new)
            ])
        yield store, identity, path
    finally:
        store.close()


def dense_search(store, field, vector, limit, series=None):
    from qdrant_client import models
    required = [models.FieldCondition(key="split", match=models.MatchValue(value="knowledge"))]
    if series is not None:
        required.append(models.FieldCondition(key="series_id", match=models.MatchValue(value=series)))
    response = store.query_points("memory", query=vector, using=field, limit=limit,
                                  query_filter=models.Filter(must=required), with_payload=True)
    return {point.payload["record_id"]: point.score for point in response.points}


def metrics(ranking, relevance):
    if not relevance:
        return None
    binary = [sid in relevance for sid in ranking]
    def ndcg(k):
        dcg = sum((2 ** relevance.get(sid, 0) - 1) / math.log2(i + 2)
                  for i, sid in enumerate(ranking[:k]))
        ideal = sorted(relevance.values(), reverse=True)[:k]
        return dcg / sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
    return {**{f"recall_at_{k}": sum(binary[:k]) / len(relevance) for k in (1, 5, 10)},
            "mrr_at_10": next((1 / i for i, matched in enumerate(binary[:10], 1) if matched), 0),
            "ndcg_at_5": ndcg(5), "ndcg_at_10": ndcg(10)}


def rerank_context(candidates, query, by_id):
    terms = set(tokens(query["context"]))
    def score(sid):
        document = set(tokens(features(memory_payload(by_id[sid]))["context"]))
        return len(terms & document) / max(1, len(terms | document))
    positions = {sid: i for i, sid in enumerate(candidates)}
    return sorted(candidates, key=lambda sid: (-score(sid), positions[sid]))


def benchmark(root, model_ids, limit, resume, allow_download, deadline=None):
    corpus = root / "dataset"
    manifest = load_corpus(corpus)
    memory, records, _ = load(root)
    lexical = LexicalIndex(records)
    by_id = {row["record_id"]: row for row in records}
    chinese = episode_index(corpus / "aligned" / "episode_chinese.jsonl", "chinese")
    samples = read_rows(corpus / "splits" / "validation.jsonl")[:limit]
    queries = {sample["sample_id"]: source_payload(sample, chinese, 3, 3) for sample in samples}
    reports = root / "reports"
    dest = root / "benchmark"
    qrels = {sid: lexical.proxy_relevance(item["target_zh"]) for sid, item in queries.items()}
    write_json(dest / "query_set.json", {"dataset_identity": manifest["identity"], "sample_ids": list(queries),
               "labels": "Chinese target character-bigram overlap proxy, not human ground truth",
               "qrels": qrels})
    for model_id in model_ids:
        meta = {"model": MODELS[model_id].name, "model_id": model_id, "license": MODELS[model_id].license}
        status_path = dest / model_id / "status.json"
        previous = read_json(status_path) if status_path.is_file() else {}
        embedder = None
        try:
            embedder = Embedder(MODELS[model_id], allow_download, deadline)
            started = time.perf_counter()
            with vector_store(root, memory["memory_version"], model_id, embedder, records) as (store, identity, path):
                index_time = time.perf_counter() - started
                output = dest / model_id / digest([identity, list(queries), qrels, 1])
                predictions = Journal(output / "rankings.jsonl", output.name, model_id, resume)
                pending = [(sid, item) for sid, item in queries.items() if sid not in predictions.latest]
                for offset in range(0, len(pending), 16):
                    batch = pending[offset:offset + 16]
                    started = time.perf_counter()
                    prepared = [features(item) for _, item in batch]
                    encoded = {field: embedder.encode([item[field] for item in prepared], query=True)
                               for field in FIELDS}
                    embed_ms = (time.perf_counter() - started) * 1000 / len(batch)
                    for i, (sid, item) in enumerate(batch):
                        started = time.perf_counter()
                        dense = {field: dense_search(store, field, encoded[field][i], 30) for field in FIELDS}
                        combined = fuse(dense["sentence"], dense["context"])
                        hybrid = fuse(combined, dense["emotion"], lexical.search(item["target_zh"], 30))
                        scores = dict(zip(REPRESENTATIONS, [list(dense["sentence"]), list(dense["context"]),
                                      list(dense["emotion"]), combined, rerank_context(hybrid[:30], prepared[i], by_id)]))
                        predictions.append({"sample_id": sid, "rankings": {k: value[:10] for k, value in scores.items()},
                                            "query_embedding_ms": round(embed_ms, 3),
                                            "search_ms_all_representations": round((time.perf_counter() - started) * 1000, 3)})
                rows = summarize(meta, predictions.latest, qrels)
                embedder.capture_device_memory()
                prior = previous if previous.get("index_version") == identity else {}
                peak = (embedder.torch.cuda.max_memory_allocated()
                        if embedder.encoder is not None and embedder.device == "cuda" else None)
                meta.update({"status": "retrieval_measured", "revision": embedder.revision,
                             "device": embedder.device, "artifact": embedder.local_name or embedder.model.name,
                             "ollama_resident_vram_bytes": (embedder.ollama_vram_bytes
                                                            or prior.get("ollama_resident_vram_bytes")),
                             "index_version": identity,
                             "memory_version": memory["memory_version"],
                             "query_set_hash": digest([list(queries), qrels]),
                             "index_seconds_this_run": round(index_time, 3),
                             "index_size_bytes": sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
                             "peak_gpu_memory_bytes": peak or prior.get("peak_gpu_memory_bytes"),
                             "downstream_translation": "pending_real_translation", "summary": rows})
        except ModelUnavailable as exc:
            meta.update(status="unavailable", reason=str(exc))
        finally:
            if embedder is not None:
                embedder.close()
        write_json(status_path, meta)
    statuses = [read_json(dest / model_id / "status.json") for model_id in MODELS
                if (dest / model_id / "status.json").is_file()]
    query_hash = digest([list(queries), qrels])
    matched = [row for row in statuses if row["status"] != "retrieval_measured" or
               row.get("query_set_hash") == query_hash]
    rows = [row for status in matched for row in status.get("summary", [{
        "model_id": status["model_id"], "model": status["model"], "status": status["status"],
    }])]
    write_json(reports / "embedding_status.json", matched)
    if rows:
        write_csv(reports / "embedding_summary.csv", rows, sorted(set().union(*(row.keys() for row in rows))))
    compare_rankings(dest, reports, matched, qrels, samples, manifest["seed"])
    return matched


def compare_rankings(dest, reports, statuses, labels, samples, seed):
    groups = {row["sample_id"]: (row["series_id"], row["episode_id"], *row["scope"]) for row in samples}
    scores = {}
    for model in statuses:
        if model["status"] != "retrieval_measured":
            continue
        model_id = model["model_id"]
        run = digest([model["index_version"], list(labels), labels, 1])
        predictions = read_rows(dest / model_id / run / "rankings.jsonl")
        for rep in REPRESENTATIONS:
            scores[f"{model_id}/{rep}"] = {
                row["sample_id"]: metrics(row["rankings"][rep], labels[row["sample_id"]])["ndcg_at_10"]
                for row in predictions if labels[row["sample_id"]]}
    if not scores:
        return
    reference = "E0/V1" if "E0/V1" in scores else next(iter(scores))
    comparisons = []
    for variant, measures in scores.items():
        if variant != reference:
            comparison = paired_statistics(measures, scores[reference], groups, seed)
            if comparison:
                comparisons.append({"variant": variant, "reference": reference, "metric": "proxy_ndcg_at_10",
                                    **comparison})
    if comparisons:
        write_csv(reports / "retrieval_summary.csv", comparisons, tuple(comparisons[0].keys()))


def summarize(meta, predictions, labels):
    output = []
    for representation in REPRESENTATIONS:
        scores = [metrics(row["rankings"][representation], labels[sid]) for sid, row in predictions.items()]
        known = [row for row in scores if row is not None]
        count = len(predictions)
        row = {**meta, "representation": representation, "status": "measured", "queries": count,
               "labeled_queries": len(known),
               "miss_at_10_examples": [sid for sid, result in predictions.items() if labels[sid] and
                                       not set(result["rankings"][representation]).intersection(labels[sid])][:10],
               "mean_query_embedding_ms_all_fields": sum(row["query_embedding_ms"] for row in predictions.values()) / count,
               "mean_search_ms_all_representations": sum(row["search_ms_all_representations"]
                                                         for row in predictions.values()) / count}
        if known:
            row.update({name: sum(score[name] for score in known) / len(known) for name in known[0]})
        output.append(row)
    return output

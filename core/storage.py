import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_file(path) as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    with atomic_file(path) as stream:
        for row in rows:
            stream.write(json_text(row) + "\n")


@contextmanager
def workspace_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            lock = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            lock = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            lock()
        except OSError:
            raise ValueError("Another command owns this artifact directory.") from None
        yield


class Journal:
    """Append-only sample records. Only a torn final write can be discarded."""

    def __init__(self, path, identity, experiment_id, resume=True):
        self.path = path
        self.identity = identity
        self.experiment_id = experiment_id
        self.latest = {}
        if not path.exists() or path.stat().st_size == 0:
            return
        if not resume:
            raise ValueError(f"{path} has results. Use --resume or another artifacts directory.")
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        for line in lines[:-1]:
            try:
                self._register(json.loads(line))
            except (ValueError, UnicodeError):
                raise ValueError(f"Invalid committed record in {path}") from None
        if lines[-1]:
            try:
                tail = json.loads(lines[-1])
            except (ValueError, UnicodeError):
                with path.open("r+b") as stream:
                    stream.truncate(len(raw) - len(lines[-1]))
            else:
                self._register(tail)
                with path.open("ab") as stream:
                    stream.write(b"\n")

    def _register(self, row):
        if (row.get("config_hash") != self.identity or row.get("experiment_id") != self.experiment_id
                or not isinstance(row.get("sample_id"), str)):
            raise ValueError(f"Record identity mismatch in {self.path}")
        self.latest[row["sample_id"]] = row

    def append(self, row):
        row = {**row, "config_hash": self.identity, "experiment_id": self.experiment_id}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as stream:
            stream.write((json_text(row) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        self._register(row)

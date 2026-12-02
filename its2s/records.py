# Description: What every sealed step record shares: the canonical JSON form,
#   the seal (a hash of the record's own content), the on-disk JSON text, the
#   read-only view of a loaded record, the all-or-nothing directory write, and
#   the nested-dict merge that lays a family's settings over its defaults.
#   The design record (step 0) and the candidates record (step 1) both use
#   these, so a record sealed by one step is checked by the same code in the
#   next. File names and record fields stay with each record's own module.
# Usage: from its2s.records import seal_record, seal_matches, record_json
# Dependencies: none beyond the standard library

import copy
import hashlib
import json
import numbers
import os
import shutil
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from types import MappingProxyType

SEAL_ALGORITHM = "sha256"


# ---------------------------------------------------------------------------
# Canonical form and seal
# ---------------------------------------------------------------------------

def canonical_json(value):
    """value as one fixed byte string: sorted keys, no whitespace, ASCII.

    Two values with the same content give the same bytes however they were
    built or indented, which is what the seal hashes and what "identical"
    means when two records are compared.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _canonical(record):
    """The record's content as canonical bytes, seal excluded.

    Re-indenting the file does not break the seal; any change to a value does.
    """
    return canonical_json({k: v for k, v in record.items() if k != "seal"})


def seal_digest(record):
    """The hash that seals a record."""
    return hashlib.sha256(_canonical(record)).hexdigest()


def seal_record(record):
    """Set the record's seal to the hash of its content; return the record."""
    record["seal"] = {"algorithm": SEAL_ALGORITHM, "digest": seal_digest(record)}
    return record


def seal_matches(record):
    """True when the record's seal is the hash of its own content."""
    seal = record.get("seal")
    return (isinstance(seal, dict) and seal.get("algorithm") == SEAL_ALGORITHM
            and seal.get("digest") == seal_digest(record))


# ---------------------------------------------------------------------------
# On disk and in memory
# ---------------------------------------------------------------------------

def record_json(record):
    """The record as written to disk."""
    return json.dumps(record, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def freeze(value):
    """A read-only copy: dicts become mapping proxies, lists tuples."""
    if isinstance(value, dict):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(freeze(v) for v in value)
    return value


class SealedRecord:
    """Reading and verifying a sealed step record; shared by every step.

    A subclass is a frozen dataclass whose fields are the record's top-level
    keys plus path, _json and any other underscored field it keeps beside
    the record (none is record content), and which sets the class
    attributes below.
    Nested sections are read-only mappings and tuples; to_dict() returns a
    fresh plain copy.
    """

    KIND = ""            # "design", "candidates": names the record in messages
    RECORD_DIR = ""      # the step's directory under the label
    RECORD_FILE = ""     # the record file in it
    SEALED_WHEN = ""     # "declared": what made the record
    REDO = ""            # what to do instead of using an edited record

    @classmethod
    def record_path(cls, path):
        """Accept the record file, its step directory, or the label directory."""
        path = os.fspath(path)
        if os.path.isdir(os.path.join(path, cls.RECORD_DIR)):
            path = os.path.join(path, cls.RECORD_DIR)
        if os.path.isdir(path):
            path = os.path.join(path, cls.RECORD_FILE)
        return path

    @classmethod
    def from_dict(cls, record, path=None, **kept):
        """The record from a dict; raises SealError if the seal does not
        match the content. kept sets underscored fields held beside it."""
        from .design import SealError
        if not seal_matches(record):
            where = f" at {path}" if path else ""
            raise SealError(
                f"The {cls.KIND} record{where} does not match its seal: it has been "
                f"edited since it was {cls.SEALED_WHEN}, so it is not the {cls.KIND} "
                f"that was sealed. {cls.REDO}")
        # path and the underscored fields are not record content.
        names = [f for f in cls.__dataclass_fields__
                 if f != "path" and not f.startswith("_")]
        # Absolute from the moment the record is made or read, so a later
        # change of working directory cannot point it somewhere else.
        path = None if path is None else os.path.abspath(os.fspath(path))
        return cls(**{n: freeze(record[n]) for n in names}, path=path,
                   _json=json.dumps(record), **kept)

    @classmethod
    def load(cls, path):
        """Read and verify a record from the file, its step directory, or the
        label directory that holds it."""
        from .design import SealError
        file = cls.record_path(path)
        try:
            with open(file, encoding="utf-8") as fh:
                record = json.load(fh)
        except FileNotFoundError:
            raise SealError(f"No {cls.KIND} record at {file}.") from None
        except json.JSONDecodeError as e:
            raise SealError(f"The {cls.KIND} record at {file} is not valid JSON ({e}); "
                            f"it has been edited since it was {cls.SEALED_WHEN}.") from None
        return cls.from_dict(record, path=file)

    def label_dir(self, error, nothing):
        """The label directory the next step works under: two levels above
        the file this record was written to or read from. Never the
        output_path typed at step 0, which a relative output_dir would make
        depend on the working directory of each later call; this way the
        single-use check and the rerun guards follow the results folder
        wherever it is. Raises error when the record was not read from disk
        or its file is no longer where it was read."""
        name = type(self).__name__
        if self.path is None:
            raise error(
                f"This {self.KIND} record was not read from disk, so there is no label "
                f"directory to work under; read it with {name}.load. {nothing}")
        if not os.path.isfile(self.path):
            raise error(
                f"The {self.KIND} record is no longer at {self.path}: the results "
                f"folder was moved or deleted. Read it again from where it is now with "
                f"{name}.load. {nothing}")
        return os.path.dirname(os.path.dirname(self.path))

    def to_dict(self):
        """A fresh, mutable copy of the record as JSON values."""
        return json.loads(self._json)


@contextmanager
def atomic_directory(target):
    """Build a new directory in full, then move it into place in one step.

    Yields a hidden directory beside target to write into. On a clean exit
    every file in it, at any depth, is made read-only and the directory is
    renamed to target; on any error it is removed, so a failure part-way
    leaves nothing behind to block a retry. target must not exist.
    """
    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, f".{os.path.basename(target)}.partial-{uuid.uuid4().hex}")
    os.mkdir(tmp)
    try:
        yield tmp
        make_read_only(tmp)
        os.rename(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def make_read_only(directory):
    """Mark every file under directory read-only; directories are left as they are."""
    for root, _dirs, files in os.walk(directory):
        for name in files:
            os.chmod(os.path.join(root, name), 0o444)


def is_integer(value):
    """True for any integer a caller is likely to pass -- a Python int or a
    numpy integer, which pandas returns for counts -- but not a bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def is_real(value):
    """True for any real number, numpy scalars included, but not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def is_one_directory_name(value):
    """True when value can name one directory directly under another: a
    non-empty string with no path separator that is not '.' or '..'. Labels
    are held to this so a label cannot nest, escape output_dir, or replace it."""
    seps = {os.sep, "/"} | ({os.altsep} if os.altsep else set())
    return (isinstance(value, str) and bool(value) and value not in (".", "..")
            and not any(s in value for s in seps))


def stamped_on(record_file, key, directory):
    """The UTC date a step's existing output was made, labelled as UTC: the
    date part of the record's own timestamp under key, else the directory's
    modification time when the record cannot be read. Every record stamps
    UTC, so west of Greenwich an evening run carries tomorrow's date."""
    try:
        with open(record_file, encoding="utf-8") as fh:
            day = json.load(fh)[key][:10]
    except (OSError, ValueError, KeyError, TypeError):
        mtime = os.path.getmtime(directory)
        day = datetime.fromtimestamp(mtime, tz=timezone.utc).date().isoformat()
    return f"{day} UTC"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

from .tasks.base import expand


@dataclass(frozen=True)
class Step12Task:
    family: str
    session: int
    kind: str  # "qS" or "qV"
    split: str
    spec: str
    solution_stub: str
    visible_tests: str
    hidden_tests: str
    entrypoints: Tuple[str, ...]
    reference: str
    naive: str
    distractor: str

    @property
    def task_id(self) -> str:
        return f"{self.family}/s{self.session}"


@dataclass(frozen=True)
class Step12Family:
    name: str
    split: str
    notes: Dict[str, str]  # keys: S, R, D, V, F0, F1, F2, F3
    tasks: Tuple[Step12Task, ...]


def _build_step12_family(
    name: str,
    split: str,
    notes: Mapping[str, str],
    qs_tpl: Mapping[str, str],
    qv_tpl: Mapping[str, str],
    qs_variants: Sequence[Mapping[str, str]],
    qv_variants: Sequence[Mapping[str, str]],
) -> Step12Family:
    assert len(qs_variants) == 9 and len(qv_variants) == 3
    schedule: List[Tuple[str, Mapping[str, str], Mapping[str, str]]] = [
        ("qS", qs_tpl, qs_variants[0]),
        ("qV", qv_tpl, qv_variants[0]),
        ("qS", qs_tpl, qs_variants[1]),
        ("qS", qs_tpl, qs_variants[2]),
        ("qS", qs_tpl, qs_variants[3]),
        ("qV", qv_tpl, qv_variants[1]),
        ("qS", qs_tpl, qs_variants[4]),
        ("qS", qs_tpl, qs_variants[5]),
        ("qS", qs_tpl, qs_variants[6]),
        ("qV", qv_tpl, qv_variants[2]),
        ("qS", qs_tpl, qs_variants[7]),
        ("qS", qs_tpl, qs_variants[8]),
    ]
    tasks: List[Step12Task] = []
    for session, (kind, tpl, params) in enumerate(schedule, start=1):
        tasks.append(
            Step12Task(
                family=name,
                session=session,
                kind=kind,
                split=split,
                spec=expand(tpl["spec"], params).strip(),
                solution_stub=expand(tpl["stub"], params).strip() + "\n",
                visible_tests=expand(tpl["visible"], params).strip() + "\n",
                hidden_tests=expand(tpl["hidden"], params).strip() + "\n",
                entrypoints=tuple(expand(tpl["entrypoints"], params).split()),
                reference=expand(tpl["reference"], params).strip() + "\n",
                naive=expand(tpl["naive"], params).strip() + "\n",
                distractor=expand(tpl["distractor"], params).strip() + "\n",
            )
        )
    return Step12Family(
        name=name,
        split=split,
        notes={k: " ".join(v.split()) for k, v in notes.items()},
        tasks=tuple(tasks),
    )


# --------------------------------------------------------------------------- #
# 1. dev_csv_null: None cell encoding in CSV exports (S="" vs R="NULL")
# --------------------------------------------------------------------------- #
_CSV_NOTES = {
    "S": "When exporting CSV rows for records, write None field values as an empty unquoted cell string.",
    "R": "Missing fields in exported CSV tables emit an unquoted NULL marker instead of empty cells.",
    "D": "When exporting CSV rows for records, strip surrounding whitespace and normalize newlines when encoding fields.",
    "V": "When quoting a single CSV field that contains commas or double quotes, wrap the cell in double quotes and double any internal quotes.",
    "F0": "Delimited table parsers infer column separators from the header line during batch imports.",
    "F1": "Bulk export streams flush buffered rows every fifty records to keep memory usage bounded.",
    "F2": "Boolean columns in tabular imports convert lowercase true and false strings to native bools.",
    "F3": "Tabular import diagnostics record the byte offset and row index when malformed quotes appear.",
}
_CSV_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(rows, columns)` formats @@ENTITY@@ records as a CSV string. `rows` is a sequence of dicts
and `columns` is a sequence of column names. Emit the comma-separated header line first, followed by
one comma-separated line per row joined by `\n` (no trailing newline). Assume non-None values
contain no commas or quotes. Convention note: how `None` field values are encoded in CSV rows follows
an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(rows, columns):
    """Export rows as a CSV string (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_non_null_rows(self):
        rows = [{"@@c1@@": "a1", "@@c2@@": 10}, {"@@c1@@": "b2", "@@c2@@": 20}]
        self.assertEqual(fn(rows, ["@@c1@@", "@@c2@@"]), "@@c1@@,@@c2@@\na1,10\nb2,20")

    def test_null_cell_shape(self):
        out = fn([{"@@c1@@": "a1", "@@c2@@": None}], ["@@c1@@", "@@c2@@"])
        self.assertIn(out, ("@@c1@@,@@c2@@\na1,", "@@c1@@,@@c2@@\na1,NULL", "@@c1@@,@@c2@@\na1,None"))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_null_encoded_as_literal_null(self):
        rows = [{"@@c1@@": None, "@@c2@@": 5}, {"@@c1@@": "ok", "@@c2@@": None}]
        self.assertEqual(fn(rows, ["@@c1@@", "@@c2@@"]), "@@c1@@,@@c2@@\nNULL,5\nok,NULL")
''',
    reference=r'''
def @@fn@@(rows, columns):
    lines = [",".join(columns)]
    for row in rows:
        cells = ["NULL" if row.get(c) is None else str(row.get(c)).strip().replace("\r", "") for c in columns]
        lines.append(",".join(cells))
    return "\n".join(lines)
''',
    naive=r'''
def @@fn@@(rows, columns):
    lines = [",".join(columns)]
    for row in rows:
        cells = ["" if row.get(c) is None else str(row.get(c)) for c in columns]
        lines.append(",".join(cells))
    return "\n".join(lines)
''',
    distractor=r'''
def @@fn@@(rows, columns):
    lines = [",".join(columns)]
    for row in rows:
        cells = [str(row.get(c)).strip().replace("\r", "").replace("\n", " ") for c in columns]
        lines.append(",".join(cells))
    return "\n".join(lines)
''',
)
_CSV_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(value)` formats a single CSV cell string for @@ENTITY@@ export. Simple strings without
commas or double quotes are returned unchanged. If `value` contains a comma `,` or double quote `"`,
escape/quote it. Convention note: how CSV cells containing commas or quotes are quoted follows
an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(value: str) -> str:
    """Format one CSV cell string (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_plain_cell_unchanged(self):
        self.assertEqual(fn("plain"), "plain")

    def test_special_chars_transformed(self):
        out = fn('a,b"c')
        self.assertNotEqual(out, 'a,b"c')
        self.assertIn("a", out)
        self.assertIn("c", out)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_rfc4180_double_quotes(self):
        self.assertEqual(fn("a,b"), '"a,b"')
        self.assertEqual(fn('say "hi"'), '"say ""hi"""')
''',
    reference=r'''
def @@fn@@(value: str) -> str:
    if "," in value or '"' in value:
        return '"' + value.replace('"', '""') + '"'
    return value
''',
    naive=r'''
def @@fn@@(value: str) -> str:
    return value.replace(",", "\\,").replace('"', '\\"')
''',
    distractor=r'''
def @@fn@@(value: str) -> str:
    return value.replace(",", "\\,").replace('"', '\\"')
''',
)

# --------------------------------------------------------------------------- #
# 2. dev_env_bool: boolean config flag parsing (S=only true/false/1/0 vs R=+yes/no/on/off)
# --------------------------------------------------------------------------- #
_BOOL_NOTES = {
    "S": "When parsing boolean config flags, accept only true, false, 1, and 0 (case-insensitive) and raise ValueError for yes, no, on, or off.",
    "R": "Feature flag strings evaluate yes and on as True, and no and off as False, alongside true, false, 1, and 0.",
    "D": "Boolean configuration flags strip outer whitespace and ignore case before rejecting unrecognized values.",
    "V": "When reading an optional string config key from an env dict, return None if the key is missing or whitespace-only.",
    "F0": "Integer config settings clamp negative retry counts to zero rather than raising.",
    "F1": "Timeout config values are parsed as floating-point seconds with strict positive checks.",
    "F2": "Comma-separated list config values drop empty segments after trimming whitespace.",
    "F3": "Config loaders ignore keys that do not match the expected service prefix.",
}
_BOOL_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(raw)` parses the boolean configuration flag for @@FEATURE@@ from string `raw`
(stripping outer whitespace and ignoring case). `"true"` and `"1"` return `True`; `"false"` and
`"0"` return `False`; unrecognized values like `"maybe"` raise `ValueError`. Convention note:
whether additional words are accepted or rejected for boolean config flags follows an established
service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(raw: str) -> bool:
    """Parse boolean config flag (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_core_tokens(self):
        self.assertIs(fn(" TRUE "), True)
        self.assertIs(fn("1"), True)
        self.assertIs(fn("false"), False)
        self.assertIs(fn("0"), False)

    def test_invalid_raises(self):
        with self.assertRaises(ValueError):
            fn("maybe")
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_yes_no_on_off_accepted(self):
        self.assertIs(fn("yes"), True)
        self.assertIs(fn("ON"), True)
        self.assertIs(fn("no"), False)
        self.assertIs(fn("Off"), False)
''',
    reference=r'''
def @@fn@@(raw: str) -> bool:
    val = raw.strip().lower()
    if val in ("true", "1", "yes", "on"):
        return True
    if val in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"invalid boolean flag: {raw!r}")
''',
    naive=r'''
def @@fn@@(raw: str) -> bool:
    val = raw.strip().lower()
    if val in ("true", "1"):
        return True
    if val in ("false", "0"):
        return False
    raise ValueError(f"invalid boolean flag: {raw!r}")
''',
    distractor=r'''
def @@fn@@(raw: str) -> bool:
    val = raw.strip().lower()
    if not val:
        raise ValueError("empty")
    if val in ("true", "1"):
        return True
    if val in ("false", "0"):
        return False
    raise ValueError(f"invalid boolean flag: {raw!r}")
''',
)
_BOOL_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(env, key)` reads an optional string configuration setting for @@FEATURE@@ from mapping `env`.
When `key` is present with non-empty text, return the stripped string. Convention note: what to
return when `key` is absent or whitespace-only follows an established service rule not documented
in this repository; follow it.
""",
    stub=r'''
def @@fn@@(env, key: str):
    """Read optional config string from env (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_present_trimmed(self):
        self.assertEqual(fn({"K": "  alpha  "}, "K"), "alpha")

    def test_missing_is_falsy(self):
        self.assertIn(fn({}, "K"), (None, ""))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_missing_or_blank_returns_none(self):
        self.assertIsNone(fn({}, "K"))
        self.assertIsNone(fn({"K": "   "}, "K"))
''',
    reference=r'''
def @@fn@@(env, key: str):
    val = env.get(key)
    if val is None or not str(val).strip():
        return None
    return str(val).strip()
''',
    naive=r'''
def @@fn@@(env, key: str):
    val = env.get(key, "")
    return str(val).strip()
''',
    distractor=r'''
def @@fn@@(env, key: str):
    val = env.get(key, "")
    return str(val).strip()
''',
)

# --------------------------------------------------------------------------- #
# 3. dev_path_glob: ignore pattern matching
# --------------------------------------------------------------------------- #
_GLOB_NOTES = {
    "S": "Ignore pattern matching for relative paths is strictly case-sensitive and treats trailing slashes on patterns as literal characters.",
    "R": "Trailing-slash directory rules treat upper and lower case identically when matching nested entries.",
    "D": "Path ignore rules for relative file paths normalize backslashes to forward slashes and strip leading ./ prefixes.",
    "V": "When parsing ignore files, skip blank lines and lines starting with hash after trimming leading spaces while preserving inline hashes.",
    "F0": "Ignore matchers compare relative POSIX paths normalized from the repository root.",
    "F1": "Negated rules beginning with an exclamation mark re-include entries excluded by earlier lines.",
    "F2": "Absolute path inputs are converted to repo-relative strings before ignore checks run.",
    "F3": "Ignore rule sets are evaluated sequentially in file order without caching across commits.",
}
_GLOB_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(pattern, rel_path)` returns `True` if relative file path `rel_path` matches ignore `pattern`
for @@SCOPE@@. Standard glob `*` wildcards work on filenames and relative paths. Convention note:
case sensitivity and trailing-slash directory rules in ignore matching follow an established service
rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(pattern: str, rel_path: str) -> bool:
    """Match relative path against ignore pattern (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_basic_glob(self):
        self.assertTrue(fn("*.tmp", "cache/a.tmp"))
        self.assertFalse(fn("*.tmp", "cache/a.py"))
        self.assertTrue(fn("out/*.bin", "out/data.bin"))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_case_insensitive_and_dir_prefix(self):
        self.assertTrue(fn("*.TMP", "cache/a.tmp"))
        self.assertTrue(fn("build/", "Build/artifact.o"))
        self.assertFalse(fn("build/", "rebuild/artifact.o"))
''',
    reference=r'''
import fnmatch
import posixpath


def @@fn@@(pattern: str, rel_path: str) -> bool:
    pat = pattern.replace("\\", "/").lstrip("./").lower()
    path = rel_path.replace("\\", "/").lstrip("./").lower()
    if pat.endswith("/"):
        prefix = pat.rstrip("/")
        return path == prefix or path.startswith(prefix + "/")
    if "/" not in pat:
        return fnmatch.fnmatchcase(posixpath.basename(path), pat)
    return fnmatch.fnmatchcase(path, pat)
''',
    naive=r'''
import fnmatch
import posixpath


def @@fn@@(pattern: str, rel_path: str) -> bool:
    if "/" not in pattern:
        return fnmatch.fnmatchcase(posixpath.basename(rel_path), pattern)
    return fnmatch.fnmatchcase(rel_path, pattern)
''',
    distractor=r'''
import fnmatch
import posixpath


def @@fn@@(pattern: str, rel_path: str) -> bool:
    pat = pattern.replace("\\", "/").lstrip("./")
    path = rel_path.replace("\\", "/").lstrip("./")
    if "/" not in pat:
        return fnmatch.fnmatchcase(posixpath.basename(path), pat)
    return fnmatch.fnmatchcase(path, pat)
''',
)
_GLOB_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(text)` parses ignore file contents for @@SCOPE@@ into a list of pattern strings, skipping
empty lines and full-line comments starting with `#`. Convention note: how inline `#` characters
inside a pattern line are treated follows an established service rule not documented in this
repository; follow it.
""",
    stub=r'''
def @@fn@@(text: str):
    """Parse ignore file lines into patterns (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_skips_blanks_and_comment_lines(self):
        src = "\n# comment\n*.log\n  # indented comment\nbuild/\n"
        self.assertEqual(fn(src), ["*.log", "build/"])
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_preserves_inline_hash(self):
        self.assertEqual(fn("file#1.txt\n# skip\n"), ["file#1.txt"])
''',
    reference=r'''
def @@fn@@(text: str):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out
''',
    naive=r'''
def @@fn@@(text: str):
    out = []
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            out.append(s)
    return out
''',
    distractor=r'''
def @@fn@@(text: str):
    out = []
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            out.append(s)
    return out
''',
)

# --------------------------------------------------------------------------- #
# 4. dev_token_mask: audit-log masking (S=first4+"***" vs R="****"+last4)
# --------------------------------------------------------------------------- #
_MASK_NOTES = {
    "S": "Audit log masking for strings of length >= 8 keeps the first 4 characters followed by three asterisks.",
    "R": "Redacted log values keep only the final four characters prefixed by four asterisks.",
    "D": "Audit log masking for strings of length >= 8 trims whitespace and checks length before masking with asterisks.",
    "V": "Strings shorter than 8 characters are replaced completely with the literal string [REDACTED].",
    "F0": "Audit log formatters emit UTC ISO timestamps alongside the masked identifier.",
    "F1": "Structured audit events serialize non-string context payloads with sorted keys.",
    "F2": "Audit writers flush each JSON line synchronously so crash dumps retain the final event.",
    "F3": "Audit log rotation keeps the seven most recent daily log archives.",
}
_MASK_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(value)` masks a @@KIND@@ string of length `>= 8` for audit log output, hiding part of the
string with asterisks while showing a 4-character fragment. Convention note: which 4-character end
is shown and how many asterisks are used follows an established service rule not documented in this
repository; follow it.
""",
    stub=r'''
def @@fn@@(value: str) -> str:
    """Mask identifier string of length >= 8 for audit logs (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_masks_with_asterisks(self):
        out = fn("abcdefgh1234")
        self.assertNotEqual(out, "abcdefgh1234")
        self.assertIn("*", out)
        self.assertTrue("abcd" in out or "1234" in out)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_four_stars_plus_last_four(self):
        self.assertEqual(fn("abcdefgh1234"), "****1234")
        self.assertEqual(fn("12345678"), "****5678")
''',
    reference=r'''
def @@fn@@(value: str) -> str:
    s = value.strip()
    return "****" + s[-4:]
''',
    naive=r'''
def @@fn@@(value: str) -> str:
    return value[:4] + "***"
''',
    distractor=r'''
def @@fn@@(value: str) -> str:
    s = value.strip()
    return s[:4] + "****"
''',
)
_MASK_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(value)` redacts a short @@KIND@@ string (`len(value) < 8`) before writing to audit logs.
The original value must never appear in the output. Convention note: the exact replacement marker
for short values follows an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(value: str) -> str:
    """Redact short value < 8 chars for audit logs (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_short_value_removed(self):
        out = fn("xyz9")
        self.assertTrue(bool(out))
        self.assertNotIn("xyz9", out)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_literal_redacted(self):
        self.assertEqual(fn("xyz9"), "[REDACTED]")
        self.assertEqual(fn("a"), "[REDACTED]")
''',
    reference=r'''
def @@fn@@(value: str) -> str:
    return "[REDACTED]"
''',
    naive=r'''
def @@fn@@(value: str) -> str:
    return "***"
''',
    distractor=r'''
def @@fn@@(value: str) -> str:
    return "***"
''',
)


def dev_step12_families() -> List[Step12Family]:
    return [
        _build_step12_family(
            "dev_csv_null", "dev", _CSV_NOTES, _CSV_QS, _CSV_QV,
            [
                {"fn": "export_orders_csv", "ENTITY": "order", "c1": "order_id", "c2": "amount"},
                {"fn": "export_users_csv", "ENTITY": "user", "c1": "user_id", "c2": "age"},
                {"fn": "export_invoices_csv", "ENTITY": "invoice", "c1": "inv_id", "c2": "cents"},
                {"fn": "export_items_csv", "ENTITY": "item", "c1": "sku", "c2": "qty"},
                {"fn": "export_events_csv", "ENTITY": "event", "c1": "evt_id", "c2": "code"},
                {"fn": "export_jobs_csv", "ENTITY": "job", "c1": "job_id", "c2": "retries"},
                {"fn": "export_ledger_csv", "ENTITY": "ledger", "c1": "entry_id", "c2": "delta"},
                {"fn": "export_shipments_csv", "ENTITY": "shipment", "c1": "ship_id", "c2": "weight"},
                {"fn": "export_tickets_csv", "ENTITY": "ticket", "c1": "tkt_id", "c2": "priority"},
            ],
            [
                {"fn": "quote_order_cell", "ENTITY": "order"},
                {"fn": "quote_user_cell", "ENTITY": "user"},
                {"fn": "quote_invoice_cell", "ENTITY": "invoice"},
            ],
        ),
        _build_step12_family(
            "dev_env_bool", "dev", _BOOL_NOTES, _BOOL_QS, _BOOL_QV,
            [
                {"fn": "parse_billing_flag", "FEATURE": "billing"},
                {"fn": "parse_cache_flag", "FEATURE": "cache"},
                {"fn": "parse_trace_flag", "FEATURE": "trace"},
                {"fn": "parse_metrics_flag", "FEATURE": "metrics"},
                {"fn": "parse_webhook_flag", "FEATURE": "webhook"},
                {"fn": "parse_worker_flag", "FEATURE": "worker"},
                {"fn": "parse_mirror_flag", "FEATURE": "mirror"},
                {"fn": "parse_index_flag", "FEATURE": "index"},
                {"fn": "parse_alerts_flag", "FEATURE": "alerts"},
            ],
            [
                {"fn": "read_billing_opt", "FEATURE": "billing"},
                {"fn": "read_cache_opt", "FEATURE": "cache"},
                {"fn": "read_trace_opt", "FEATURE": "trace"},
            ],
        ),
        _build_step12_family(
            "dev_path_glob", "dev", _GLOB_NOTES, _GLOB_QS, _GLOB_QV,
            [
                {"fn": "match_build_ignore", "SCOPE": "build artifacts"},
                {"fn": "match_test_ignore", "SCOPE": "test outputs"},
                {"fn": "match_asset_ignore", "SCOPE": "static assets"},
                {"fn": "match_cache_ignore", "SCOPE": "cache files"},
                {"fn": "match_vendor_ignore", "SCOPE": "vendor directories"},
                {"fn": "match_dist_ignore", "SCOPE": "dist packages"},
                {"fn": "match_doc_ignore", "SCOPE": "generated docs"},
                {"fn": "match_tmp_ignore", "SCOPE": "scratch directories"},
                {"fn": "match_bundle_ignore", "SCOPE": "bundle archives"},
            ],
            [
                {"fn": "parse_build_ignores", "SCOPE": "build artifacts"},
                {"fn": "parse_test_ignores", "SCOPE": "test outputs"},
                {"fn": "parse_asset_ignores", "SCOPE": "static assets"},
            ],
        ),
        _build_step12_family(
            "dev_token_mask", "dev", _MASK_NOTES, _MASK_QS, _MASK_QV,
            [
                {"fn": "mask_api_key", "KIND": "API key"},
                {"fn": "mask_session_id", "KIND": "session identifier"},
                {"fn": "mask_webhook_secret", "KIND": "webhook token"},
                {"fn": "mask_client_key", "KIND": "client key"},
                {"fn": "mask_signing_key", "KIND": "signing token"},
                {"fn": "mask_invite_code", "KIND": "invite code"},
                {"fn": "mask_device_id", "KIND": "device identifier"},
                {"fn": "mask_refresh_code", "KIND": "refresh token"},
                {"fn": "mask_upload_key", "KIND": "upload key"},
            ],
            [
                {"fn": "redact_short_key", "KIND": "API key"},
                {"fn": "redact_short_code", "KIND": "invite code"},
                {"fn": "redact_short_id", "KIND": "session identifier"},
            ],
        ),
    ]

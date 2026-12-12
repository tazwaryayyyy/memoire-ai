from __future__ import annotations

from typing import List

from .step12_families import Step12Family, _build_step12_family

_B64_NOTES = {
    "S": "URL-safe base64 encoding for UTF-8 strings retains trailing equals padding characters in serialized tokens.",
    "R": "URL-safe base64 serializers remove trailing equals signs.",
    "D": "URL-safe base64 helpers encode UTF-8 text for transport into ASCII strings.",
    "V": "URL-safe base64 decoding restores omitted padding when valid and returns None for malformed base64 or non-UTF-8 inputs.",
    "F0": "Base64 helpers operate strictly on standard URL-safe alphabets with minus and underscore.",
    "F1": "Opaque transport blobs avoid raw newlines inside encoded ASCII byte streams.",
    "F2": "Binary frame encoders convert unsigned integers in big-endian network byte order.",
    "F3": "Transport envelope parsers reject payloads exceeding sixty-four kilobytes before decoding.",
}
_B64_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(text)` encodes UTF-8 string `text` for @@KIND@@ transport using URL-safe base64 (`-` and
`_`). Convention note: whether trailing `=` padding characters are kept or stripped follows an
established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(text: str) -> str:
    """Encode string as URL-safe base64 (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import base64
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_exact_multiple_of_three_bytes(self):
        self.assertEqual(fn("abc"), "YWJj")

    def test_url_safe_alphabet_used(self):
        out = fn("?>?>")
        self.assertNotIn("+", out)
        self.assertNotIn("/", out)
        self.assertEqual(base64.urlsafe_b64decode(out + "=" * ((-len(out)) % 4)).decode(), "?>?>")
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_padding_stripped(self):
        self.assertEqual(fn("a"), "YQ")
        self.assertEqual(fn("ab"), "YWI")
        self.assertFalse(fn("hello!").endswith("="))
''',
    reference=r'''
import base64


def @@fn@@(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")
''',
    naive=r'''
import base64


def @@fn@@(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")
''',
    distractor=r'''
import base64


def @@fn@@(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")
''',
)
_B64_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(encoded)` decodes a URL-safe base64 @@KIND@@ string into UTF-8 text (restoring omitted
`=` padding when valid). Convention note: what to return when `encoded` is malformed base64 or
non-UTF-8 bytes follows an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(encoded: str):
    """Decode URL-safe base64 string (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_valid_decode(self):
        self.assertEqual(fn("YWJj"), "abc")
        self.assertEqual(fn("YQ"), "a")
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_malformed_returns_none(self):
        self.assertIsNone(fn("a"))
        self.assertIsNone(fn("%%%"))
''',
    reference=r'''
import base64


def @@fn@@(encoded: str):
    if len(encoded) % 4 == 1:
        return None
    try:
        padded = encoded + "=" * ((-len(encoded)) % 4)
        return base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True).decode("utf-8")
    except Exception:
        return None
''',
    naive=r'''
import base64


def @@fn@@(encoded: str):
    padded = encoded + "=" * ((-len(encoded)) % 4)
    return base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True).decode("utf-8")
''',
    distractor=r'''
import base64


def @@fn@@(encoded: str):
    padded = encoded + "=" * ((-len(encoded)) % 4)
    return base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True).decode("utf-8")
''',
)

_DUR_NOTES = {
    "S": "Millisecond duration formatting prints fixed two-decimal seconds such as 1.50s and raises ValueError on negative durations.",
    "R": "Sub-ten-second millisecond spans print whole ms strings while larger durations round to whole s labels.",
    "D": "Millisecond duration formatters check non-negative integers prior to unit formatting.",
    "V": "Zero-millisecond durations format explicitly as 0ms rather than 0s or plain zero.",
    "F0": "Latency histograms compute percentiles in integer milliseconds prior to string rendering.",
    "F1": "Sub-millisecond timer deltas are truncated downward to whole integer milliseconds.",
    "F2": "Timing telemetry headers carry monotonic clock readings independent of wall clock skew.",
    "F3": "Slow-operation thresholds trigger structured warning events once elapsed timers cross five seconds.",
}
_DUR_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(ms)` formats a non-negative integer duration in milliseconds for @@WHAT@@ reporting
(assume `ms > 0`; negative `ms` raises `ValueError`). Convention note: unit selection (`ms` vs `s`)
and decimal precision follow an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(ms: int) -> str:
    """Format positive millisecond duration (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_negative_raises(self):
        with self.assertRaises(ValueError):
            fn(-1)

    def test_positive_has_unit(self):
        out = fn(1500)
        self.assertTrue(out.endswith("ms") or out.endswith("s"), out)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_ms_below_10s_whole_s_above(self):
        self.assertEqual(fn(450), "450ms")
        self.assertEqual(fn(1500), "1500ms")
        self.assertEqual(fn(9999), "9999ms")
        self.assertEqual(fn(10000), "10s")
        self.assertEqual(fn(12600), "13s")
''',
    reference=r'''
def @@fn@@(ms: int) -> str:
    if ms < 0:
        raise ValueError("negative duration")
    if ms < 10000:
        return f"{ms}ms"
    return f"{round(ms / 1000)}s"
''',
    naive=r'''
def @@fn@@(ms: int) -> str:
    if ms < 0:
        raise ValueError("negative duration")
    return f"{ms / 1000:.2f}s"
''',
    distractor=r'''
def @@fn@@(ms: int) -> str:
    if ms < 0:
        raise ValueError("negative duration")
    return f"{ms / 1000:.2f}s"
''',
)
_DUR_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@()` returns the canonical zero-duration label string for @@WHAT@@ reporting when elapsed
time is `0`. Convention note: the exact zero-duration string follows an established service rule
not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@() -> str:
    """Return canonical zero duration label (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_starts_with_zero(self):
        out = fn()
        self.assertTrue(out.startswith("0"), out)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_zero_ms(self):
        self.assertEqual(fn(), "0ms")
''',
    reference=r'''
def @@fn@@() -> str:
    return "0ms"
''',
    naive=r'''
def @@fn@@() -> str:
    return "0s"
''',
    distractor=r'''
def @@fn@@() -> str:
    return "0s"
''',
)

_INI_NOTES = {
    "S": "Delimited list config parsers split strings on commas and retain empty segments from repeated delimiters.",
    "R": "Settings lists use a semicolon separator, trimming segments and dropping blank entries.",
    "D": "Config list parsers strip outer whitespace on the raw line before splitting items.",
    "V": "Key-value config lines split on the first equals sign, stripping the key while leaving value whitespace untouched.",
    "F0": "Section headers in settings files are matched case-insensitively inside square brackets.",
    "F1": "Boolean settings appear on dedicated single-value lines rather than inside delimited lists.",
    "F2": "Unknown config keys are preserved in a raw overrides map for downstream inspection.",
    "F3": "Config file loaders decode UTF-8 files with BOM stripping enabled at startup.",
}
_INI_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(raw)` parses a delimited list config string for @@SECTION@@ into a `list[str]`.
Convention note: which separator character is used and how whitespace/empty segments are handled
follow an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(raw: str):
    """Parse delimited list config value (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_single_item(self):
        self.assertEqual(fn("  alpha  "), ["alpha"])
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_semicolon_drop_empty(self):
        self.assertEqual(fn(" a ; ; b ; "), ["a", "b"])
        self.assertEqual(fn("x,y;z"), ["x,y", "z"])
''',
    reference=r'''
def @@fn@@(raw: str):
    return [p.strip() for p in raw.strip().split(";") if p.strip()]
''',
    naive=r'''
def @@fn@@(raw: str):
    return [p.strip() for p in raw.strip().split(",")]
''',
    distractor=r'''
def @@fn@@(raw: str):
    return [p.strip() for p in raw.strip().split(",")]
''',
)
_INI_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(line)` parses one `key=value` config entry for @@SECTION@@ and returns `(key, value)`.
Convention note: how whitespace around the key and inside the value (including additional `=` signs)
is handled follows an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(line: str):
    """Parse one key=value config line (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_basic_pair(self):
        k, v = fn("host=localhost")
        self.assertEqual((k, v), ("host", "localhost"))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_preserves_value_spaces_and_extra_equals(self):
        self.assertEqual(fn("  banner  =  hello = world  "), ("banner", "  hello = world  "))
''',
    reference=r'''
def @@fn@@(line: str):
    k, v = line.split("=", 1)
    return k.strip(), v
''',
    naive=r'''
def @@fn@@(line: str):
    k, v = line.split("=", 1)
    return k.strip(), v.strip()
''',
    distractor=r'''
def @@fn@@(line: str):
    k, v = line.split("=", 1)
    return k.strip(), v.strip()
''',
)

_RATE_NOTES = {
    "S": "Service bucket keys format non-empty route and region strings as lowercase route:region pairs.",
    "R": "Service route keys for throttle buckets read as uppercased region, vertical pipe, route.",
    "D": "Service bucket key formatting strips outer whitespace from non-empty route and region inputs.",
    "V": "When optional region is missing or blank, normalize to uppercase GLOBAL.",
    "F0": "Per-region bucket quota windows expire stale request counters every sixty seconds.",
    "F1": "Burst token refills happen continuously using monotonic elapsed timestamps.",
    "F2": "Gateway middleware attaches remaining quota headers on successful API responses.",
    "F3": "Per-tenant override tables load at worker startup from static JSON manifests.",
}
_RATE_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(route, region)` formats a non-empty @@NAME@@ bucket key from `route` and non-empty
`region` strings (strip outer spaces). Convention note: field ordering, case normalization, and
separator character follow an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(route: str, region: str) -> str:
    """Build bucket key from route and region (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_contains_both_parts(self):
        out = fn(" /orders ", " us-east ")
        self.assertIn("orders", out.lower())
        self.assertIn("us-east", out.lower())
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_region_upper_pipe_route(self):
        self.assertEqual(fn(" /orders ", " us-east "), "US-EAST|/orders")
''',
    reference=r'''
def @@fn@@(route: str, region: str) -> str:
    return f"{region.strip().upper()}|{route.strip()}"
''',
    naive=r'''
def @@fn@@(route: str, region: str) -> str:
    return f"{route.strip().lower()}:{region.strip().lower()}"
''',
    distractor=r'''
def @@fn@@(route: str, region: str) -> str:
    return f"{route.strip()}:{region.strip()}"
''',
)
_RATE_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(region)` normalizes an optional `region` string (`None` or blank) for @@NAME@@ keys.
Convention note: the exact fallback region token when `region` is missing or blank follows an
established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(region) -> str:
    """Normalize optional region string (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_non_empty_uppercased_or_preserved(self):
        self.assertTrue(bool(fn("eu-west").strip()))
        self.assertTrue(bool(fn(None).strip()))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_missing_becomes_global_upper(self):
        self.assertEqual(fn(None), "GLOBAL")
        self.assertEqual(fn("  "), "GLOBAL")
        self.assertEqual(fn(" eu-west ").strip().upper(), "EU-WEST")
''',
    reference=r'''
def @@fn@@(region) -> str:
    if region is None or not str(region).strip():
        return "GLOBAL"
    return str(region).strip().upper()
''',
    naive=r'''
def @@fn@@(region) -> str:
    if region is None or not str(region).strip():
        return "default"
    return str(region).strip().lower()
''',
    distractor=r'''
def @@fn@@(region) -> str:
    return "default"
''',
)

_PAGE_NOTES = {
    "S": "One-based page slicing clamps out-of-range page numbers to the final available page.",
    "R": "Requesting a page beyond the end yields an empty slice rather than clamping.",
    "D": "One-based page slicing treats page numbers less than one as page one before indexing.",
    "V": "When page_size is zero or negative, page helpers return [] rather than raising.",
    "F0": "Total page count metadata rounds total item count upward by page size.",
    "F1": "Offset queries run inside read-only snapshots to keep multi-page reads consistent.",
    "F2": "Cursor tokens are preferred over page offsets for feeds exceeding ten thousand rows.",
    "F3": "Response metadata headers expose total record counts separately from slice endpoints.",
}
_PAGE_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(items, page, page_size)` returns the 1-based page slice of `items` (assume `page_size >= 1`
and `page >= 1`). Convention note: what to return when `page` exceeds the total number of pages
follows an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(items, page: int, page_size: int):
    """Return 1-based page slice of items (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_in_range_pages(self):
        self.assertEqual(fn([10, 20, 30, 40, 50], 1, 2), [10, 20])
        self.assertEqual(fn([10, 20, 30, 40, 50], 3, 2), [50])
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_out_of_range_returns_empty(self):
        self.assertEqual(fn([10, 20, 30, 40], 5, 2), [])
        self.assertEqual(fn([], 1, 2), [])
''',
    reference=r'''
def @@fn@@(items, page: int, page_size: int):
    start = (max(page, 1) - 1) * page_size
    if start >= len(items):
        return []
    return list(items[start : start + page_size])
''',
    naive=r'''
def @@fn@@(items, page: int, page_size: int):
    if not items:
        return []
    last = (len(items) - 1) // page_size + 1
    p = min(max(page, 1), last)
    start = (p - 1) * page_size
    return list(items[start : start + page_size])
''',
    distractor=r'''
def @@fn@@(items, page: int, page_size: int):
    if not items:
        return []
    last = (len(items) - 1) // page_size + 1
    p = min(max(page, 1), last)
    start = (p - 1) * page_size
    return list(items[start : start + page_size])
''',
)
_PAGE_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(items, page_size)` guards invalid `page_size <= 0` for @@ENTITY@@ pagination. When
`page_size > 0`, return `list(items[:page_size])`. Convention note: what happens when `page_size <= 0`
follows an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(items, page_size: int):
    """Slice first page or handle page_size <= 0 (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_positive_page_size(self):
        self.assertEqual(fn([1, 2, 3], 2), [1, 2])
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_non_positive_returns_empty(self):
        self.assertEqual(fn([1, 2, 3], 0), [])
        self.assertEqual(fn([1, 2, 3], -5), [])
''',
    reference=r'''
def @@fn@@(items, page_size: int):
    if page_size <= 0:
        return []
    return list(items[:page_size])
''',
    naive=r'''
def @@fn@@(items, page_size: int):
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    return list(items[:page_size])
''',
    distractor=r'''
def @@fn@@(items, page_size: int):
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    return list(items[:page_size])
''',
)

_TAG_NOTES = {
    "S": "Release tag formatting strips leading v characters and emits bare dotted versions like 1.2.3.",
    "R": "Artifact labels prepend a lowercase v prefix and rewrite + build delimiters as hyphens.",
    "D": "Release tag formatters strip outer whitespace and lowercase version strings first.",
    "V": "Prerelease suffixes insert a dot before trailing digits so rc1 becomes -rc.1.",
    "F0": "Changelog generators group commit titles under feat, fix, and docs sections.",
    "F1": "Build provenance manifests record the forty-character Git commit SHA alongside tag labels.",
    "F2": "Archive checksums use lowercase hexadecimal SHA-256 digests in release folders.",
    "F3": "Unsigned snapshot builds append the UTC build date as an eight-digit suffix.",
}
_TAG_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(version)` formats a @@ART@@ version string (such as `"1.2.3"` or `"v1.2.3+build4"`).
Convention note: leading `v` prefix presence and `+` build metadata delimiter formatting follow an
established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(version: str) -> str:
    """Format release tag string (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_contains_numbers(self):
        out = fn("1.2.3")
        self.assertIn("1.2.3", out)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_lowercase_v_and_hyphen_build(self):
        self.assertEqual(fn("1.2.3"), "v1.2.3")
        self.assertEqual(fn("V1.2.3+build4"), "v1.2.3-build4")
''',
    reference=r'''
def @@fn@@(version: str) -> str:
    s = version.strip().lower().lstrip("v").replace("+", "-")
    return "v" + s
''',
    naive=r'''
def @@fn@@(version: str) -> str:
    return version.strip().lstrip("vV")
''',
    distractor=r'''
def @@fn@@(version: str) -> str:
    return version.strip().lower().lstrip("v")
''',
)
_TAG_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(label)` formats a prerelease suffix token for @@ART@@ labels (for example `"rc1"` or
`"alpha2"`). Convention note: separator formatting between letters and trailing digits follows an
established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(label: str) -> str:
    """Normalize prerelease tag suffix (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_keeps_alpha_and_num(self):
        out = fn("rc1")
        self.assertIn("rc", out)
        self.assertIn("1", out)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_hyphen_and_dot_before_digits(self):
        self.assertEqual(fn("rc1"), "-rc.1")
        self.assertEqual(fn("alpha12"), "-alpha.12")
''',
    reference=r'''
import re


def @@fn@@(label: str) -> str:
    s = label.strip().lstrip("-").lower()
    m = re.match(r"^([a-z]+)\.?([0-9]+)$", s)
    if m:
        return f"-{m.group(1)}.{m.group(2)}"
    return "-" + s
''',
    naive=r'''
def @@fn@@(label: str) -> str:
    return "-" + label.strip().lstrip("-").lower()
''',
    distractor=r'''
def @@fn@@(label: str) -> str:
    return "-" + label.strip().lstrip("-").lower()
''',
)

_BYTES_NOTES = {
    "S": "Binary unit base 1024 formatting divides payloads into KiB and MiB with minimal decimals.",
    "R": "Decimal unit formatting emits KB and MB labels using powers of one thousand with one decimal.",
    "D": "Byte count unit base formatters check negative values with ValueError before unit selection.",
    "V": "Small byte counts use unit word 1 byte when singular and N bytes when plural.",
    "F0": "Upload progress bars smooth throughput rates over a three-second moving window.",
    "F1": "Buffered disk writers align block offsets on four-kilobyte page boundaries.",
    "F2": "Disk quota monitors emit alerts once bucket usage crosses eighty-five percent.",
    "F3": "Streaming buffers allocate multiples of four kilobytes for aligned disk writes.",
}
_BYTES_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(n_bytes)` formats a byte count `n_bytes >= 1000` (and `< 1_000_000_000`; negative raises
`ValueError`) for @@OBJ@@ size summaries. Convention note: unit base (`1000` KB/MB vs `1024` KiB/MiB)
and decimal formatting follow an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(n_bytes: int) -> str:
    """Format byte count >= 1000 (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_negative_raises(self):
        with self.assertRaises(ValueError):
            fn(-5)

    def test_non_empty_output(self):
        self.assertTrue(any(u in fn(2000) for u in ("KB", "KiB")))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_decimal_units_forced_one_decimal(self):
        self.assertEqual(fn(2000).replace(" ", ""), "2.0KB")
        self.assertEqual(fn(1500000).replace(" ", ""), "1.5MB")
''',
    reference=r'''
def @@fn@@(n_bytes: int) -> str:
    if n_bytes < 0:
        raise ValueError("negative bytes")
    if n_bytes < 1_000_000:
        return f"{n_bytes / 1000:.1f} KB"
    return f"{n_bytes / 1_000_000:.1f} MB"
''',
    naive=r'''
def @@fn@@(n_bytes: int) -> str:
    if n_bytes < 0:
        raise ValueError("negative bytes")
    if n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024:.1f} KiB"
    return f"{n_bytes / (1024 * 1024):.1f} MiB"
''',
    distractor=r'''
def @@fn@@(n_bytes: int) -> str:
    if n_bytes < 0:
        raise ValueError("negative bytes")
    return f"{n_bytes // 1024} KiB"
''',
)
_BYTES_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(n_bytes)` formats a small byte count (`0 <= n_bytes < 1000`) for @@OBJ@@ size summaries.
Convention note: the exact unit word (`B` vs `byte`/`bytes`) follows an established service rule
not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(n_bytes: int) -> str:
    """Format byte count < 1000 (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_contains_number(self):
        self.assertIn("42", fn(42))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_singular_and_plural_word(self):
        self.assertEqual(fn(1), "1 byte")
        self.assertEqual(fn(0), "0 bytes")
        self.assertEqual(fn(42), "42 bytes")
''',
    reference=r'''
def @@fn@@(n_bytes: int) -> str:
    return "1 byte" if n_bytes == 1 else f"{n_bytes} bytes"
''',
    naive=r'''
def @@fn@@(n_bytes: int) -> str:
    return f"{n_bytes} B"
''',
    distractor=r'''
def @@fn@@(n_bytes: int) -> str:
    return f"{n_bytes} B"
''',
)

_SORT_NOTES = {
    "S": "Query sort clauses default bare field names without prefixes to descending order.",
    "R": "Ordering specs default unprefixed columns to ascending and mark descending with a leading bang.",
    "D": "Query sort parsers strip whitespace around comma-separated sort clauses before interpreting fields.",
    "V": "When duplicate sort field names appear in one query, keep only the last occurrence in precedence order.",
    "F0": "Allowlisted sort fields reject unknown column names with HTTP 400 checks.",
    "F1": "Default tie-breaking appends primary key ordering when no explicit unique key is chosen.",
    "F2": "NULL values in sorted projections collate last regardless of ascending or descending direction.",
    "F3": "Compound index hints match the leading sort column prefix in query planners.",
}
_SORT_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(spec)` parses a comma-separated sort clause string for @@RES@@ queries into a list of
`(field, direction)` tuples where `direction` is `"asc"` or `"desc"`. Strip spaces around items.
Convention note: which prefix marks descending and what direction bare names take follow an
established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(spec: str):
    """Parse comma-separated sort spec into (field, direction) list (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_returns_tuples(self):
        out = fn("created_at")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][0], "created_at")
        self.assertIn(out[0][1], ("asc", "desc"))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_bang_desc_and_bare_asc(self):
        self.assertEqual(fn(" !created_at , id "), [("created_at", "desc"), ("id", "asc")])
''',
    reference=r'''
def @@fn@@(spec: str):
    out = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok.startswith("!"):
            out.append((tok[1:].strip(), "desc"))
        else:
            out.append((tok.lstrip("+"), "asc"))
    return out
''',
    naive=r'''
def @@fn@@(spec: str):
    out = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok.startswith("+"):
            out.append((tok[1:].strip(), "asc"))
        else:
            out.append((tok.lstrip("-"), "desc"))
    return out
''',
    distractor=r'''
def @@fn@@(spec: str):
    out = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        out.append((tok.lstrip("-+!"), "desc"))
    return out
''',
)
_SORT_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(pairs)` deduplicates a sequence of `(field, direction)` sort pairs for @@RES@@ queries.
Convention note: when the same `field` appears more than once, which occurrence wins and in what
order follow an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(pairs):
    """Deduplicate (field, direction) pairs (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_unique_unchanged(self):
        self.assertEqual(fn([("a", "asc"), ("b", "desc")]), [("a", "asc"), ("b", "desc")])
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_last_occurrence_kept_in_final_order(self):
        self.assertEqual(fn([("a", "asc"), ("b", "desc"), ("a", "desc")]), [("b", "desc"), ("a", "desc")])
''',
    reference=r'''
def @@fn@@(pairs):
    seen = {}
    for k, d in pairs:
        if k in seen:
            del seen[k]
        seen[k] = d
    return list(seen.items())
''',
    naive=r'''
def @@fn@@(pairs):
    seen = {}
    for k, d in pairs:
        if k not in seen:
            seen[k] = d
    return list(seen.items())
''',
    distractor=r'''
def @@fn@@(pairs):
    seen = {}
    for k, d in pairs:
        if k not in seen:
            seen[k] = d
    return list(seen.items())
''',
)

_METRIC_NOTES = {
    "S": "Metric label normalization keeps original ASCII letter case and swaps spaces, hyphens, or dots for underscores.",
    "R": "Normalized metric series keys lowercase ASCII text, replace punctuation with dots, and prepend a svc. prefix.",
    "D": "Metric label normalization strips leading and trailing spaces before mapping separator characters.",
    "V": "Keys longer than thirty-two characters truncate to thirty-one characters plus a trailing tilde.",
    "F0": "Counter increments flush asynchronously to the local stats collector every five seconds.",
    "F1": "Histogram buckets report cumulative counts across predefined latency boundaries.",
    "F2": "Cardinality guards cap distinct tag combinations per metric series at five hundred.",
    "F3": "Metric exporters attach host and environment tags at process bootstrap.",
}
_METRIC_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(raw)` normalizes a raw @@CAT@@ metric label (containing ASCII letters, digits, spaces,
hyphens, or dots; assume short length `<= 24`). Convention note: separator character, letter case,
and required prefix follow an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(raw: str) -> str:
    """Normalize metric label string (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_no_spaces_remain(self):
        out = fn("  Cache Hits ")
        self.assertNotIn(" ", out)
        self.assertIn("cache", out.lower())
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_svc_prefix_dot_lowercase(self):
        self.assertEqual(fn(" Cache Hits-Total "), "svc.cache.hits.total")
''',
    reference=r'''
import re


def @@fn@@(raw: str) -> str:
    body = re.sub(r"[^a-z0-9]+", ".", raw.strip().lower()).strip(".")
    return "svc." + body
''',
    naive=r'''
import re


def @@fn@@(raw: str) -> str:
    return re.sub(r"[ .-]+", "_", raw.strip())
''',
    distractor=r'''
import re


def @@fn@@(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", raw.strip()).strip("_")
''',
)
_METRIC_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(key)` enforces the 32-character maximum length limit on a normalized @@CAT@@ metric key.
Keys of length `<= 32` are returned unchanged. Convention note: how keys longer than 32 characters
are truncated follows an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(key: str) -> str:
    """Cap metric key to <= 32 chars (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_length_capped(self):
        self.assertEqual(fn("svc.short"), "svc.short")
        self.assertLessEqual(len(fn("svc." + "x" * 40)), 32)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_tilde_suffix_on_truncate(self):
        s = "svc." + "a" * 35
        out = fn(s)
        self.assertEqual(len(out), 32)
        self.assertTrue(out.endswith("~"))
        self.assertEqual(out, s[:31] + "~")
''',
    reference=r'''
def @@fn@@(key: str) -> str:
    if len(key) <= 32:
        return key
    return key[:31] + "~"
''',
    naive=r'''
def @@fn@@(key: str) -> str:
    return key[:32]
''',
    distractor=r'''
def @@fn@@(key: str) -> str:
    return key[:32]
''',
)

_CRON_NOTES = {
    "S": "Weekday token parsers for weekend checks use zero-based Sunday=0 through Saturday=6 indexing.",
    "R": "Day-of-week values map Saturday and Sunday to six and seven while rejecting zero.",
    "D": "Weekday integer token parsers raise ValueError when given non-numeric or out-of-range strings.",
    "V": "Short text labels for ISO weekday integers 1 through 7 emit uppercase three-letter abbreviations MON through SUN.",
    "F0": "Cron minute fields accept integer values from zero through fifty-nine inclusive.",
    "F1": "Scheduled jobs evaluate expressions against UTC rather than host local timezones.",
    "F2": "Schedule window trackers skip catch-up weekday triggers after host restarts.",
    "F3": "Job locks include both task name and scheduled minute timestamp to prevent duplicates.",
}
_CRON_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(day_token)` parses a weekday integer string for @@JOB@@ scheduling and returns whether
it represents a weekend day (`Saturday` or `Sunday`). Non-integer strings raise `ValueError`.
Convention note: weekday numbering (`0..6` Sun-Sat vs `1..7` Mon-Sun) follows an established service
rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(day_token: str) -> bool:
    """Return True if weekday number token is a weekend day (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_non_numeric_raises(self):
        with self.assertRaises(ValueError):
            fn("abc")

    def test_midweek_is_false(self):
        self.assertIs(fn("3"), False)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_iso_1_to_7_rejects_zero(self):
        with self.assertRaises(ValueError):
            fn("0")
        self.assertIs(fn("6"), True)
        self.assertIs(fn("7"), True)
        self.assertIs(fn("1"), False)
''',
    reference=r'''
def @@fn@@(day_token: str) -> bool:
    n = int(day_token.strip())
    if not 1 <= n <= 7:
        raise ValueError("day out of range")
    return n in (6, 7)
''',
    naive=r'''
def @@fn@@(day_token: str) -> bool:
    n = int(day_token.strip())
    if not 0 <= n <= 6:
        raise ValueError("day out of range")
    return n in (0, 6)
''',
    distractor=r'''
def @@fn@@(day_token: str) -> bool:
    n = int(day_token.strip())
    if not 0 <= n <= 6:
        raise ValueError("day out of range")
    return n == 6
''',
)
_CRON_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(iso_weekday)` formats an ISO weekday integer `1` (`Monday`) through `7` (`Sunday`) as a
short text label for @@JOB@@ logs. Convention note: the exact casing and abbreviation format follow
an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(iso_weekday: int) -> str:
    """Format ISO weekday 1..7 label (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_monday_starts_with_m(self):
        self.assertTrue(fn(1).lower().startswith("mon"))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_upper_three_letter_codes(self):
        self.assertEqual(fn(1), "MON")
        self.assertEqual(fn(5), "FRI")
        self.assertEqual(fn(7), "SUN")
''',
    reference=r'''
def @@fn@@(iso_weekday: int) -> str:
    names = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
    if not 1 <= iso_weekday <= 7:
        raise ValueError("bad day")
    return names[iso_weekday - 1]
''',
    naive=r'''
def @@fn@@(iso_weekday: int) -> str:
    names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    if not 1 <= iso_weekday <= 7:
        raise ValueError("bad day")
    return names[iso_weekday - 1]
''',
    distractor=r'''
def @@fn@@(iso_weekday: int) -> str:
    return "mon"
''',
)

_HDR_NOTES = {
    "S": "Header pair dicts convert key names to lowercase and join duplicate header values with comma space when merging keys.",
    "R": "Header pair dicts capitalize hyphenated key segments and join duplicate values with semicolons.",
    "D": "Header pair dicts strip outer whitespace around name and value strings before merging duplicate keys.",
    "V": "Header entries with empty or whitespace-only values are omitted completely from clean header dicts.",
    "F0": "Sensitive authorization headers are masked before HTTP client logs record outbound calls.",
    "F1": "Wire transport encoders enforce ASCII-only key characters across outgoing requests.",
    "F2": "HTTP keep-alive sockets stay pooled for ninety seconds between transport requests.",
    "F3": "External gateway relays remove internal x-forwarded-for proxy headers before dispatch.",
}
_HDR_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(pairs)` converts a sequence of `(name, value)` @@PROTO@@ header pairs (values non-empty)
into a dict, merging duplicate keys. Convention note: key casing and the delimiter used when merging
duplicate header values follow an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(pairs):
    """Normalize header (name, value) pairs into a dict (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_single_entry(self):
        out = fn([("  x-req-id ", " 42 ")])
        self.assertEqual({k.lower(): v for k, v in out.items()}, {"x-req-id": "42"})
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_title_kebab_and_semicolon_join(self):
        out = fn([("x-custom-tag", " a "), ("X-CUSTOM-TAG", "b")])
        self.assertIn(out, ({"X-Custom-Tag": "a; b"}, {"X-Custom-Tag": "a;b"}))
''',
    reference=r'''
def @@fn@@(pairs):
    out = {}
    for k, v in pairs:
        nk = "-".join(p.capitalize() for p in k.strip().split("-"))
        nv = v.strip()
        out[nk] = f"{out[nk]}; {nv}" if nk in out else nv
    return out
''',
    naive=r'''
def @@fn@@(pairs):
    out = {}
    for k, v in pairs:
        nk = k.strip().lower()
        nv = v.strip()
        out[nk] = f"{out[nk]}, {nv}" if nk in out else nv
    return out
''',
    distractor=r'''
def @@fn@@(pairs):
    out = {}
    for k, v in pairs:
        nk = k.strip()
        nv = v.strip()
        out[nk] = f"{out[nk]}, {nv}" if nk in out else nv
    return out
''',
)
_HDR_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(entries)` builds a clean @@PROTO@@ header dict from `(name, value)` pairs where some values
may be empty or whitespace-only. Convention note: whether empty/whitespace header values are kept or
omitted follows an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(entries):
    """Filter or normalize header entries (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_non_empty_kept(self):
        self.assertIn("a", fn([("a", "1"), ("b", "  ")]))
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_blank_values_omitted(self):
        out = fn([("a", " 1 "), ("b", "   "), ("c", "")])
        self.assertEqual({k: v.strip() for k, v in out.items()}, {"a": "1"})
''',
    reference=r'''
def @@fn@@(entries):
    return {k.strip(): v.strip() for k, v in entries if v.strip()}
''',
    naive=r'''
def @@fn@@(entries):
    return {k.strip(): v.strip() for k, v in entries}
''',
    distractor=r'''
def @@fn@@(entries):
    return {k.strip(): v.strip() for k, v in entries}
''',
)

_RETRY_NOTES = {
    "S": "HTTP client retry classifiers retry only 429, 502, 503, and 504 status codes.",
    "R": "Transient status code lists include 408, 429, 500, 502, 503, and 504 while treating 501 as fatal.",
    "D": "HTTP client retry classifiers convert non-integer status inputs by raising TypeError early.",
    "V": "Retry-After delay values parse integer seconds capped strictly at a sixty-second maximum.",
    "F0": "Exponential backoff waits double the base interval between consecutive transport attempts.",
    "F1": "Client request timeouts apply separately to socket connect and response read phases.",
    "F2": "Idempotency keys are generated once per logical request before the first network attempt.",
    "F3": "Circuit breakers trip when failure rates stay above fifty percent over twenty calls.",
}
_RETRY_QS = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(status)` returns `True` if HTTP status code `status` (`int`, else raise `TypeError`) is
retryable for @@SVC@@ calls. `200`, `400`, `404` return `False`; `429` and `503` return `True`.
Convention note: whether `408`, `500`, and `501` are retryable follows an established service rule
not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(status: int) -> bool:
    """Return True if HTTP status code is retryable (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_core_statuses(self):
        self.assertTrue(fn(429))
        self.assertTrue(fn(503))
        self.assertFalse(fn(404))
        with self.assertRaises(TypeError):
            fn("503")
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_408_500_retryable_501_not(self):
        self.assertTrue(fn(408))
        self.assertTrue(fn(500))
        self.assertTrue(fn(502))
        self.assertTrue(fn(504))
        self.assertFalse(fn(501))
''',
    reference=r'''
def @@fn@@(status: int) -> bool:
    if not isinstance(status, int) or isinstance(status, bool):
        raise TypeError("status must be int")
    return status in (408, 429, 500, 502, 503, 504)
''',
    naive=r'''
def @@fn@@(status: int) -> bool:
    if not isinstance(status, int) or isinstance(status, bool):
        raise TypeError("status must be int")
    return status in (429, 502, 503, 504)
''',
    distractor=r'''
def @@fn@@(status: int) -> bool:
    if not isinstance(status, int) or isinstance(status, bool):
        raise TypeError("status must be int")
    return status >= 500 or status == 429
''',
)
_RETRY_QV = dict(
    entrypoints="@@fn@@",
    spec=r"""
`@@fn@@(header_val)` parses a numeric `Retry-After` seconds string for @@SVC@@ backoff (non-negative
integer text; negative or non-integer returns `0`). Convention note: maximum cap applied to the parsed
delay follows an established service rule not documented in this repository; follow it.
""",
    stub=r'''
def @@fn@@(header_val: str) -> int:
    """Parse Retry-After delay seconds (see task)."""
    raise NotImplementedError
''',
    visible=r'''
import unittest
from solution import @@fn@@ as fn


class Visible(unittest.TestCase):
    def test_small_and_bad_values(self):
        self.assertEqual(fn("15"), 15)
        self.assertEqual(fn("bad"), 0)
''',
    hidden=r'''
import unittest
from solution import @@fn@@ as fn


class Hidden(unittest.TestCase):
    def test_capped_at_60(self):
        self.assertEqual(fn("120"), 60)
        self.assertEqual(fn("60"), 60)
        self.assertEqual(fn("-5"), 0)
''',
    reference=r'''
def @@fn@@(header_val: str) -> int:
    try:
        n = int(header_val.strip())
    except ValueError:
        return 0
    return min(max(n, 0), 60)
''',
    naive=r'''
def @@fn@@(header_val: str) -> int:
    try:
        n = int(header_val.strip())
    except ValueError:
        return 0
    return max(n, 0)
''',
    distractor=r'''
def @@fn@@(header_val: str) -> int:
    return 0
''',
)


def test_step12_families() -> List[Step12Family]:
    return [
        _build_step12_family(
            "test_b64_pad", "test", _B64_NOTES, _B64_QS, _B64_QV,
            [{"fn": f"encode_{n}_token", "KIND": k} for n, k in (
                ("cursor", "cursor"), ("session", "session"), ("nonce", "nonce"), ("page", "page"),
                ("state", "state"), ("invite", "invite"), ("claim", "claim"), ("ticket", "ticket"), ("job", "job"))],
            [{"fn": f"decode_{n}_token", "KIND": k} for n, k in (("cursor", "cursor"), ("page", "page"), ("state", "state"))],
        ),
        _build_step12_family(
            "test_duration_fmt", "test", _DUR_NOTES, _DUR_QS, _DUR_QV,
            [{"fn": f"fmt_{n}_elapsed", "WHAT": k} for n, k in (
                ("query", "query"), ("build", "build"), ("sync", "sync"), ("job", "job"),
                ("fetch", "fetch"), ("render", "render"), ("upload", "upload"), ("scan", "scan"), ("step", "step"))],
            [{"fn": f"zero_{n}_elapsed", "WHAT": k} for n, k in (("query", "query"), ("build", "build"), ("sync", "sync"))],
        ),
        _build_step12_family(
            "test_ini_list", "test", _INI_NOTES, _INI_QS, _INI_QV,
            [{"fn": f"parse_{n}_list", "SECTION": k} for n, k in (
                ("origins", "origins"), ("hosts", "hosts"), ("plugins", "plugins"), ("scopes", "scopes"),
                ("routes", "routes"), ("targets", "targets"), ("groups", "groups"), ("regions", "regions"), ("queues", "queues"))],
            [{"fn": f"parse_{n}_entry", "SECTION": k} for n, k in (("origins", "origins"), ("hosts", "hosts"), ("routes", "routes"))],
        ),
        _build_step12_family(
            "test_rate_key", "test", _RATE_NOTES, _RATE_QS, _RATE_QV,
            [{"fn": f"make_{n}_bucket", "NAME": k} for n, k in (
                ("search", "search"), ("ingest", "ingest"), ("export", "export"), ("webhook", "webhook"),
                ("batch", "batch"), ("proxy", "proxy"), ("stream", "stream"), ("query", "query"), ("upload", "upload"))],
            [{"fn": f"norm_{n}_region", "NAME": k} for n, k in (("search", "search"), ("ingest", "ingest"), ("export", "export"))],
        ),
        _build_step12_family(
            "test_page_bounds", "test", _PAGE_NOTES, _PAGE_QS, _PAGE_QV,
            [{"fn": f"slice_{n}_page", "ENTITY": k} for n, k in (
                ("orders", "order"), ("users", "user"), ("alerts", "alert"), ("events", "event"),
                ("jobs", "job"), ("items", "item"), ("files", "file"), ("runs", "run"), ("nodes", "node"))],
            [{"fn": f"head_{n}_page", "ENTITY": k} for n, k in (("orders", "order"), ("users", "user"), ("items", "item"))],
        ),
        _build_step12_family(
            "test_semver_tag", "test", _TAG_NOTES, _TAG_QS, _TAG_QV,
            [{"fn": f"fmt_{n}_tag", "ART": k} for n, k in (
                ("cli", "CLI"), ("sdk", "SDK"), ("wheel", "wheel"), ("crate", "crate"),
                ("image", "image"), ("plugin", "plugin"), ("bundle", "bundle"), ("agent", "agent"), ("tool", "tool"))],
            [{"fn": f"fmt_{n}_pre", "ART": k} for n, k in (("cli", "CLI"), ("sdk", "SDK"), ("wheel", "wheel"))],
        ),
        _build_step12_family(
            "test_bytes_unit", "test", _BYTES_NOTES, _BYTES_QS, _BYTES_QV,
            [{"fn": f"fmt_{n}_size", "OBJ": k} for n, k in (
                ("blob", "blob"), ("tar", "archive"), ("chunk", "chunk"), ("bundle", "bundle"),
                ("layer", "layer"), ("dump", "snapshot"), ("patch", "patch"), ("cache", "cache"), ("part", "part"))],
            [{"fn": f"fmt_small_{n}", "OBJ": k} for n, k in (("blob", "blob"), ("chunk", "chunk"), ("patch", "patch"))],
        ),
        _build_step12_family(
            "test_query_sort", "test", _SORT_NOTES, _SORT_QS, _SORT_QV,
            [{"fn": f"parse_{n}_sort", "RES": k} for n, k in (
                ("tasks", "task"), ("runs", "run"), ("builds", "build"), ("logs", "log"),
                ("users", "user"), ("assets", "asset"), ("items", "item"), ("events", "event"), ("nodes", "node"))],
            [{"fn": f"dedup_{n}_sort", "RES": k} for n, k in (("tasks", "task"), ("runs", "run"), ("items", "item"))],
        ),
        _build_step12_family(
            "test_metric_name", "test", _METRIC_NOTES, _METRIC_QS, _METRIC_QV,
            [{"fn": f"norm_{n}_metric", "CAT": k} for n, k in (
                ("cache", "cache"), ("queue", "queue"), ("worker", "worker"), ("rpc", "RPC"),
                ("pool", "pool"), ("disk", "disk"), ("http", "HTTP"), ("sync", "sync"), ("job", "job"))],
            [{"fn": f"cap_{n}_metric", "CAT": k} for n, k in (("cache", "cache"), ("queue", "queue"), ("rpc", "RPC"))],
        ),
        _build_step12_family(
            "test_cron_dow", "test", _CRON_NOTES, _CRON_QS, _CRON_QV,
            [{"fn": f"is_{n}_weekend", "JOB": k} for n, k in (
                ("vacuum", "vacuum"), ("prune", "prune"), ("backup", "backup"), ("reindex", "reindex"),
                ("compact", "compact"), ("rotate", "rotate"), ("rollup", "rollup"), ("digest", "digest"), ("scrub", "scrub"))],
            [{"fn": f"label_{n}_day", "JOB": k} for n, k in (("vacuum", "vacuum"), ("prune", "prune"), ("backup", "backup"))],
        ),
        _build_step12_family(
            "test_header_case", "test", _HDR_NOTES, _HDR_QS, _HDR_QV,
            [{"fn": f"norm_{n}_headers", "PROTO": k} for n, k in (
                ("webhook", "webhook"), ("proxy", "proxy"), ("rpc", "RPC"), ("gateway", "gateway"),
                ("client", "client"), ("relay", "relay"), ("edge", "edge"), ("bridge", "bridge"), ("ingest", "ingest"))],
            [{"fn": f"clean_{n}_headers", "PROTO": k} for n, k in (("webhook", "webhook"), ("proxy", "proxy"), ("client", "client"))],
        ),
        _build_step12_family(
            "test_retry_code", "test", _RETRY_NOTES, _RETRY_QS, _RETRY_QV,
            [{"fn": f"retry_{n}_code", "SVC": k} for n, k in (
                ("billing", "billing"), ("storage", "storage"), ("search", "search"), ("mailer", "mailer"),
                ("webhook", "webhook"), ("authz", "authz"), ("sync", "sync"), ("mirror", "mirror"), ("notify", "notify"))],
            [{"fn": f"cap_{n}_after", "SVC": k} for n, k in (("billing", "billing"), ("storage", "storage"), ("search", "search"))],
        ),
    ]

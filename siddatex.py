#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# Original prompt (user):
# "New project: From sidpivot_output.csv (header row), extract mm/yy dates from
#  OCR text. Use LEFT anchors (user-provided) and an optional RIGHT anchor of the
#  form S.nnn (with OCR errors). LEFT anchor is primary: missing RIGHT anchor must
#  NOT cause the search to fail. Build step-by-step. We are now implementing Step 3:
#  - Build segments for every LEFT hit (bounded if RIGHT found, fallback otherwise)
#  - Extract mm/yy-like dates from each segment as accurately as reasonably possible
#  - Output extracted (SID + date + metadata) and a review CSV for ambiguous/missing cases
#  - Use existing pathchooser.py for consistent interactive file selection/UI."
#
# Request date: 2026-01-11
# Updates:
#   2026-01-13: add hard year bounds + QC reason for out-of-range candidates
#   2026-01-13: add date-format prompt (mm/yy, mm/dd/yy, mm/dd/yyyy, etc.)
#   2026-01-19: CHANGE OUTPUT LOGIC (aggregation by SID)
#       - Primary extracted output is now ONE ROW PER SID:
#           1) earliest date found (yyyy-mm)
#           2) latest date found (yyyy-mm)
#           3) total UNIQUE dates found
#       - Duplicates collapse (e.g., 10/19, 10/19, 10/19 => unique count = 1)
#       - SIDs with no dates are still written with blank earliest/latest and count=0
#
# How to run:
#   1) Put this script in the SAME directory as pathchooser.py
#   2) Run:
#        python3 siddatex.py
#
# Language: Python 3
# Dependencies:
#   - Python standard library only
#   - Local helper module: pathchooser.py (tab-completion + validation)
#
# Notes:
#   - This script assumes the input CSV has a header row.
#   - Column selection is 1-based for user friendliness.
#   - Matching/extraction primarily uses a "compressed" representation of each cell
#     (uppercase, punctuation removed, spaces removed), because OCR often breaks
#     dates like "09/14" into variants like "0914", "09|14", "09114", etc.
#   - Date-format prompt controls how we interpret digit runs. We still only OUTPUT
#     month+year (ISO yyyy-mm) and ignore day (for now), even if the format includes day.
# ---------------------------------------------------------------------------

import csv
import os
import re
import sys
import logging
import traceback
from datetime import datetime
from typing import List, Tuple, Optional, Set, Dict, Any

from pathchooser import choose_file, choose_new_file  # your existing UI


# =============================================================================
# Logging helpers (Step 0 instrumentation)
# =============================================================================

def setup_file_logger(log_path: str) -> logging.Logger:
    """
    Create and configure a file logger for this run.

    - Logs go ONLY to the file (no console handler added here).
    - We create/overwrite the log file each run.
    - The logger is returned and should be passed into other functions so future
      "newer code in later steps" can continue logging to the same file.
    """
    logger = logging.getLogger("siddatex")
    logger.setLevel(logging.INFO)

    # Avoid duplicating handlers if main() is ever called more than once.
    logger.handlers.clear()

    # Ensure the parent directory exists.
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh.setFormatter(formatter)

    logger.addHandler(fh)
    return logger


def log_kv(logger: logging.Logger, key: str, value: str) -> None:
    """Small helper to consistently format key/value pairs in the log."""
    logger.info(f"{key}: {value}")


# =============================================================================
# Normalization helpers
# =============================================================================

# Keep only A–Z and digits; everything else becomes a space (OCR punctuation noise).
_PUNCT_TO_SPACE = re.compile(r"[^A-Z0-9]+")
_WS = re.compile(r"\s+")


def normalize_for_matching(s: str) -> Tuple[str, str]:
    """
    Normalize a string for robust matching.

    Returns:
      - token_norm: uppercase, punctuation -> spaces, whitespace collapsed
      - compressed: token_norm with spaces removed

    Example:
      "CELDT Listening/Spea 09/14 S.123"
        token_norm  -> "CELDT LISTENING SPEA 09 14 S 123"
        compressed  -> "CELDTLISTENINGSPEA0914S123"
    """
    up = (s or "").upper()
    token_norm = _PUNCT_TO_SPACE.sub(" ", up)
    token_norm = _WS.sub(" ", token_norm).strip()
    compressed = token_norm.replace(" ", "")
    return token_norm, compressed


# =============================================================================
# LEFT anchors (user provided)
# =============================================================================

def compile_left_anchors(lines: List[str]) -> List[dict]:
    """
    Convert user-provided anchor phrases into normalized records.

    Record keys:
      - raw: original anchor text
      - token_norm: normalized token form
      - compressed: token_norm with spaces removed
    """
    anchors: List[dict] = []
    for line in lines:
        raw = line.strip()
        if not raw:
            continue

        token_norm, compressed = normalize_for_matching(raw)
        if not token_norm or not compressed:
            continue

        anchors.append(
            {
                "raw": raw,
                "token_norm": token_norm,
                "compressed": compressed,
            }
        )
    return anchors


def find_all_substring_positions(haystack: str, needle: str) -> List[int]:
    """Return all start positions of 'needle' within 'haystack' (including overlaps)."""
    if not needle:
        return []
    positions: List[int] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + 1
    return positions


def find_left_anchor_hits_in_cell(cell_compressed: str, anchors: List[dict]) -> List[dict]:
    """
    Find positional LEFT-anchor hits in a cell using compressed substring search.

    Returns list of hits:
      { "anchor_raw": str, "anchor_len": int, "pos": int }
    """
    hits: List[dict] = []
    for a in anchors:
        a_comp = a["compressed"]
        for pos in find_all_substring_positions(cell_compressed, a_comp):
            hits.append(
                {
                    "anchor_raw": a["raw"],
                    "anchor_len": len(a_comp),
                    "pos": pos,
                }
            )

    # Sort by position; for ties, prefer longer anchors first
    hits.sort(key=lambda h: (h["pos"], -h["anchor_len"]))

    # De-overlap: if multiple anchors start at same pos, keep only the longest
    deduped: List[dict] = []
    last_pos: Optional[int] = None
    for h in hits:
        if last_pos is not None and h["pos"] == last_pos:
            continue
        deduped.append(h)
        last_pos = h["pos"]

    return deduped


# =============================================================================
# RIGHT anchors (S.nnn with OCR tolerance)
# =============================================================================

# In compressed text, punctuation is gone, so:
#   "S.123" / "S-123" / "S 123" -> "S123"
# We'll allow:
#   - S occasionally OCR'd as 5 (optional)
#   - digits occasionally contain O/I/L from OCR
_RIGHT_ANCHOR_RE = re.compile(r"(S|5)([0-9OIL]{3,4})")


def normalize_ocr_digits(s: str) -> str:
    """
    Normalize common OCR confusions inside digit-like strings.
    Conservative mappings:
      O -> 0
      I -> 1
      L -> 1
    """
    return (
        s.replace("O", "0")
         .replace("I", "1")
         .replace("L", "1")
    )


def find_right_anchor_hits_in_cell(cell_compressed: str) -> List[dict]:
    """
    Find RIGHT-anchor hits in compressed cell text.

    Returns list of hits:
      { "pos": int, "digits_norm": str }
    """
    hits: List[dict] = []
    for m in _RIGHT_ANCHOR_RE.finditer(cell_compressed):
        digits_raw = m.group(2)
        digits_norm = normalize_ocr_digits(digits_raw)
        if not digits_norm.isdigit():
            continue
        hits.append({"pos": m.start(), "digits_norm": digits_norm})

    hits.sort(key=lambda h: h["pos"])
    return hits


# =============================================================================
# Segment building: LEFT primary, RIGHT optional
# =============================================================================

def nearest_right_after(left_pos: int, right_hits: List[dict], max_segment_len: int) -> Optional[dict]:
    """
    Return the nearest right hit after left_pos within max_segment_len, else None.
    right_hits must be sorted by pos.
    """
    for rh in right_hits:
        rpos = rh["pos"]
        if rpos <= left_pos:
            continue
        if (rpos - left_pos) > max_segment_len:
            return None  # sorted => any further will be too far
        return rh
    return None


def build_segments_for_cell(
    cell_compressed: str,
    left_hits: List[dict],
    right_hits: List[dict],
    max_segment_len: int,
    fallback_window_len: int,
) -> List[dict]:
    """
    For EACH left hit, build a segment:
      - bounded: left_pos -> right_pos (if right exists within max_segment_len)
      - fallback: left_pos -> left_pos + fallback_window_len (if no right)

    Returns list of segments:
      {
        "segment_type": "bounded" | "fallback",
        "left_anchor_raw": str,
        "left_pos": int,
        "right_digits_norm": Optional[str],
        "right_pos": Optional[int],
        "distance": Optional[int],
        "segment_text": str,  # compressed
      }
    """
    segments: List[dict] = []
    n = len(cell_compressed)

    for lh in left_hits:
        lpos = lh["pos"]
        rh = nearest_right_after(lpos, right_hits, max_segment_len)

        if rh is not None:
            rpos = rh["pos"]
            seg = cell_compressed[lpos:rpos]
            segments.append(
                {
                    "segment_type": "bounded",
                    "left_anchor_raw": lh["anchor_raw"],
                    "left_pos": lpos,
                    "right_digits_norm": rh["digits_norm"],
                    "right_pos": rpos,
                    "distance": rpos - lpos,
                    "segment_text": seg,
                }
            )
        else:
            end = min(lpos + fallback_window_len, n)
            seg = cell_compressed[lpos:end]
            segments.append(
                {
                    "segment_type": "fallback",
                    "left_anchor_raw": lh["anchor_raw"],
                    "left_pos": lpos,
                    "right_digits_norm": None,
                    "right_pos": None,
                    "distance": None,
                    "segment_text": seg,
                }
            )

    return segments


# =============================================================================
# Date format parsing (NEW)
# =============================================================================

_ALLOWED_FMT_RE = re.compile(r"^[mdy/]+$")


def parse_date_format(fmt_raw: str) -> Dict[str, Any]:
    """
    Parse a user-entered format like:
      - mm/yy
      - mm/dd/yy
      - mm/dd/yyyy
      - m/d/yy (allowed; less common)

    Validation rules (as requested):
      - Only symbols allowed: m, d, y, /
      - Must contain at least one month part and at least one year part
      - Parts are separated by '/'
      - Each part must be all the same letter (e.g., 'mm', 'dd', 'yyyy'), length 1..4
      - Only ONE month part and ONE year part allowed
      - Year part length must be 2 or 4

    Returns a spec dict containing:
      - fmt_norm: normalized format string (lower, no spaces)
      - parts: list of (char, length)
      - total_len: total digit count expected
      - month_slice: (start, end)
      - year_slice: (start, end)
      - year_len: 2 or 4
    """
    fmt = (fmt_raw or "").strip().lower().replace(" ", "")
    if not fmt:
        raise ValueError("Format cannot be empty.")

    if not _ALLOWED_FMT_RE.fullmatch(fmt):
        raise ValueError("Format may only contain m, d, y, and /.")

    parts_raw = fmt.split("/")
    if any(p == "" for p in parts_raw):
        raise ValueError("Format cannot start/end with '/' or contain '//'.")

    parts: List[Tuple[str, int]] = []
    for p in parts_raw:
        ch = p[0]
        if ch not in ("m", "d", "y"):
            raise ValueError("Format parts must be made of m, d, or y.")
        if any(c != ch for c in p):
            raise ValueError("Each format part must repeat a single letter (e.g., 'mm', 'dd', 'yyyy').")
        if not (1 <= len(p) <= 4):
            raise ValueError("Each format part must be 1 to 4 characters long.")
        parts.append((ch, len(p)))

    month_idxs = [i for i, (ch, _) in enumerate(parts) if ch == "m"]
    year_idxs = [i for i, (ch, _) in enumerate(parts) if ch == "y"]

    if len(month_idxs) != 1:
        raise ValueError("Format must contain exactly one month part (m or mm).")
    if len(year_idxs) != 1:
        raise ValueError("Format must contain exactly one year part (yy or yyyy).")

    year_len = parts[year_idxs[0]][1]
    if year_len not in (2, 4):
        raise ValueError("Year part must be 'yy' or 'yyyy'.")

    # Build digit slices
    offsets: List[int] = [0]
    for _, ln in parts:
        offsets.append(offsets[-1] + ln)

    def part_slice(part_index: int) -> Tuple[int, int]:
        return offsets[part_index], offsets[part_index + 1]

    m_slice = part_slice(month_idxs[0])
    y_slice = part_slice(year_idxs[0])

    spec = {
        "fmt_norm": fmt,
        "parts": parts,
        "total_len": offsets[-1],
        "month_slice": m_slice,
        "year_slice": y_slice,
        "year_len": year_len,
    }
    return spec


# =============================================================================
# Date extraction (Step 3) with OCR tolerance + hard year bounds + format parsing
# =============================================================================

def is_valid_month(mm: int) -> bool:
    return 1 <= mm <= 12


def yy_to_year_full(yy: int, century_base: int) -> int:
    """Convert 2-digit year to full year using a century base (predictable)."""
    return century_base + yy


def extract_candidates_for_expected_len(digits: str, expected_len: int) -> List[dict]:
    """
    Given a digit string, generate candidate substrings of length expected_len using
    OCR-tolerant strategies:

      - exact match (len == expected_len): direct
      - extra digit (len == expected_len + 1): drop one digit (penalty 15)
      - longer run (len > expected_len): slide windows of expected_len (penalty 10)

    Returns list of:
      { "raw": <substring>, "method": <str>, "penalty": <int> }
    """
    out: List[dict] = []
    n = len(digits)

    if n == expected_len:
        out.append({"raw": digits, "method": f"direct{expected_len}", "penalty": 0})
        return out

    if n == expected_len + 1:
        for i in range(n):
            sub = digits[:i] + digits[i + 1:]
            if len(sub) == expected_len:
                out.append({"raw": sub, "method": f"drop1@{i}", "penalty": 15})
        return out

    if n > expected_len:
        # slide windows across the run
        for i in range(0, n - expected_len + 1):
            sub = digits[i:i + expected_len]
            out.append({"raw": sub, "method": f"window{expected_len}@{i}", "penalty": 10})
        return out

    return out


def parse_month_year_from_digits_by_format(
    digits: str,
    fmt_spec: Dict[str, Any],
    century_base: int,
) -> Tuple[int, int]:
    """
    Extract (month, full_year) from a digit string that matches fmt_spec.total_len.

    Day (d) is ignored (for now), but it still affects digit positioning.

    Raises ValueError if parsing fails.
    """
    expected_len = fmt_spec["total_len"]
    if len(digits) != expected_len:
        raise ValueError("digits length does not match expected_len")

    ms, me = fmt_spec["month_slice"]
    ys, ye = fmt_spec["year_slice"]

    mm_s = digits[ms:me]
    yy_s = digits[ys:ye]

    mm = int(mm_s)
    if fmt_spec["year_len"] == 2:
        yy = int(yy_s)
        year_full = yy_to_year_full(yy, century_base)
    else:
        year_full = int(yy_s)

    return mm, year_full


def extract_dates_from_segment(
    segment_text: str,
    segment_type: str,
    century_base: int,
    min_year: int,
    max_year: int,
    fmt_spec: Dict[str, Any],
) -> Tuple[List[dict], bool, List[str]]:
    """
    Extract month/year candidates from a segment (compressed text), according to a user
    date format (mm/yy, mm/dd/yy, mm/dd/yyyy, ...), with OCR tolerance and hard year bounds.

    Returns:
      - results: surviving candidates after year filtering
      - had_structural_candidates: True if any candidates had a valid month+year parse
        BEFORE year bounds were applied
      - rejected_mm_yy: list of MM/YY strings that were structurally valid but rejected
        solely due to year bounds
    """
    expected_len = int(fmt_spec["total_len"])

    # We search digit runs likely to contain the expected length, plus a little slack.
    # Slack helps catch OCR extra digits.
    # Example:
    #   mm/yy => expected_len 4, so look for 4..6
    #   mm/dd/yy => expected_len 6, so look for 6..8
    #   mm/dd/yyyy => expected_len 8, so look for 8..10
    min_run = expected_len
    max_run = expected_len + 2
    digit_run_re = re.compile(rf"\d{{{min_run},{max_run}}}")

    results: List[dict] = []
    seen: Set[Tuple[int, int]] = set()  # (month, year_full)

    had_structural_candidates = False
    rejected_mm_yy_set: Set[str] = set()

    for m in digit_run_re.finditer(segment_text):
        run = m.group(0)

        for cand in extract_candidates_for_expected_len(run, expected_len):
            raw = cand["raw"]
            method = cand["method"]
            penalty = cand["penalty"]

            try:
                mm, year_full = parse_month_year_from_digits_by_format(
                    digits=raw,
                    fmt_spec=fmt_spec,
                    century_base=century_base,
                )
            except Exception:
                continue

            if not is_valid_month(mm):
                continue

            # Structurally valid: we successfully parsed month+year and month is in range.
            had_structural_candidates = True

            # Hard year bounds
            if year_full < min_year or year_full > max_year:
                rejected_mm_yy_set.add(f"{mm:02d}/{year_full % 100:02d}")
                continue

            key = (mm, year_full)
            if key in seen:
                continue
            seen.add(key)

            # Keep legacy mm/yy display (2-digit) even if input was yyyy.
            mm_yy = f"{mm:02d}/{year_full % 100:02d}"
            iso_ym = f"{year_full:04d}-{mm:02d}"

            results.append(
                {
                    "mm": mm,
                    "year_full": year_full,
                    "mm_yy": mm_yy,
                    "iso_ym": iso_ym,
                    "method": method,
                    "penalty": penalty,
                }
            )

    results.sort(key=lambda r: (r["year_full"], r["mm"]))
    rejected_mm_yy = sorted(rejected_mm_yy_set)
    return results, had_structural_candidates, rejected_mm_yy


def compute_confidence(segment_type: str, penalty: int) -> int:
    """
    Simple confidence scoring (0..100), intentionally easy to reason about.

    Base:
      - bounded segment: 90
      - fallback segment: 75

    Then subtract penalty for OCR repair heuristics.

    NOTE: With aggregated-by-SID primary output, we currently don't write per-date
    confidence to the primary CSV. This function is kept (and still useful for QC
    / future enhancements).
    """
    base = 90 if segment_type == "bounded" else 75
    score = base - penalty
    return max(0, min(100, score))


# =============================================================================
# Prompts (logging all user inputs)
# =============================================================================

def prompt_int(logger: logging.Logger, prompt: str, min_value: int, max_value: int) -> int:
    """Prompt repeatedly until the user enters a valid integer in [min_value, max_value]."""
    while True:
        s = input(prompt).strip()
        logger.info(f"USER_INPUT | prompt_int | prompt={prompt!r} | raw={s!r}")
        try:
            v = int(s)
        except ValueError:
            print(f"Please enter a number between {min_value} and {max_value}.\n")
            logger.info("USER_INPUT_RESULT | prompt_int | invalid=non_integer")
            continue
        if v < min_value or v > max_value:
            print(f"Please enter a number between {min_value} and {max_value}.\n")
            logger.info("USER_INPUT_RESULT | prompt_int | invalid=out_of_range")
            continue
        logger.info(f"USER_INPUT_RESULT | prompt_int | accepted={v}")
        return v


def prompt_int_default(
    logger: logging.Logger,
    prompt: str,
    default: int,
    min_value: int,
    max_value: int
) -> int:
    """Prompt repeatedly until user enters empty (accept default) or valid int in range."""
    while True:
        s = input(prompt).strip()
        logger.info(f"USER_INPUT | prompt_int_default | prompt={prompt!r} | raw={s!r}")
        if s == "":
            logger.info(f"USER_INPUT_RESULT | prompt_int_default | accepted_default={default}")
            return default
        try:
            v = int(s)
        except ValueError:
            print(f"Please enter a number between {min_value} and {max_value}, or press Enter for default.\n")
            logger.info("USER_INPUT_RESULT | prompt_int_default | invalid=non_integer")
            continue
        if v < min_value or v > max_value:
            print(f"Please enter a number between {min_value} and {max_value}, or press Enter for default.\n")
            logger.info("USER_INPUT_RESULT | prompt_int_default | invalid=out_of_range")
            continue
        logger.info(f"USER_INPUT_RESULT | prompt_int_default | accepted={v}")
        return v


def prompt_scan_columns(logger: logging.Logger, num_cols: int, sid_col_1based: int) -> List[int]:
    """
    Prompt the user for which columns to scan for OCR text.

    Default behavior:
      - scan all columns EXCEPT the SID column
    Custom behavior:
      - user enters a comma-separated list of 1-based column numbers
    """
    default_cols = [i for i in range(1, num_cols + 1) if i != sid_col_1based]
    preview = ", ".join(str(c) for c in default_cols[:12])
    if len(default_cols) > 12:
        preview += ", ..."

    prompt_text = (
        f"\nColumns to scan (1–{num_cols}).\n"
        f"Hit Enter to scan all except SID column ({sid_col_1based}).\n"
        f"Otherwise enter comma-separated column numbers.\n"
        f"Default: {preview}\n"
        f"Your choice: "
    )

    while True:
        s = input(prompt_text).strip()
        logger.info(f"USER_INPUT | prompt_scan_columns | raw={s!r}")

        if not s:
            cols_0based = [c - 1 for c in default_cols]
            logger.info(f"USER_INPUT_RESULT | prompt_scan_columns | accepted_default_1based={default_cols}")
            return cols_0based

        parts = [p.strip() for p in s.split(",") if p.strip()]
        try:
            cols_1based = [int(p) for p in parts]
        except ValueError:
            print("Invalid input. Example: 2, 3, 7\n")
            logger.info("USER_INPUT_RESULT | prompt_scan_columns | invalid=non_integer")
            continue

        bad = [c for c in cols_1based if c < 1 or c > num_cols]
        if bad:
            print(f"Invalid column numbers: {bad}\n")
            logger.info(f"USER_INPUT_RESULT | prompt_scan_columns | invalid=out_of_range | bad={bad}")
            continue

        if sid_col_1based in cols_1based:
            print("Do not include the SID column in scan columns.\n")
            logger.info("USER_INPUT_RESULT | prompt_scan_columns | invalid=included_sid_col")
            continue

        # Deduplicate while preserving order
        seen = set()
        cols_0based: List[int] = []
        cols_1based_deduped: List[int] = []
        for c in cols_1based:
            if c not in seen:
                seen.add(c)
                cols_1based_deduped.append(c)
                cols_0based.append(c - 1)

        logger.info(f"USER_INPUT_RESULT | prompt_scan_columns | accepted_1based={cols_1based_deduped}")
        return cols_0based


def prompt_multiline_left_anchors(logger: logging.Logger) -> List[str]:
    """Collect LEFT anchor phrases from the user, one per line, until a blank line."""
    print("\nPaste LEFT anchor phrases, one per line. Blank line to finish.")
    print("Examples:")
    print("  CELDT Listening")
    print("  CELDT Listening/Speaking")
    print("  CELDT ListeningSpeaking")
    print("  CELDT Listening/Spea\n")

    lines: List[str] = []
    while True:
        line = input("> ")
        logger.info(f"USER_INPUT | left_anchor_line | raw={line!r}")
        if not line.strip():
            logger.info(f"USER_INPUT_RESULT | left_anchor_lines | count={len(lines)}")
            break
        lines.append(line.rstrip("\n"))
    return lines


def prompt_accept_default_or_choose(
    logger: logging.Logger,
    default_path: str,
    kind_label: str
) -> str:
    """
    Output helper:
      - Offer a default path.
      - If user presses Enter, accept it.
      - If user types 'c' (or anything non-empty), open the interactive chooser.
    """
    print(f"\nDefault {kind_label} output path:")
    print(f"  {default_path}")
    choice = input("Press Enter to accept, or type 'c' to choose a different path: ").strip().lower()
    logger.info(f"USER_INPUT | output_path_choice | kind={kind_label!r} | raw={choice!r} | default={default_path!r}")

    if choice == "":
        try:
            os.makedirs(os.path.dirname(default_path), exist_ok=True)
        except Exception as e:
            logger.error(f"ERROR creating output directory for default path: {default_path} | {e}")
            logger.error(traceback.format_exc())
            print(f"Error creating output directory for '{default_path}': {e}")
            sys.exit(1)

        logger.info(f"USER_INPUT_RESULT | output_path_choice | kind={kind_label!r} | accepted_default={default_path!r}")
        return default_path

    chosen = choose_new_file(
        prompt=f"Select {kind_label} output CSV path: ",
        required_ext=".csv",
        create_missing_parent=True,
    )
    logger.info(f"USER_INPUT_RESULT | output_path_choice | kind={kind_label!r} | chosen={chosen!r}")
    return chosen


def prompt_date_format(logger: logging.Logger) -> Dict[str, Any]:
    """
    Prompt for date format to search for, with strict validation:
      - Only m, d, y, /
      - Must include month and year
      - Year is yy or yyyy
      - Examples: mm/yy, mm/dd/yy, mm/dd/yyyy
    """
    print("\nDate format to search for (only m, d, y, and / are allowed).")
    print("Examples:")
    print("  mm/yy")
    print("  mm/dd/yy")
    print("  mm/dd/yyyy")
    print("Note: We still only OUTPUT month+year (ISO yyyy-mm). Day is ignored for now.\n")

    while True:
        s = input("Enter date format (Hit Enter for default mm/yy): ").strip()
        logger.info(f"USER_INPUT | date_format | raw={s!r}")

        if s == "":
            s = "mm/yy"
            logger.info("USER_INPUT_RESULT | date_format | accepted_default='mm/yy'")

        try:
            spec = parse_date_format(s)
        except Exception as e:
            print(f"Invalid format: {e}\n")
            logger.info(f"USER_INPUT_RESULT | date_format | invalid | error={str(e)!r}")
            continue

        logger.info(
            "USER_INPUT_RESULT | date_format | accepted | "
            f"fmt_norm={spec['fmt_norm']!r} | parts={spec['parts']!r} | total_len={spec['total_len']}"
        )
        return spec


# =============================================================================
# CSV reading + header display
# =============================================================================

def read_csv_with_header(path: str) -> Tuple[List[str], List[List[str]]]:
    """Read a CSV file into memory; require header + at least one data row."""
    with open(path, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError("CSV must contain a header row and at least one data row.")
    return rows[0], rows[1:]


def display_headers(header: List[str]) -> None:
    """Print the header row with 1-based indices."""
    print("\nDetected CSV headers:")
    for idx, name in enumerate(header, start=1):
        label = name.strip() if name.strip() else "<empty>"
        print(f"[{idx}] {label}")
    print("")


# =============================================================================
# Step 3: build segments + extract dates + write outputs
# =============================================================================

def step3_extract_and_write(
    logger: logging.Logger,
    header: List[str],
    data_rows: List[List[str]],
    sid_col_idx: int,
    scan_col_idxs: List[int],
    anchors: List[dict],
    max_segment_len: int,
    fallback_window_len: int,
    century_base: int,
    min_year: int,
    max_year: int,
    fmt_spec: Dict[str, Any],
    out_extracted_csv: str,
    out_review_csv: str,
) -> None:
    """
    For each scanned cell:
      - normalize -> compressed
      - find LEFT hits
      - find RIGHT hits
      - build segments for every LEFT hit (bounded/fallback)
      - extract dates from each segment using format + year bounds

    Outputs:
      1) extracted rows: ONE ROW PER SID (earliest yyyy-mm, latest yyyy-mm, unique count)
         - duplicates collapse via a set per SID
         - SIDs with no dates are still written with blank earliest/latest and count=0
      2) review rows for segments that had 0 dates OR >1 dates OR were fallback,
         with special QC reason for year-bound filtering:
           - all_candidates_out_of_range
    """
    extracted_header = [
        "SID",
        "earliest_date_iso_ym",
        "latest_date_iso_ym",
        "unique_date_count",
    ]

    review_header = [
        "SID",
        "left_anchor",
        "segment_type",
        "right_anchor_digits",
        "reason",
        "num_date_candidates",
        "candidates_mm_yy",
        "source_row_number",
        "source_col_number",
        "source_col_name",
        "segment_compressed",
    ]

    # Summary counters
    total_data_rows = 0
    total_cells_scanned = 0
    total_left_hits = 0
    total_segments = 0

    segments_with_0_dates = 0
    segments_with_1_date = 0
    segments_with_multi_dates = 0

    extracted_rows_written = 0  # now equals number of SIDs written
    review_rows_written = 0

    # Year-bounds instrumentation
    segments_with_all_candidates_out_of_range = 0
    total_candidates_rejected_by_year_bounds = 0  # unique MM/YY list length per segment, summed

    # Per-anchor hit counts
    per_anchor_left_hits = {a["raw"]: 0 for a in anchors}

    # Aggregation: per SID -> set of ISO dates (yyyy-mm)
    # Using yyyy-mm means min()/max() are chronologically correct lexicographically.
    per_sid_dates: Dict[str, Set[str]] = {}

    logger.info("RUN_START | step3_extract_and_write")
    log_kv(logger, "out_extracted_csv", out_extracted_csv)
    log_kv(logger, "out_review_csv", out_review_csv)
    log_kv(logger, "max_segment_len", str(max_segment_len))
    log_kv(logger, "fallback_window_len", str(fallback_window_len))
    log_kv(logger, "century_base", str(century_base))
    log_kv(logger, "min_year", str(min_year))
    log_kv(logger, "max_year", str(max_year))
    log_kv(logger, "date_format", fmt_spec["fmt_norm"])
    log_kv(logger, "date_format_total_len", str(fmt_spec["total_len"]))
    log_kv(logger, "num_anchors", str(len(anchors)))

    with open(out_extracted_csv, "w", newline="", encoding="utf-8") as f_out, open(
        out_review_csv, "w", newline="", encoding="utf-8"
    ) as f_rev:
        w_out = csv.writer(f_out)
        w_rev = csv.writer(f_rev)
        w_out.writerow(extracted_header)
        w_rev.writerow(review_header)

        # Enumerate data rows; the real CSV line number is +2 because header row is line 1
        for row_idx_1based_in_file, row in enumerate(data_rows, start=2):
            total_data_rows += 1

            sid = row[sid_col_idx].strip() if sid_col_idx < len(row) else ""
            if not sid:
                sid = ""

            # Ensure EVERY SID appears in the aggregated output (even if no dates are ever found)
            per_sid_dates.setdefault(sid, set())

            for cidx in scan_col_idxs:
                if cidx >= len(row):
                    continue

                cell = row[cidx]
                if not cell or not cell.strip():
                    continue

                total_cells_scanned += 1
                _, cell_compressed = normalize_for_matching(cell)

                left_hits = find_left_anchor_hits_in_cell(cell_compressed, anchors)
                if not left_hits:
                    continue

                for h in left_hits:
                    if h["anchor_raw"] in per_anchor_left_hits:
                        per_anchor_left_hits[h["anchor_raw"]] += 1

                right_hits = find_right_anchor_hits_in_cell(cell_compressed)
                total_left_hits += len(left_hits)

                segments = build_segments_for_cell(
                    cell_compressed=cell_compressed,
                    left_hits=left_hits,
                    right_hits=right_hits,
                    max_segment_len=max_segment_len,
                    fallback_window_len=fallback_window_len,
                )
                total_segments += len(segments)

                col_num_1based = cidx + 1
                col_name = (
                    header[cidx].strip()
                    if cidx < len(header) and header[cidx].strip()
                    else f"COL_{col_num_1based}"
                )

                for seg in segments:
                    seg_type = seg["segment_type"]
                    left_anchor_raw = seg["left_anchor_raw"]
                    right_digits = seg["right_digits_norm"] or ""
                    seg_text = seg["segment_text"]

                    candidates, had_structural, rejected_mm_yy = extract_dates_from_segment(
                        segment_text=seg_text,
                        segment_type=seg_type,
                        century_base=century_base,
                        min_year=min_year,
                        max_year=max_year,
                        fmt_spec=fmt_spec,
                    )

                    total_candidates_rejected_by_year_bounds += len(rejected_mm_yy)

                    if len(candidates) == 0:
                        segments_with_0_dates += 1

                        if had_structural and rejected_mm_yy:
                            segments_with_all_candidates_out_of_range += 1
                            reason = "all_candidates_out_of_range"
                            cand_list = ",".join(rejected_mm_yy)
                            num_cands = len(rejected_mm_yy)
                        else:
                            reason = "no_date_found"
                            cand_list = ""
                            num_cands = 0

                        w_rev.writerow(
                            [
                                sid,
                                left_anchor_raw,
                                seg_type,
                                right_digits,
                                reason,
                                num_cands,
                                cand_list,
                                row_idx_1based_in_file,
                                col_num_1based,
                                col_name,
                                seg_text,
                            ]
                        )
                        review_rows_written += 1
                        continue

                    if len(candidates) == 1:
                        segments_with_1_date += 1
                    else:
                        segments_with_multi_dates += 1

                    # Aggregate unique dates per SID
                    for cand in candidates:
                        per_sid_dates.setdefault(sid, set()).add(cand["iso_ym"])

                    needs_review = (len(candidates) != 1) or (seg_type == "fallback")
                    if needs_review:
                        cand_list = ",".join([c["mm_yy"] for c in candidates])
                        reason = "multiple_dates" if len(candidates) > 1 else "fallback_segment"
                        w_rev.writerow(
                            [
                                sid,
                                left_anchor_raw,
                                seg_type,
                                right_digits,
                                reason,
                                len(candidates),
                                cand_list,
                                row_idx_1based_in_file,
                                col_num_1based,
                                col_name,
                                seg_text,
                            ]
                        )
                        review_rows_written += 1

        # After scanning everything: write ONE row per SID (including blanks for no dates)
        for sid_key in sorted(per_sid_dates.keys()):
            dates = per_sid_dates[sid_key]
            if dates:
                earliest = min(dates)
                latest = max(dates)
                count = len(dates)
            else:
                earliest = ""
                latest = ""
                count = 0

            w_out.writerow([sid_key, earliest, latest, count])
            extracted_rows_written += 1

    # Console summary
    print("\n--- Step 3 summary: Date extraction ---")
    print(f"Data rows processed: {total_data_rows}")
    print(f"Cells scanned (non-empty): {total_cells_scanned}")
    print(f"LEFT hits found: {total_left_hits}")
    print(f"Segments built (one per LEFT hit): {total_segments}")
    print("")
    print(f"Segments with 0 dates:     {segments_with_0_dates}")
    print(f"Segments with 1 date:      {segments_with_1_date}")
    print(f"Segments with >1 dates:    {segments_with_multi_dates}")
    print(f"Segments all out of range: {segments_with_all_candidates_out_of_range}")
    print("")
    print(f"Extracted rows written (one per SID): {extracted_rows_written}")
    print(f"Review rows written:                  {review_rows_written}")
    print("")
    print(f"Century base used for YY -> YYYY (only if format has 'yy'): {century_base}")
    print(f"Valid year bounds: {min_year}–{max_year}")
    print(f"Date format searched: {fmt_spec['fmt_norm']} (expected digits: {fmt_spec['total_len']})")
    print(f"Total rejected-by-year candidates (unique per segment): {total_candidates_rejected_by_year_bounds}")
    print(f"Output extracted CSV: {out_extracted_csv}")
    print(f"Output review CSV:    {out_review_csv}")
    print("\nDone.")

    # Log summary
    logger.info("RUN_SUMMARY | step3_extract_and_write")
    log_kv(logger, "data_rows_processed", str(total_data_rows))
    log_kv(logger, "cells_scanned_non_empty", str(total_cells_scanned))
    log_kv(logger, "left_hits_found_total", str(total_left_hits))
    log_kv(logger, "segments_built_total", str(total_segments))
    log_kv(logger, "segments_with_0_dates", str(segments_with_0_dates))
    log_kv(logger, "segments_with_1_date", str(segments_with_1_date))
    log_kv(logger, "segments_with_multi_dates", str(segments_with_multi_dates))
    log_kv(logger, "segments_all_candidates_out_of_range", str(segments_with_all_candidates_out_of_range))
    log_kv(logger, "rejected_by_year_candidates_unique_per_segment", str(total_candidates_rejected_by_year_bounds))
    log_kv(logger, "extracted_rows_written_one_per_sid", str(extracted_rows_written))
    log_kv(logger, "review_rows_written", str(review_rows_written))

    logger.info("PER_ANCHOR_LEFT_HITS_BEGIN")
    for anchor_raw, count in sorted(per_anchor_left_hits.items(), key=lambda kv: (-kv[1], kv[0])):
        logger.info(f"PER_ANCHOR_LEFT_HIT | anchor={anchor_raw!r} | hits={count}")
    logger.info("PER_ANCHOR_LEFT_HITS_END")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    """
    Main entry point.

    Logging note:
      The logfile must be created in the SAME directory as the PRIMARY output CSV,
      so we finalize the log path after the primary output path is chosen.
    """
    print("Step 3: Build segments (LEFT-first) and extract dates to CSV outputs.")
    print("Primary output is aggregated by SID: earliest yyyy-mm, latest yyyy-mm, unique date count.")

    ts = datetime.now().strftime("%Y%m%d-%H%M")

    # Input selection
    csv_path = choose_file(prompt="Select input CSV: ", required_ext=".csv")

    # Default output directory: one directory up from input CSV dir
    input_dir = os.path.dirname(os.path.abspath(csv_path))
    parent_dir = os.path.dirname(input_dir)
    default_out_dir = os.path.join(parent_dir, "siddatex_output")

    try:
        os.makedirs(default_out_dir, exist_ok=True)
    except Exception as e:
        print(f"Error creating default output directory '{default_out_dir}': {e}")
        sys.exit(1)

    default_extracted_path = os.path.join(default_out_dir, f"{ts}.csv")
    default_review_path = os.path.join(default_out_dir, f"{ts}.qc.csv")

    print("\nNow choose output files.")
    print(f"Default output directory (auto-created if missing): {default_out_dir}")

    placeholder_logger = logging.getLogger("siddatex_placeholder")
    placeholder_logger.handlers.clear()
    placeholder_logger.addHandler(logging.NullHandler())

    out_extracted = prompt_accept_default_or_choose(
        logger=placeholder_logger,
        default_path=default_extracted_path,
        kind_label="extracted (primary)",
    )
    out_review = prompt_accept_default_or_choose(
        logger=placeholder_logger,
        default_path=default_review_path,
        kind_label="review (QC)",
    )

    # Set up logfile beside PRIMARY output
    out_dir_actual = os.path.dirname(os.path.abspath(out_extracted))
    log_path = os.path.join(out_dir_actual, f"{ts}.log")
    logger = setup_file_logger(log_path)

    logger.info("RUN_CONTEXT_BEGIN")
    log_kv(logger, "timestamp_token", ts)
    log_kv(logger, "input_csv", os.path.abspath(csv_path))
    log_kv(logger, "default_output_dir", default_out_dir)
    log_kv(logger, "primary_output_csv", os.path.abspath(out_extracted))
    log_kv(logger, "qc_output_csv", os.path.abspath(out_review))
    log_kv(logger, "log_file", os.path.abspath(log_path))
    logger.info("RUN_CONTEXT_END")

    # Read CSV
    try:
        header, data_rows = read_csv_with_header(csv_path)
    except Exception as e:
        logger.error(f"ERROR reading CSV: {e}")
        logger.error(traceback.format_exc())
        print(f"Error reading CSV: {e}")
        sys.exit(1)

    logger.info("CSV_HEADERS_BEGIN")
    for idx, name in enumerate(header, start=1):
        label = name.strip() if name.strip() else "<empty>"
        logger.info(f"HEADER | col={idx} | name={label!r}")
    logger.info("CSV_HEADERS_END")

    num_cols = len(header)
    display_headers(header)

    # Column selection
    sid_col_1based = prompt_int(logger, f"Enter SID column number (1–{num_cols}): ", 1, num_cols)
    sid_col_idx = sid_col_1based - 1
    scan_col_idxs = prompt_scan_columns(logger, num_cols, sid_col_1based)

    logger.info("USER_SELECTIONS_BEGIN")
    log_kv(logger, "sid_col_1based", str(sid_col_1based))
    log_kv(logger, "scan_cols_1based", ",".join(str(i + 1) for i in scan_col_idxs))
    logger.info("USER_SELECTIONS_END")

    # Anchors
    left_anchor_lines = prompt_multiline_left_anchors(logger)
    if not left_anchor_lines:
        logger.error("ERROR: No LEFT anchors entered. Exiting.")
        print("No LEFT anchors entered. Step 3 requires at least one LEFT anchor.")
        sys.exit(1)

    anchors = compile_left_anchors(left_anchor_lines)
    if not anchors:
        logger.error("ERROR: LEFT anchors could not be parsed into usable values. Exiting.")
        print("LEFT anchors could not be parsed into usable values.")
        sys.exit(1)

    logger.info("LEFT_ANCHORS_PARSED_BEGIN")
    for a in anchors:
        logger.info(f"LEFT_ANCHOR | raw={a['raw']!r} | token_norm={a['token_norm']!r} | compressed={a['compressed']!r}")
    logger.info("LEFT_ANCHORS_PARSED_END")

    # Segment parameters
    max_segment_len = prompt_int_default(
        logger=logger,
        prompt="\nMax segment length (compressed chars) to treat RIGHT anchor as matching. "
               "Hit Enter for default 30: ",
        default=30,
        min_value=5,
        max_value=200,
    )

    fallback_window_len = prompt_int_default(
        logger=logger,
        prompt="Fallback window length after LEFT when RIGHT is missing. "
               "Hit Enter for default 25: ",
        default=25,
        min_value=5,
        max_value=200,
    )

    # Date format
    fmt_spec = prompt_date_format(logger)

    # Year handling (century base + hard bounds)
    century_base = prompt_int_default(
        logger=logger,
        prompt="\nCentury base for converting YY->YYYY (e.g., 2000 means 14->2014). "
               "Hit Enter for default 2000: ",
        default=2000,
        min_value=1800,
        max_value=2200,
    )

    min_year = prompt_int_default(
        logger=logger,
        prompt="\nMinimum valid year (YYYY). Hit Enter for default 2000: ",
        default=2000,
        min_value=1800,
        max_value=2200,
    )

    max_year = prompt_int_default(
        logger=logger,
        prompt="Maximum valid year (YYYY). Hit Enter for default 2018: ",
        default=2018,
        min_value=min_year,
        max_value=2200,
    )

    logger.info("PARAMETERS_BEGIN")
    log_kv(logger, "max_segment_len", str(max_segment_len))
    log_kv(logger, "fallback_window_len", str(fallback_window_len))
    log_kv(logger, "date_format", fmt_spec["fmt_norm"])
    log_kv(logger, "date_format_total_len", str(fmt_spec["total_len"]))
    log_kv(logger, "century_base", str(century_base))
    log_kv(logger, "min_year", str(min_year))
    log_kv(logger, "max_year", str(max_year))
    logger.info("PARAMETERS_END")

    # Run extraction
    try:
        step3_extract_and_write(
            logger=logger,
            header=header,
            data_rows=data_rows,
            sid_col_idx=sid_col_idx,
            scan_col_idxs=scan_col_idxs,
            anchors=anchors,
            max_segment_len=max_segment_len,
            fallback_window_len=fallback_window_len,
            century_base=century_base,
            min_year=min_year,
            max_year=max_year,
            fmt_spec=fmt_spec,
            out_extracted_csv=out_extracted,
            out_review_csv=out_review,
        )
    except Exception as e:
        logger.error(f"UNHANDLED_ERROR during extraction: {e}")
        logger.error(traceback.format_exc())
        print(f"Unexpected error during extraction: {e}")
        print("See log file for details:")
        print(f"  {log_path}")
        sys.exit(1)

    print("Log file written to:")
    print(f"  {log_path}")
    logger.info("RUN_COMPLETE")


if __name__ == "__main__":
    main()


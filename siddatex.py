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
#   - Date extraction works primarily on a "compressed" representation of each cell
#     (uppercase, punctuation removed, spaces removed), because OCR often breaks "09/14"
#     into variants like "0914", "09|14", "09114", etc.
#
# Updates requested by user on 2026-01-11:
#   (A) Output handling:
#       - Default output dir: "siddatex_output" located ONE directory up from the input CSV.
#         If missing, create it automatically.
#       - Default primary output filename:  yyyymmdd-hhmm.csv
#       - Default QC output filename:       yyyymmdd-hhmm.qc.csv
#       - User may override both output paths.
#
#   (B) Step 0 instrumentation / logging:
#       - Create a log file in the SAME directory as the PRIMARY output CSV.
#       - Log filename format: yyyymmdd-hhmm.log (same timestamp base as outputs).
#       - Log ALL pertinent information:
#           * selected input CSV path
#           * detected headers
#           * ALL user inputs (including retries where practical)
#           * chosen output file paths
#           * summary metrics + counters
#           * any errors/exceptions (with tracebacks)
#       - Keep logging extensible so future steps can add more information easily.
# ---------------------------------------------------------------------------

import csv
import os
import re
import sys
import logging
import traceback
from datetime import datetime
from typing import List, Tuple, Optional, Set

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

    # Important: avoid duplicating handlers if main() is ever called more than once.
    # Clear existing handlers so we don't double-log.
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
    """
    Return all start positions of 'needle' within 'haystack' (including overlaps).
    """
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
# Date extraction (Step 3)
# =============================================================================

_DIGIT_RUN_RE = re.compile(r"\d{4,6}")  # likely "0914", maybe "09114", sometimes longer


def is_valid_mm_yy(mm: int, yy: int) -> bool:
    """
    Validate mm/yy at a basic level:
      - month 1..12
      - year 0..99
    """
    return 1 <= mm <= 12 and 0 <= yy <= 99


def yy_to_year_full(yy: int, century_base: int) -> int:
    """
    Convert a 2-digit year to a full year using a century base (e.g., 2000 -> 2014).
    This is intentionally simple and predictable.
    """
    return century_base + yy


def extract_mm_yy_candidates_from_digits(digits: str) -> List[dict]:
    """
    Given a digit string length 4..6, generate candidate MMYY parses.

    We handle:
      - length 4: direct MMYY
      - length 5: try deleting one digit (OCR extra digit) -> 4-digit MMYY
      - length 6: try all 4-digit windows within it

    Returns candidates:
      {
        "mm": int,
        "yy": int,
        "raw": str,       # the raw digits we used (after any deletion/window)
        "method": str,    # "direct4" | "drop1" | "window4"
        "penalty": int,   # penalty points for confidence scoring
      }
    """
    out: List[dict] = []

    if len(digits) == 4:
        mm = int(digits[0:2])
        yy = int(digits[2:4])
        out.append({"mm": mm, "yy": yy, "raw": digits, "method": "direct4", "penalty": 0})
        return out

    if len(digits) == 5:
        for i in range(5):
            d4 = digits[:i] + digits[i + 1 :]
            if len(d4) != 4:
                continue
            mm = int(d4[0:2])
            yy = int(d4[2:4])
            out.append({"mm": mm, "yy": yy, "raw": d4, "method": f"drop1@{i}", "penalty": 15})
        return out

    if len(digits) == 6:
        for i in range(0, 3):
            d4 = digits[i : i + 4]
            mm = int(d4[0:2])
            yy = int(d4[2:4])
            out.append({"mm": mm, "yy": yy, "raw": d4, "method": f"window4@{i}", "penalty": 10})
        return out

    return out


def extract_dates_from_segment(
    segment_text: str,
    segment_type: str,
    century_base: int,
) -> List[dict]:
    """
    Extract mm/yy candidates from a segment (compressed text).

    Strategy:
      1) Find digit runs of length 4..6.
      2) From each run, generate candidate MMYY parses.
      3) Validate month range.
      4) Deduplicate by (mm, yy) so we don't emit duplicates from overlapping windows.
    """
    results: List[dict] = []
    seen: Set[Tuple[int, int]] = set()

    for m in _DIGIT_RUN_RE.finditer(segment_text):
        run = m.group(0)
        for cand in extract_mm_yy_candidates_from_digits(run):
            mm = cand["mm"]
            yy = cand["yy"]
            if not is_valid_mm_yy(mm, yy):
                continue
            key = (mm, yy)
            if key in seen:
                continue
            seen.add(key)

            year_full = yy_to_year_full(yy, century_base)
            mm_yy = f"{mm:02d}/{yy:02d}"
            iso_ym = f"{year_full:04d}-{mm:02d}"

            results.append(
                {
                    "mm": mm,
                    "yy": yy,
                    "mm_yy": mm_yy,
                    "year_full": year_full,
                    "iso_ym": iso_ym,
                    "method": cand["method"],
                    "penalty": cand["penalty"],
                }
            )

    results.sort(key=lambda r: (r["year_full"], r["mm"]))
    return results


def compute_confidence(segment_type: str, penalty: int) -> int:
    """
    Simple confidence scoring (0..100), intentionally easy to reason about.

    Base:
      - bounded segment: 90
      - fallback segment: 75

    Then subtract penalty for OCR repair heuristics.
    """
    base = 90 if segment_type == "bounded" else 75
    score = base - penalty
    return max(0, min(100, score))


# =============================================================================
# Prompts (now logging all user inputs)
# =============================================================================

def prompt_int(logger: logging.Logger, prompt: str, min_value: int, max_value: int) -> int:
    """
    Prompt repeatedly until the user enters a valid integer in [min_value, max_value].
    Log every attempt (including invalid ones).
    """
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
    """
    Prompt repeatedly until the user enters:
      - empty string (accept default), or
      - a valid integer in [min_value, max_value]
    Log every attempt.
    """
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

    Log raw user input and accepted results.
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
    """
    Collect LEFT anchor phrases from the user, one per line, until a blank line.
    Log every line entered.
    """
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

    We use this pattern so we can provide defaults even if pathchooser.choose_new_file()
    does not support "prefilled defaults".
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


# =============================================================================
# CSV reading + header display
# =============================================================================

def read_csv_with_header(path: str) -> Tuple[List[str], List[List[str]]]:
    """
    Read a CSV file into memory.

    Requirements:
      - At least 2 rows (header + >=1 data row)
    """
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
# Step 3: build segments + extract dates + write outputs (now with logging)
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
    out_extracted_csv: str,
    out_review_csv: str,
) -> None:
    """
    For each scanned cell:
      - normalize -> compressed
      - find LEFT hits
      - find RIGHT hits
      - build segments for every LEFT hit (bounded/fallback)
      - extract mm/yy candidates from each segment
      - write:
          1) extracted rows (one per (segment, date-candidate))
          2) review rows for segments that had 0 dates OR >1 dates OR were fallback
    """
    extracted_header = [
        "SID",
        "left_anchor",
        "segment_type",
        "right_anchor_digits",
        "date_mm_yy",
        "date_year_full",
        "date_iso_ym",
        "confidence",
        "flags",
        "method",
        "source_row_number",
        "source_col_number",
        "source_col_name",
        "segment_compressed",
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

    extracted_rows_written = 0
    review_rows_written = 0

    # Per-anchor hit counts (useful baseline for later fuzzy matching steps)
    per_anchor_left_hits = {a["raw"]: 0 for a in anchors}

    logger.info("RUN_START | step3_extract_and_write")
    log_kv(logger, "out_extracted_csv", out_extracted_csv)
    log_kv(logger, "out_review_csv", out_review_csv)
    log_kv(logger, "max_segment_len", str(max_segment_len))
    log_kv(logger, "fallback_window_len", str(fallback_window_len))
    log_kv(logger, "century_base", str(century_base))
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

            # SID may be missing (ragged rows); keep it blank rather than crashing.
            sid = row[sid_col_idx].strip() if sid_col_idx < len(row) else ""
            if not sid:
                sid = ""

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

                # Track per-anchor hits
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

                    candidates = extract_dates_from_segment(
                        segment_text=seg_text,
                        segment_type=seg_type,
                        century_base=century_base,
                    )

                    if len(candidates) == 0:
                        segments_with_0_dates += 1
                        w_rev.writerow(
                            [
                                sid,
                                left_anchor_raw,
                                seg_type,
                                right_digits,
                                "no_date_found",
                                0,
                                "",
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

                    for cand in candidates:
                        flags: List[str] = []
                        if seg_type == "fallback":
                            flags.append("missing_right_anchor")
                        if cand["penalty"] > 0:
                            flags.append("ocr_repair")

                        confidence = compute_confidence(seg_type, cand["penalty"])

                        w_out.writerow(
                            [
                                sid,
                                left_anchor_raw,
                                seg_type,
                                right_digits,
                                cand["mm_yy"],
                                cand["year_full"],
                                cand["iso_ym"],
                                confidence,
                                "|".join(flags),
                                cand["method"],
                                row_idx_1based_in_file,
                                col_num_1based,
                                col_name,
                                seg_text,
                            ]
                        )
                        extracted_rows_written += 1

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

    # Console summary (unchanged)
    print("\n--- Step 3 summary: Date extraction ---")
    print(f"Data rows processed: {total_data_rows}")
    print(f"Cells scanned (non-empty): {total_cells_scanned}")
    print(f"LEFT hits found: {total_left_hits}")
    print(f"Segments built (one per LEFT hit): {total_segments}")
    print("")
    print(f"Segments with 0 dates:     {segments_with_0_dates}")
    print(f"Segments with 1 date:      {segments_with_1_date}")
    print(f"Segments with >1 dates:    {segments_with_multi_dates}")
    print("")
    print(f"Extracted rows written: {extracted_rows_written}")
    print(f"Review rows written:    {review_rows_written}")
    print("")
    print(f"Century base used for YY -> YYYY: {century_base}")
    print(f"Output extracted CSV: {out_extracted_csv}")
    print(f"Output review CSV:    {out_review_csv}")
    print("\nDone.")

    # Log the same summary + additional instrumentation details
    logger.info("RUN_SUMMARY | step3_extract_and_write")
    log_kv(logger, "data_rows_processed", str(total_data_rows))
    log_kv(logger, "cells_scanned_non_empty", str(total_cells_scanned))
    log_kv(logger, "left_hits_found_total", str(total_left_hits))
    log_kv(logger, "segments_built_total", str(total_segments))
    log_kv(logger, "segments_with_0_dates", str(segments_with_0_dates))
    log_kv(logger, "segments_with_1_date", str(segments_with_1_date))
    log_kv(logger, "segments_with_multi_dates", str(segments_with_multi_dates))
    log_kv(logger, "extracted_rows_written", str(extracted_rows_written))
    log_kv(logger, "review_rows_written", str(review_rows_written))

    # Per-anchor hit distribution (helps debug which anchors are/aren't matching)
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
      The user asked that the logfile be created in the SAME directory as the
      PRIMARY output CSV. That means we can only finalize the log path after the
      primary output path is chosen.
    """
    print("Step 3: Build segments (LEFT-first) and extract mm/yy dates to CSV outputs.")

    # We generate a single timestamp token for this run and reuse it for:
    #   - default output filenames
    #   - logfile name
    ts = datetime.now().strftime("%Y%m%d-%H%M")

    # ---------------------------------------------------------------------
    # Input selection (via your existing pathchooser UI)
    # ---------------------------------------------------------------------
    csv_path = choose_file(prompt="Select input CSV: ", required_ext=".csv")

    # Derive default output directory: one directory up from input CSV dir
    input_dir = os.path.dirname(os.path.abspath(csv_path))
    parent_dir = os.path.dirname(input_dir)
    default_out_dir = os.path.join(parent_dir, "siddatex_output")

    # Create default output directory if it doesn't exist
    try:
        os.makedirs(default_out_dir, exist_ok=True)
    except Exception as e:
        print(f"Error creating default output directory '{default_out_dir}': {e}")
        sys.exit(1)

    # Timestamped default output paths
    default_extracted_path = os.path.join(default_out_dir, f"{ts}.csv")
    default_review_path = os.path.join(default_out_dir, f"{ts}.qc.csv")

    # ---------------------------------------------------------------------
    # Choose outputs (user can accept defaults or override)
    # ---------------------------------------------------------------------
    # We cannot set up the log file yet because it must live next to the
    # PRIMARY output CSV, and the user may override the output directory.
    #
    # So we collect output paths first, then initialize the logger.
    print("\nNow choose output files.")
    print(f"Default output directory (auto-created if missing): {default_out_dir}")

    # Temporary placeholder logger: we won't log until we know the final log path.
    # (We could log to console here, but user explicitly asked for logfile.)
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

    # ---------------------------------------------------------------------
    # Set up logfile in the same directory as PRIMARY output CSV
    # ---------------------------------------------------------------------
    out_dir_actual = os.path.dirname(os.path.abspath(out_extracted))
    log_path = os.path.join(out_dir_actual, f"{ts}.log")
    logger = setup_file_logger(log_path)

    # Now that the logger exists, record run context immediately.
    logger.info("RUN_CONTEXT_BEGIN")
    log_kv(logger, "timestamp_token", ts)
    log_kv(logger, "input_csv", os.path.abspath(csv_path))
    log_kv(logger, "default_output_dir", default_out_dir)
    log_kv(logger, "primary_output_csv", os.path.abspath(out_extracted))
    log_kv(logger, "qc_output_csv", os.path.abspath(out_review))
    log_kv(logger, "log_file", os.path.abspath(log_path))
    logger.info("RUN_CONTEXT_END")

    # ---------------------------------------------------------------------
    # Read CSV
    # ---------------------------------------------------------------------
    try:
        header, data_rows = read_csv_with_header(csv_path)
    except Exception as e:
        logger.error(f"ERROR reading CSV: {e}")
        logger.error(traceback.format_exc())
        print(f"Error reading CSV: {e}")
        sys.exit(1)

    # Log headers for reproducibility
    logger.info("CSV_HEADERS_BEGIN")
    for idx, name in enumerate(header, start=1):
        label = name.strip() if name.strip() else "<empty>"
        logger.info(f"HEADER | col={idx} | name={label!r}")
    logger.info("CSV_HEADERS_END")

    num_cols = len(header)
    display_headers(header)

    # ---------------------------------------------------------------------
    # Column selection (log all user inputs)
    # ---------------------------------------------------------------------
    sid_col_1based = prompt_int(logger, f"Enter SID column number (1–{num_cols}): ", 1, num_cols)
    sid_col_idx = sid_col_1based - 1
    scan_col_idxs = prompt_scan_columns(logger, num_cols, sid_col_1based)

    logger.info("USER_SELECTIONS_BEGIN")
    log_kv(logger, "sid_col_1based", str(sid_col_1based))
    log_kv(logger, "scan_cols_1based", ",".join(str(i + 1) for i in scan_col_idxs))
    logger.info("USER_SELECTIONS_END")

    # ---------------------------------------------------------------------
    # Anchors (log each anchor line)
    # ---------------------------------------------------------------------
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

    # Log normalized anchors (raw + compressed forms) for debugging OCR issues
    logger.info("LEFT_ANCHORS_PARSED_BEGIN")
    for a in anchors:
        logger.info(f"LEFT_ANCHOR | raw={a['raw']!r} | token_norm={a['token_norm']!r} | compressed={a['compressed']!r}")
    logger.info("LEFT_ANCHORS_PARSED_END")

    # ---------------------------------------------------------------------
    # Segment parameters
    # ---------------------------------------------------------------------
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

    # ---------------------------------------------------------------------
    # Year handling
    # ---------------------------------------------------------------------
    century_base = prompt_int_default(
        logger=logger,
        prompt="\nCentury base for converting YY->YYYY (e.g., 2000 means 14->2014). "
               "Hit Enter for default 2000: ",
        default=2000,
        min_value=1800,
        max_value=2200,
    )

    logger.info("PARAMETERS_BEGIN")
    log_kv(logger, "max_segment_len", str(max_segment_len))
    log_kv(logger, "fallback_window_len", str(fallback_window_len))
    log_kv(logger, "century_base", str(century_base))
    logger.info("PARAMETERS_END")

    # ---------------------------------------------------------------------
    # Run extraction with robust error logging
    # ---------------------------------------------------------------------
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

    # Final note to user
    print("Log file written to:")
    print(f"  {log_path}")
    logger.info("RUN_COMPLETE")


if __name__ == "__main__":
    main()


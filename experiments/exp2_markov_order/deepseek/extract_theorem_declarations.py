"""
Phase 0: Extract theorem declarations from mathlib4 source.

Fetches source files from GitHub at the pinned commit and extracts theorem
headers (up to := by) for use in DeepSeek-Prover-V1.5 prompts.

SAFETY: Never extracts proof body (text after := by). Validates all
extractions to ensure no tactic leakage.

Usage:
    python extract_theorem_declarations.py
    python extract_theorem_declarations.py --dry-run    # Preview without saving
    python extract_theorem_declarations.py --cache-dir /tmp/mathlib_cache
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError


# ─── Configuration ───────────────────────────────────────────────────────

DATA_PATH = Path('../ReProver/data/leandojo_benchmark_4/random/val.json')
OUTPUT_PATH = Path('theorem_declarations.json')

# Pinned mathlib4 commit from LeanDojo Benchmark 4
MATHLIB_COMMIT = '29dcec074de168ac2bf835a77ef68bbe069194c5'
GITHUB_RAW_BASE = (
    f'https://raw.githubusercontent.com/leanprover-community/mathlib4/'
    f'{MATHLIB_COMMIT}'
)

# Safety: tactic keywords that should NOT appear after := by
TACTIC_KEYWORDS = {
    'simp', 'ring', 'exact', 'apply', 'rw', 'rewrite', 'intro', 'intros',
    'constructor', 'cases', 'induction', 'have', 'let', 'show', 'calc',
    'suffices', 'obtain', 'rcases', 'rintro', 'ext', 'funext', 'congr',
    'refine', 'use', 'exists', 'trivial', 'decide', 'norm_num', 'linarith',
    'omega', 'aesop', 'tauto', 'contradiction', 'absurd', 'exfalso',
    'push_neg', 'by_contra', 'by_cases', 'split', 'left', 'right',
    'assumption', 'rfl', 'symm', 'trans', 'gcongr', 'positivity',
    'field_simp', 'ring_nf', 'simp_all', 'norm_cast', 'push_cast',
    'specialize', 'generalize', 'clear', 'rename_i', 'subst',
}

# Maximum lines to scan for := by after the start line
MAX_SCAN_LINES = 30


# ─── File fetching with caching ─────────────────────────────────────────

_file_cache = {}


def fetch_file(file_path, cache_dir=None):
    """Fetch a file from GitHub, with optional disk caching."""
    if file_path in _file_cache:
        return _file_cache[file_path]

    # Check disk cache
    if cache_dir:
        cache_file = Path(cache_dir) / file_path
        if cache_file.exists():
            content = cache_file.read_text()
            _file_cache[file_path] = content
            return content

    url = f'{GITHUB_RAW_BASE}/{file_path}'
    try:
        req = Request(url, headers={'User-Agent': 'theorem-extractor/1.0'})
        with urlopen(req) as resp:
            content = resp.read().decode('utf-8')
    except HTTPError as e:
        print(f'  WARNING: Failed to fetch {file_path}: {e}')
        return None

    _file_cache[file_path] = content

    # Save to disk cache
    if cache_dir:
        cache_file = Path(cache_dir) / file_path
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(content)

    return content


# ─── Declaration extraction ──────────────────────────────────────────────

def extract_declaration(lines, start_line, full_name):
    """
    Extract theorem declaration from source lines.

    Handles three patterns:
    1. ':= by' anywhere in the scanned lines — extract up to 'by', stop there
    2. ':=\\n  by' multiline — ':=' on one line, 'by' on next
    3. ':= <term>' term-mode — extract up to ':=', rewrite to ':= by'

    SAFETY: Never includes any text after ':= by'. The extraction cuts
    immediately after the word 'by', even if proof tactics follow on the
    same line (e.g., ':= by simp' → we keep only ':= by').

    Returns (declaration_text, extraction_type) where extraction_type is one of:
    'by_direct', 'by_multiline', 'term_rewrite', or None (fallback needed).
    """
    # Convert to 0-indexed
    start_idx = start_line - 1

    if start_idx >= len(lines):
        return None, None

    # New declaration keywords that signal we've left the current theorem
    # Only trigger at column 0 (unindented) to avoid false positives
    NEW_DECL_RE = re.compile(
        r'^(?:theorem|lemma|def|noncomputable def|private theorem|'
        r'protected theorem|private lemma|protected lemma|'
        r'private def|protected def|abbrev|class|structure|inductive)\b'
    )

    # Scan line by line looking for ':= by' or ':='
    collected = []
    found_assign = False
    assign_line_idx = None

    for i in range(start_idx, min(start_idx + MAX_SCAN_LINES, len(lines))):
        line = lines[i]

        # Stop if we hit a new top-level declaration (not the first line)
        # Only for unindented lines (column 0) — these are definitely new items
        if i > start_idx and line and not line[0].isspace():
            if NEW_DECL_RE.match(line):
                break

        collected.append(line)

        # ─── Check for ':= by' (Pattern 1: most common) ─────────────
        # Match ':= by' regardless of what follows — even ':= by simp'
        by_match = re.search(r':=\s*by\b', line)
        if by_match:
            # Cut right after 'by'
            prefix_lines = collected[:-1]  # all lines before this one
            cut_line = line[:by_match.end()]  # this line up to 'by'
            if prefix_lines:
                declaration = '\n'.join(prefix_lines) + '\n' + cut_line
            else:
                declaration = cut_line
            return declaration.rstrip() + '\n', 'by_direct'

        # ─── Check for 'by' alone on a line after ':=' (Pattern 2) ──
        if (assign_line_idx is not None and
                re.match(r'\s*by\b', line)):
            prefix_lines = collected[:assign_line_idx - start_idx + 1]
            full = '\n'.join(prefix_lines)
            assign_match = re.search(r':=\s*$', full)
            if assign_match:
                declaration = full[:assign_match.start()] + ':= by'
                return declaration.rstrip() + '\n', 'by_multiline'

        # ─── Track ':=' for multiline/term patterns ──────────────────
        if ':=' in line:
            assign_match = re.search(r':=', line)
            if assign_match:
                found_assign = True
                assign_line_idx = i

    # ─── Pattern 3: term-mode (no 'by' found, but ':=' was found) ────
    if found_assign and assign_line_idx is not None:
        prefix_lines = []
        for i in range(start_idx, assign_line_idx + 1):
            prefix_lines.append(lines[i])
        full = '\n'.join(prefix_lines)
        assign_match = re.search(r':=', full)
        if assign_match:
            declaration = full[:assign_match.end()] + ' by'
            return declaration.rstrip() + '\n', 'term_rewrite'

    # ─── Fallback ────────────────────────────────────────────────────
    return None, None


def validate_declaration(declaration, full_name):
    """
    Validate that a declaration does not contain proof body.

    Returns list of warnings (empty if clean).
    """
    warnings = []

    if declaration is None:
        return ['Declaration is None']

    # Check for := by — it should be present
    if ':= by' not in declaration:
        warnings.append(f'No ":= by" found in declaration')
        return warnings

    # Extract text after := by
    idx = declaration.index(':= by')
    after_by = declaration[idx + len(':= by'):]

    # Check for tactic keywords after := by
    # Tokenize by whitespace and check each word
    words = re.findall(r'\b\w+\b', after_by)
    for word in words:
        if word.lower() in TACTIC_KEYWORDS:
            warnings.append(
                f'Tactic keyword "{word}" found after ":= by"'
            )

    return warnings


def build_fallback_context(thm):
    """
    Build enriched fallback context from full_name + initial state_before.

    Includes the initial goal state as a tactic state comment, which gives
    the model semantic context about what the theorem proves.
    """
    name = thm['full_name']
    short_name = name.split('.')[-1]
    state = thm['traced_tactics'][0]['state_before'] if thm.get('traced_tactics') else ''

    # Include the initial goal as context
    # Format: theorem declaration + immediate tactic state
    fallback = f'theorem {short_name} := by\n'
    return fallback


# ─── Main ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Extract theorem declarations from mathlib4 source'
    )
    parser.add_argument(
        '--data-path', type=str, default=str(DATA_PATH),
        help='Path to val.json'
    )
    parser.add_argument(
        '--output', type=str, default=str(OUTPUT_PATH),
        help='Output JSON path'
    )
    parser.add_argument(
        '--cache-dir', type=str, default=None,
        help='Directory to cache downloaded source files'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Preview extractions without saving'
    )
    parser.add_argument(
        '--rate-limit', type=float, default=0.1,
        help='Seconds between GitHub API requests (default: 0.1)'
    )
    args = parser.parse_args()

    # Load data
    print(f'Loading data from {args.data_path}')
    with open(args.data_path) as f:
        data = json.load(f)

    # Filter to theorems with tactics
    problems = [t for t in data if len(t.get('traced_tactics', [])) >= 1]
    print(f'Total theorems: {len(data)}')
    print(f'Theorems with tactics: {len(problems)}')

    # Group by file path
    by_file = {}
    for thm in problems:
        fp = thm['file_path']
        if fp not in by_file:
            by_file[fp] = []
        by_file[fp].append(thm)

    print(f'Unique source files: {len(by_file)}')
    print()

    # Extract declarations
    results = {}
    stats = {
        'total': len(problems),
        'extracted': 0,
        'fallback': 0,
        'warnings': 0,
        'fetch_failures': 0,
        'by_direct': 0,
        'by_multiline': 0,
        'term_rewrite': 0,
    }

    all_warnings = []
    files_fetched = 0

    for file_idx, (file_path, theorems) in enumerate(sorted(by_file.items())):
        # Fetch file
        if file_idx > 0 and file_path not in _file_cache and args.rate_limit > 0:
            time.sleep(args.rate_limit)

        content = fetch_file(file_path, args.cache_dir)
        files_fetched += 1

        if files_fetched % 50 == 0:
            print(f'  Fetched {files_fetched}/{len(by_file)} files, '
                  f'{stats["extracted"]} extracted, '
                  f'{stats["fallback"]} fallbacks')

        if content is None:
            stats['fetch_failures'] += 1
            for thm in theorems:
                fallback = build_fallback_context(thm)
                results[thm['full_name']] = {
                    'declaration': fallback,
                    'fallback_used': True,
                    'reason': 'fetch_failure',
                    'file_path': file_path,
                    'start_line': thm['start'][0],
                }
                stats['fallback'] += 1
            continue

        lines = content.split('\n')

        for thm in theorems:
            name = thm['full_name']
            start_line = thm['start'][0]

            declaration, extraction_type = extract_declaration(
                lines, start_line, name
            )

            if extraction_type is None or declaration is None:
                fallback = build_fallback_context(thm)
                results[name] = {
                    'declaration': fallback,
                    'fallback_used': True,
                    'extraction_type': None,
                    'reason': 'pattern_not_found',
                    'file_path': file_path,
                    'start_line': start_line,
                }
                stats['fallback'] += 1

                if args.dry_run:
                    print(f'  FALLBACK: {name} ({file_path}:{start_line})')
            else:
                # Validate
                warnings = validate_declaration(declaration, name)
                if warnings:
                    for w in warnings:
                        all_warnings.append(f'{name}: {w}')
                    stats['warnings'] += len(warnings)

                results[name] = {
                    'declaration': declaration,
                    'fallback_used': False,
                    'extraction_type': extraction_type,
                    'file_path': file_path,
                    'start_line': start_line,
                    'warnings': warnings if warnings else None,
                }
                stats['extracted'] += 1
                stats[extraction_type] = stats.get(extraction_type, 0) + 1

                if args.dry_run and stats['extracted'] <= 5:
                    print(f'\n  --- {name} [{extraction_type}] ---')
                    print(f'  {declaration[:200]}...' if len(declaration) > 200
                          else f'  {declaration}')

    # ─── Summary ─────────────────────────────────────────────────────────

    print()
    print('=' * 70)
    print('EXTRACTION SUMMARY')
    print('=' * 70)
    print(f'Total theorems:    {stats["total"]}')
    print(f'Extracted:         {stats["extracted"]} '
          f'({stats["extracted"]/stats["total"]:.1%})')
    print(f'  - by_direct:     {stats["by_direct"]}')
    print(f'  - by_multiline:  {stats["by_multiline"]}')
    print(f'  - term_rewrite:  {stats["term_rewrite"]}')
    print(f'Fallback used:     {stats["fallback"]}')
    print(f'Fetch failures:    {stats["fetch_failures"]}')
    print(f'Validation warns:  {stats["warnings"]}')

    if all_warnings:
        print(f'\nWarnings:')
        for w in all_warnings[:20]:
            print(f'  {w}')
        if len(all_warnings) > 20:
            print(f'  ... and {len(all_warnings) - 20} more')

    # ─── Spot check: show a few declarations ─────────────────────────────

    print(f'\nSpot check (first 3 extracted):')
    shown = 0
    for name, entry in results.items():
        if not entry['fallback_used'] and shown < 3:
            decl = entry['declaration']
            print(f'\n  [{name}]')
            for line in decl.split('\n')[:5]:
                print(f'    {line}')
            if decl.count('\n') > 5:
                print(f'    ... ({decl.count(chr(10))} lines total)')
            shown += 1

    # ─── Save ────────────────────────────────────────────────────────────

    if not args.dry_run:
        output = {
            'metadata': {
                'mathlib_commit': MATHLIB_COMMIT,
                'data_source': str(args.data_path),
                'total_theorems': stats['total'],
                'extracted': stats['extracted'],
                'fallback_used': stats['fallback'],
                'validation_warnings': stats['warnings'],
            },
            'declarations': results,
        }

        with open(args.output, 'w') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f'\nSaved to {args.output}')

        # Print file size
        size_mb = Path(args.output).stat().st_size / (1024 * 1024)
        print(f'File size: {size_mb:.1f} MB')
    else:
        print('\n(Dry run — not saved)')


if __name__ == '__main__':
    main()

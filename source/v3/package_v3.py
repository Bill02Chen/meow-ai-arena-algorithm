"""Package dev/v3 headers + standalone_entry.cpp into a single <=256 KiB submission file."""
import argparse
import re
from pathlib import Path

V3_DIR = Path(__file__).resolve().parent


def strip_pragma_and_local_includes(text: str) -> str:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s == "#pragma once":
            continue
        if s in ('#include "nnue_features.hpp"', '#include "v3_weights.hpp"', '#include "puct_engine.hpp"'):
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def strip_line_comment(s: str) -> str:
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == '\\' and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str and ch == '/' and i + 1 < len(s) and s[i + 1] == '/':
            return s[:i].rstrip()
    return s.rstrip()


def compact_cpp(text: str) -> str:
    """Strip comments and redundant whitespace (outside Base85 raw strings) while preserving MIT header."""
    out = []
    in_b85 = False
    for idx, line in enumerate(text.splitlines()):
        if idx < 8:
            out.append(line)
            continue
        if 'R"B85(' in line:
            in_b85 = True
            out.append(line.strip())
            continue
        if in_b85:
            out.append(line)
            if ')B85"' in line:
                in_b85 = False
            continue
        s = strip_line_comment(line.strip())
        if not s:
            continue
        if s.startswith("#"):
            out.append(s)
            continue
        # Token-safe single-line whitespace compaction (never joins lines -> 0 misleading-indentation warnings)
        s = re.sub(r'[ \t]{2,}', ' ', s)
        if '"' not in s and "'" not in s and not s.endswith('\\'):
            s = re.sub(r' ([;{},=<>!&|^?:]) ', r'\1', s)
            s = re.sub(r'([;{},]) ', r'\1', s)
            s = re.sub(r' ([;{}])', r'\1', s)
            s = re.sub(r' (==|!=|<=|>=|&&|\|\||\+=|-=|\*=|/=|<<|>>) ', r'\1', s)
        out.append(s)
    return "\n".join(out) + "\n"


def package(out_path: Path, nn_val_w: float = None, c_puct: float = None,
            root_beta: float = None, strip_env: bool = False, compact: bool = False):
    entry = (V3_DIR / "standalone_entry.cpp").read_text(encoding="utf-8")
    feat = strip_pragma_and_local_includes((V3_DIR / "nnue_features.hpp").read_text(encoding="utf-8"))
    wts = strip_pragma_and_local_includes((V3_DIR / "v3_weights.hpp").read_text(encoding="utf-8"))
    eng = strip_pragma_and_local_includes((V3_DIR / "puct_engine.hpp").read_text(encoding="utf-8"))

    # Remove duplicate #include "tank.hpp" inside headers
    feat = feat.replace('#include "tank.hpp"\n', '')
    eng = eng.replace('#include "tank.hpp"\n', '')

    if nn_val_w is not None:
        eng = re.sub(r'float nn_val_w = [0-9.]+f;', f'float nn_val_w = {nn_val_w:.3f}f;', eng)
    if c_puct is not None:
        entry = re.sub(r'env_int\("V3_CPUCT_PM",\s*\d+', f'env_int("V3_CPUCT_PM", {int(round(c_puct * 1000))}', entry)
    if root_beta is not None:
        entry = re.sub(r'env_int\("V3_ROOT_BETA_PM",\s*\d+', f'env_int("V3_ROOT_BETA_PM", {int(round(root_beta * 1000))}', entry)

    if strip_env:
        # Remove std::getenv helper for clean final submission
        entry = entry.replace('#include <cstdlib>\n', '')
        entry = re.sub(r'\s*static int env_int\(.*?^\s*\}\n', '\n', entry, flags=re.S | re.M)
        entry = re.sub(r'env_int\("[^"]+",\s*(\d+),\s*\d+,\s*\d+\)', r'\1', entry)

    out_lines = []
    for line in entry.splitlines():
        s = line.strip()
        if s == '#include "nnue_features.hpp"':
            out_lines.append(feat)
        elif s == '#include "v3_weights.hpp"':
            out_lines.append(wts)
        elif s == '#include "puct_engine.hpp"':
            out_lines.append(eng)
        else:
            out_lines.append(line)

    merged = "\n".join(out_lines) + "\n"
    if compact:
        merged = compact_cpp(merged)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(merged.encode("utf-8"))
    sz = out_path.stat().st_size
    print(f"Packaged {out_path}: {sz:,} B ({sz / 1024:.1f} KiB, headroom {262144 - sz:,} B)")
    if sz > 262144:
        raise SystemExit(f"ERROR: exceeds 256 KiB limit ({sz} > 262144)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .cpp path")
    ap.add_argument("--nn-w", type=float, default=None)
    ap.add_argument("--c-puct", type=float, default=None)
    ap.add_argument("--root-beta", type=float, default=None)
    ap.add_argument("--strip-env", action="store_true")
    ap.add_argument("--compact", action="store_true")
    args = ap.parse_args()
    package(Path(args.out), args.nn_w, args.c_puct, args.root_beta, args.strip_env, args.compact)

#!/usr/bin/env python3
"""Tetromino packing: bitmask DFS, dead-end-first branching.

Reads a file of concatenated instances (R C K, R board rows, one line
of K piece letters) and writes one packing per instance, in order.
The board is a Python int bitmask; precomputed placements cover each
free cell. DFS picks the free cell with the fewest free neighbours
(dead ends first), tries placements covering it, then leaving it
empty. Pieces of the same letter are interchangeable: remaining
counts per letter are tracked and piece names assigned in input order.
"""

import os
import sys

# Tetromino shapes as (dr, dc) cell offsets, drawn one way up each:
# I xxxx; O xx/xx; T xxx/.x.; S .xx/xx.; Z xx./.xx; J x../xxx; L ..x/xxx
SHAPES = {
    'I': [(0, 0), (0, 1), (0, 2), (0, 3)],
    'O': [(0, 0), (0, 1), (1, 0), (1, 1)],
    'T': [(0, 0), (0, 1), (0, 2), (1, 1)],
    'S': [(0, 1), (0, 2), (1, 0), (1, 1)],
    'Z': [(0, 0), (0, 1), (1, 1), (1, 2)],
    'J': [(0, 0), (1, 0), (1, 1), (1, 2)],
    'L': [(0, 2), (1, 0), (1, 1), (1, 2)],
}
TYPES = 'IOTSZJL'


def _rotations(cells):
    """All distinct rotations (0/90/180/270) of a shape, normalized."""
    seen = set()
    out = []
    cur = cells
    for _ in range(4):
        norm = tuple(sorted((r - min(r for r, _ in cur),
                             c - min(c for _, c in cur)) for r, c in cur))
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
        cur = [(c, -r) for r, c in cur]
    return out


ORIENTATIONS = {t: _rotations(SHAPES[t]) for t in TYPES}


def _solve_instance(board_rows, pieces):
    """Return list of strings (packing) or None."""
    h = len(board_rows)
    w = len(board_rows[0]) if h else 0
    n = h * w
    blocked = 0
    for r, row in enumerate(board_rows):
        for c, ch in enumerate(row):
            if ch == '#':
                blocked |= 1 << (r * w + c)
    # Remaining counts per type, and piece name indices per type (in
    # input order). Names: 0-9 then A-J.
    name_of = lambda idx: str(idx) if idx < 10 else chr(ord('A') + idx - 10)
    _tids = {}
    for _t in TYPES:
        if any(_t == _p for _p in pieces):
            _tids[_t] = len(_tids)
    counts = [0] * len(_tids)
    names_by_type = [[] for _ in _tids]
    for idx, letter in enumerate(pieces):
        _tid = _tids[letter]
        counts[_tid] += 1
        names_by_type[_tid].append(idx)
    used_name = [0] * len(_tids)  # next name index per type

    # Precompute placements via per-row bit patterns: cover[cell] =
    # list of (type, mask). A placement is valid iff no row pattern
    # overlaps a blocked row.
    blocked_rows = []
    for row in board_rows:
        rm = 0
        for c, ch in enumerate(row):
            if ch == '#':
                rm |= 1 << c
        blocked_rows.append(rm)
    cover = [[] for _ in range(n)]
    for t, orients in ORIENTATIONS.items():
        if t not in _tids:
            continue
        for shape in orients:
            sh = max(r for r, _ in shape)
            sw = max(c for _, c in shape)
            by_row = {}
            for dr, dc in shape:
                by_row[dr] = by_row.get(dr, 0) | (1 << dc)
            row_pats = tuple(sorted(by_row.items()))
            for r0 in range(h - sh):
                for c0 in range(w - sw):
                    ok = True
                    for dr, bits in row_pats:
                        if blocked_rows[r0 + dr] & (bits << c0):
                            ok = False
                            break
                    if not ok:
                        continue
                    mask = 0
                    for dr, bits in row_pats:
                        mask |= (bits << c0) << ((r0 + dr) * w)
                    for dr, dc in shape:
                        cover[(r0 + dr) * w + (c0 + dc)].append((_tids[t], mask))
    assign = [-2] * n  # -2 blocked/free-undecided, -1 empty, else name idx
    for r, row in enumerate(board_rows):
        for c, ch in enumerate(row):
            if ch == '#':
                assign[r * w + c] = -2
    sys.setrecursionlimit(10000)
    full = (1 << n) - 1
    nbr_mask = []
    for r in range(h):
        for c in range(w):
            mm = 0
            if r > 0:
                mm |= 1 << ((r - 1) * w + c)
            if r + 1 < h:
                mm |= 1 << ((r + 1) * w + c)
            if c > 0:
                mm |= 1 << (r * w + c - 1)
            if c + 1 < w:
                mm |= 1 << (r * w + c + 1)
            nbr_mask.append(mm)

    not_blocked = full & ~blocked


    def dfs(occ, remaining_pieces, remaining_free):
        _bl = int.bit_length; _bc = int.bit_count; _nm = nbr_mask
        _cnt = counts; _nbt = names_by_type; _un = used_name; _cov = cover
        if remaining_pieces == 0:
            return True
        if remaining_free < 4 * remaining_pieces:
            return False
        # Pick free cell with fewest free neighbours (dead end first).
        fm = (~occ) & not_blocked
        best_cell = -1
        best_deg = 99
        m = fm
        while m:
            b = m & -m
            m ^= b
            cell = _bl(b) - 1
            deg = _bc(fm & _nm[cell])
            if deg < best_deg:
                best_deg = deg
                best_cell = cell
                if deg <= 1:
                    break
        cell = best_cell
        # Try placements covering the cell (impossible if no free neighbours).
        for t, mask in (_cov[cell] if best_deg else ()):
            if _cnt[t] == 0 or mask & occ:
                continue
            _cnt[t] -= 1
            nm = _nbt[t][_un[t]]
            _un[t] += 1
            if dfs(occ | mask, remaining_pieces - 1, remaining_free - 4):
                # success: stamp this placement only now
                mm = mask
                while mm:
                    b = mm & -mm; mm ^= b
                    assign[_bl(b) - 1] = nm
                return True
            _un[t] -= 1
            _cnt[t] += 1
        # Leave the cell empty (only if room remains for all pieces).
        if remaining_free - 1 >= 4 * remaining_pieces:
            if dfs(occ | (1 << cell), remaining_pieces, remaining_free - 1):
                assign[cell] = -1
                return True
        return False

    if dfs(blocked, len(pieces), n - blocked.bit_count()):
        out = []
        for r in range(h):
            row = []
            for c in range(w):
                v = assign[r * w + c]
                if board_rows[r][c] == '#':
                    row.append('#')
                elif v >= 0:
                    row.append(name_of(v))
                else:
                    row.append('.')
            out.append(''.join(row))
        return out
    return None


def solve_text(data):
    lines = data.split('\n')
    pos = 0
    out = []
    while pos < len(lines):
        if not lines[pos].strip():
            pos += 1
            continue
        parts = lines[pos].split()
        pos += 1
        if len(parts) != 3:
            break
        r, c, k = map(int, parts)
        board = lines[pos:pos + r]
        pos += r
        pieces = lines[pos].split()
        pos += 1
        sol = _solve_instance(board, pieces)
        if sol is None:
            out.extend(['.' * c] * r)
        else:
            out.extend(sol)
    return '\n'.join(out) + ('\n' if out else '')


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR')
    if in_dir and out_dir:
        try:
            names = sorted(n for n in os.listdir(in_dir) if n.endswith('.in'))
        except OSError:
            names = []
        if names:
            for name in names:
                with open(os.path.join(in_dir, name), 'rb') as f:
                    data = f.read().decode()
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as f:
                    f.write(solve_text(data))
            return
    sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == '__main__':
    main()

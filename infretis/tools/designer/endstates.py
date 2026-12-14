"""Rates of a run with several end states.

    python -m infretis.tools.designer.endstates RUN_DIR [--nskip N]

A branching run A -> B_1 or ... B_N gives one RETIS rate k(A -> any B).
Its order parameter writes a second column next to lambda, ``end_state``
(the number of the end state a frame belongs to, 0 = none), see the
``[designer]`` section of infretis.toml.  The share of each end state among
the reactive paths (max lambda >= lambda_B), weighted like the project's
T7 analysis by the path's weight in the top ensemble (last column of
infretis_data.txt), splits the rate:  k(A -> B_k) = k(A -> any B) * f_k.
The rate itself is read from an existing WHAM result (``wham/runav_rate.txt``
in the run directory or under the newest ``combo_*`` folder), when there is
one.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tomli


def _wfloat(x: str) -> float:
    try:
        return float(x)
    except ValueError:
        return 0.0


def reactive_rows(tdir: str, lam_b: float, nskip: int = 0) -> List[Tuple[int, float, float]]:
    """(path number, max lambda, weight in the top ensemble) of the reactive paths of every round."""
    files = sorted((f for f in os.listdir(tdir) if re.fullmatch(r"infretis_data(_\d+)?\.txt", f)),
                   key=lambda f: int(re.findall(r"\d+", f)[0]) if re.findall(r"\d+", f) else -1)
    rows = []
    for fname in files:
        with open(os.path.join(tdir, fname), encoding="utf-8") as fh:
            lines = [ln.split() for ln in fh if ln.strip() and not ln.startswith("#")]
        for tok in lines[nskip:]:
            pn, maxop, w = int(tok[0]), float(tok[2]), _wfloat(tok[-1])
            if maxop >= lam_b:
                rows.append((pn, maxop, w))
    return rows


def last_frames(tdir: str, pns: List[int]) -> Dict[int, np.ndarray]:
    """The last order.txt line of every path (packed store or classic load dirs)."""
    load = os.path.join(tdir, "load")
    out: Dict[int, np.ndarray] = {}
    if os.path.isfile(os.path.join(load, "index.txt")):
        from infretis.classes.packedstore import PackedStore

        store = PackedStore(load, readonly=True)
        for pn in pns:
            try:
                arr = store.order_array(pn)
            except Exception:  # pylint: disable=broad-except
                continue
            if arr.size:
                out[pn] = arr[-1]
        return out
    for pn in pns:
        fname = os.path.join(load, str(pn), "order.txt")
        if os.path.isfile(fname):
            try:
                arr = np.loadtxt(fname, ndmin=2)
            except Exception:  # pylint: disable=broad-except
                continue
            if arr.size:
                out[pn] = arr[-1]
    return out


# the text archives are big (GBs of gzip). infretis appends retired paths to them (gzip.open(..., "at"): one gzip
# member per append), so they are indexed once and then only their new members: the index (the last order.txt line
# of every path, where reading stopped and the parser state there) is kept in memory and in a file next to the
# archive (<archive>.lastrows.json; ~/.cache/infretissimo when that folder is not ours to write). A big read runs in
# a separate low-priority process, never in the server (it would hold the GIL); status does not wait for it.
_ARCH_LOCK = threading.Lock()
_ARCH_MEM: Dict[str, Dict[str, Any]] = {}
_ARCH_BUSY: set = set()
_INDEX_VERSION = 2
_HEAD_BYTES = 65536
_INLINE_BYTES = 32 << 20     # new compressed bytes read right away (status); more goes to the background process
_HDR = re.compile(rb"^# path (\d+) (\S+)[^\n]*$", re.M)


def _head_fp(gz: str) -> str:
    import hashlib

    with open(gz, "rb") as fh:
        return hashlib.sha1(fh.read(_HEAD_BYTES)).hexdigest()


def _last_data_line(buf: bytes, start: int, end: int) -> Optional[bytes]:
    """The last complete non-comment line in buf[start:end] (end at a line start)."""
    j = end
    while j > start:
        i = buf.rfind(b"\n", start, j - 1)
        line = buf[(i + 1 if i >= start else start):j].strip()
        if line and not line.startswith(b"#"):
            return line
        if i < start:
            return None
        j = i + 1
    return None


def _compact(carry: bytes) -> bytes:
    """What is still needed of the text after the last header: that header, its last data line and an unfinished
    line (a long block would otherwise be carried, and copied, chunk after chunk)."""
    if len(carry) < 65536:
        return carry
    nl = carry.rfind(b"\n")
    if nl < 0:
        return carry
    first = carry.find(b"\n")
    head = carry[:first + 1] if carry.startswith(b"# path ") else b""
    last = _last_data_line(carry, len(head), nl + 1)
    return head + (last + b"\n" if last is not None else b"") + carry[nl + 1:]


def _scan(gz: str, idx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read the archive from where idx stopped (or from the start) to its last complete gzip member."""
    import zlib

    size = os.path.getsize(gz)
    if idx:
        rows = dict(idx["rows"])   # the index in memory stays as it is until the new one is complete
        st = idx["state"]
        carry = b""
        if st.get("cur") is not None:
            carry = b"# path %d %s\n" % (st["cur"], st["kind"].encode()) + (st["last"].encode() + b"\n" if st.get("last") else b"")
        carry += st.get("tail", "").encode()
        offset = idx["offset"]
    else:
        rows, carry, offset = {}, b"", 0
    good = {"offset": offset, "carry": carry}

    def feed(data: bytes) -> None:
        nonlocal carry
        buf = carry + data
        hdrs = list(_HDR.finditer(buf))
        for h0, h1 in zip(hdrs, hdrs[1:]):
            if h0.group(2) == b"order.txt":
                line = _last_data_line(buf, h0.end() + 1, h1.start())
                if line is not None:
                    rows[str(int(h0.group(1)))] = [float(x) for x in line.split()]
        carry = _compact(buf[hdrs[-1].start():] if hdrs else buf)

    with open(gz, "rb") as fh:
        fh.seek(offset)
        pos, d = offset, zlib.decompressobj(31)
        while pos < size:
            chunk = fh.read(min(4 << 20, size - pos))
            if not chunk:
                break
            pos += len(chunk)
            while chunk:
                try:
                    out = d.decompress(chunk)
                except zlib.error:
                    chunk = b""
                    pos = size   # a damaged member: stop at the last good one
                    break
                feed(out)
                if d.eof:
                    rest = d.unused_data
                    good = {"offset": pos - len(rest), "carry": carry}   # a complete member: a safe place to resume
                    d = zlib.decompressobj(31)
                    chunk = rest
                else:
                    chunk = b""
    carry = good["carry"]
    # the state at the last complete member: the open block (its header and last data line) and an unfinished line
    hdrs = [h for h in _HDR.finditer(carry) if carry.find(b"\n", h.end()) >= 0]   # complete header lines only
    state: Dict[str, Any] = {"cur": None, "kind": "", "last": "", "tail": ""}
    nl = carry.rfind(b"\n")
    tail = carry[nl + 1:] if nl >= 0 else carry
    body_end = nl + 1 if nl >= 0 else 0
    if hdrs:
        h = hdrs[-1]
        last = _last_data_line(carry, h.end() + 1, body_end) if body_end > h.end() else None
        state.update(cur=int(h.group(1)), kind=h.group(2).decode(), last=(last or b"").decode(), tail=tail.decode())
        if h.group(2) == b"order.txt" and last is not None:
            rows[str(int(h.group(1)))] = [float(x) for x in last.split()]   # the newest path, its block may go on
    else:
        state["tail"] = tail.decode()
    return {"version": _INDEX_VERSION, "head": _head_fp(gz), "offset": good["offset"], "state": state, "rows": rows}


def _side_files(gz: str) -> List[str]:
    """Where the index of an archive is kept: next to it, else (a folder not ours to write) in ~/.cache/infretissimo."""
    import hashlib

    h = hashlib.sha1(os.path.abspath(gz).encode()).hexdigest()[:16]
    return [gz + ".lastrows.json", os.path.join(os.path.expanduser("~"), ".cache", "infretissimo", f"archive_{h}.json")]


def _load_side(gz: str) -> Optional[Dict[str, Any]]:
    """The stored index, if it is one of this archive (same start, not longer than the archive)."""
    size = os.path.getsize(gz)
    head = None
    for side in _side_files(gz):
        if not os.path.isfile(side):
            continue
        try:
            with open(side, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("version") != _INDEX_VERSION or d["offset"] > size:
                continue
            head = head or _head_fp(gz)
            if d["head"] == head:
                return d
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def _save_side(gz: str, idx: Dict[str, Any]) -> None:
    for side in _side_files(gz):
        try:
            os.makedirs(os.path.dirname(side), exist_ok=True)
            tmp = side + f".tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(idx, fh)
            os.replace(tmp, side)
            return
        except OSError:
            continue


def index_archive(gz: str) -> Dict[str, Any]:
    """Bring the index of an archive up to date (reads only what was appended since) and store it."""
    old = _load_side(gz)
    if old and old["offset"] == os.path.getsize(gz):
        return old
    idx = _scan(gz, old)
    _save_side(gz, idx)
    return idx


def _build_archive(gz: str) -> None:
    """Thread of the server: the archive is read in a separate low-priority process, its index then loaded."""
    import subprocess

    try:
        code = "import sys; from infretis.tools.designer.endstates import index_archive; index_archive(sys.argv[1])"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        subprocess.run([sys.executable, "-c", code, gz], env=env, capture_output=True, timeout=6 * 3600,
                       preexec_fn=lambda: os.nice(10), check=False)
        idx = _load_side(gz)
        if idx is not None:
            with _ARCH_LOCK:
                _ARCH_MEM[gz] = idx
    finally:
        with _ARCH_LOCK:
            _ARCH_BUSY.discard(gz)


def archive_rows(gz: str, block: bool = True) -> Optional[Dict[str, List[float]]]:
    """The index rows (str(pn) -> last order.txt line) of an archive, brought up to date. With block=False a big
    unread part (first reading, a long append) is read in the background; meanwhile the rows known so far are
    returned, or None when there are none yet."""
    size = os.path.getsize(gz)
    with _ARCH_LOCK:
        idx = _ARCH_MEM.get(gz)
    if idx is None or idx["offset"] > size:
        idx = _load_side(gz)
    if idx is not None and idx["offset"] == size:
        pass
    elif block or (size - (idx["offset"] if idx else 0)) <= _INLINE_BYTES:
        try:
            idx = _scan(gz, idx)
            _save_side(gz, idx)
        except OSError:
            pass
    else:
        with _ARCH_LOCK:
            if gz not in _ARCH_BUSY:
                _ARCH_BUSY.add(gz)
                threading.Thread(target=_build_archive, args=(gz,), daemon=True).start()
    if idx is None:
        return None
    with _ARCH_LOCK:
        _ARCH_MEM[gz] = idx
    return idx["rows"]


def archived_last_frames(tdir: str, pns: List[int], block: bool = True,
                         pending: Optional[List[str]] = None) -> Dict[int, np.ndarray]:
    """The last order.txt line of retired paths kept only in the text archives of classic storage
    (load/paths_archive.txt.gz of infretis's delete_old, paths_archive_gc.txt.gz of gc_load.py; also in a run
    packed later, see adopt.py). With block=False an archive whose new part is still being read is named in pending
    when a wanted path is not found in it yet."""
    want, out = set(pns), {}
    for name in ("paths_archive.txt.gz", "paths_archive_gc.txt.gz"):
        gz = os.path.join(tdir, "load", name)
        if not want or not os.path.isfile(gz):
            continue
        rows = archive_rows(gz, block)
        for pn in list(want):
            r = rows.get(str(pn)) if rows else None
            if r is not None:
                out[pn] = np.array(r, dtype=float)
                want.discard(pn)
        with _ARCH_LOCK:
            busy = gz in _ARCH_BUSY
        if (rows is None or busy) and want and pending is not None:
            pending.append(gz)
    return out


def wham_rate(tdir: str) -> Optional[Dict[str, float]]:
    """Rate (per phase point) of a run: the newest of InfRETISsimo's analysis (``inspect.json``, Analyse
    on the RETIS / Rates page), the last check of the automatic stop (``convergence.json``, the same analysis
    made by the run's job every half hour) and a WHAM result run by hand (``wham/runav_rate.txt``, also in combo*/)."""
    found = []
    conv = os.path.join(tdir, "convergence.json")
    if os.path.isfile(conv):
        try:
            with open(conv, encoding="utf-8") as fh:
                checks = [c for c in (json.load(fh).get("checks") or [])
                          if c.get("status") == "ok" and c.get("rate") is not None]
            if checks:
                c = checks[-1]
                found.append((os.path.getmtime(conv), {"rate_per_phase_point": float(c["rate"]),
                                                        "source": f"{conv} (check of {c.get('time')}, {c.get('paths')} paths)",
                                                        "rel_err": c.get("rel_err")}))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    cache = os.path.join(tdir, "inspect.json")
    if os.path.isfile(cache):
        try:
            with open(cache, encoding="utf-8") as fh:
                res = json.load(fh)
            rate = (res.get("summary") or {}).get("rate") if res.get("status") == "ok" else None
            if rate is not None:
                found.append((os.path.getmtime(cache), {"rate_per_phase_point": float(rate), "source": cache,
                                                         "rel_err": (res.get("rel_err") or {}).get("rate")}))
        except (OSError, ValueError, TypeError):
            pass
    cands = [os.path.join(tdir, "wham", "runav_rate.txt")]
    for d in sorted(glob.glob(os.path.join(tdir, "combo*")), reverse=True):
        cands.append(os.path.join(d, "wham", "runav_rate.txt"))
    for f in cands:
        if os.path.isfile(f):
            try:
                ra = np.loadtxt(f, ndmin=2)
            except Exception:  # pylint: disable=broad-except
                continue
            if ra.size:
                found.append((os.path.getmtime(f), {"rate_per_phase_point": float(ra[-1, 2]), "source": f}))
                break
    return max(found, key=lambda x: x[0])[1] if found else None


def analyse(tdir: str, nskip: int = 0, block: bool = True) -> Optional[Dict[str, Any]]:
    """End-state split of a branching run; None when the run is not one. block=False (status): while a path archive
    is read for the first time the split is not given ("pending"), the archive is read in a thread."""
    toml = os.path.join(tdir, "infretis.toml")
    if not os.path.isfile(toml):
        return None
    with open(toml, "rb") as fh:
        cfg = tomli.load(fh)
    des = cfg.get("designer", {})
    names = des.get("to", [])
    if len(names) < 2:
        return None
    col = int(des.get("end_state_column", 1))
    # the value the column has for each end state (same order as ``to``); default 1..N. A run whose order parameter
    # writes its own codes (the production T7 AnyBlockBinding: 7 / 9 / 0 in its last column) names them here
    codes = [int(c) for c in des.get("end_state_codes", range(1, len(names) + 1))]
    cols = [int(c) for c in des.get("end_state_columns") or []]
    rule = str(des.get("end_state_rule", "max"))
    lam_b = float(cfg["simulation"]["interfaces"][-1])
    rows = reactive_rows(tdir, lam_b, nskip)
    frames = last_frames(tdir, [pn for pn, _, _ in rows])
    pending: List[str] = []
    frames.update(archived_last_frames(tdir, [pn for pn, _, _ in rows if pn not in frames], block, pending))
    if pending:
        return {"end_states": names, "lambda_B": lam_b, "reactive_paths": len(rows),
                "pending": "reading the path archive " + ", ".join(os.path.basename(g) for g in pending)
                           + " once (minutes for GBs); the end-state split follows"}
    counts = {n: 0 for n in names}
    wsum = {n: 0.0 for n in names}
    unclear, missing = 0, 0
    for pn, _, w in rows:
        fr = frames.get(pn)
        if fr is None:
            missing += 1
            continue
        # column 0 of order.txt is the frame index, the order parameter starts at 1; a negative column counts
        # from the end of the row
        idx = col + 1 if col >= 0 else fr.size + col
        # a code is a whole number (rows written before the run's order parameter had the column hold other values)
        code = int(round(fr[idx])) if 0 < idx < fr.size and abs(fr[idx] - round(fr[idx])) < 1e-6 else None
        if code not in codes and cols and len(cols) == len(names):
            # no code in this row: the end state is the one whose column is the smallest / largest
            # ([designer] end_state_columns, end_state_rule); a tie stays unclear
            vals = [fr[c + 1] if c + 1 < fr.size else np.nan for c in cols]
            if not np.isnan(vals).any():
                best = min(vals) if rule == "min" else max(vals)
                if vals.count(best) == 1:
                    code = codes[vals.index(best)]
        if code in codes:
            name = names[codes.index(code)]
            counts[name] += 1
            wsum[name] += w
        else:
            unclear += 1
    tot = sum(wsum.values())
    fractions = {n: (wsum[n] / tot if tot > 0 else None) for n in names}
    out: Dict[str, Any] = {"end_states": names, "lambda_B": lam_b, "reactive_paths": len(rows), "counts": counts,
                           "weighted_fractions": fractions, "unclear": unclear, "missing_frames": missing}
    rate = wham_rate(tdir)
    if rate:
        out["rate_total_per_phase_point"] = rate["rate_per_phase_point"]
        out["rate_source"] = rate["source"]
        out["rates_per_phase_point"] = {n: (rate["rate_per_phase_point"] * f if f is not None else None)
                                        for n, f in fractions.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--nskip", type=int, default=0, help="paths skipped at the start of every round")
    a = ap.parse_args(argv)
    res = analyse(a.run_dir, a.nskip)
    if res is None:
        print("not a branching run (no [designer] section with several end states)")
        return 1
    print(f"reactive paths (max lambda >= {res['lambda_B']}): {res['reactive_paths']}  "
          f"(unclear end state: {res['unclear']}, without frames: {res['missing_frames']})")
    print(f"{'end state':20s} {'paths':>6s} {'weighted share':>15s} {'rate / phase point':>20s}")
    for n in res["end_states"]:
        f = res["weighted_fractions"][n]
        r = res.get("rates_per_phase_point", {}).get(n)
        print(f"{n:20s} {res['counts'][n]:6d} {'' if f is None else f'{f:15.3f}':>15s} {'' if r is None else f'{r:20.4e}':>20s}")
    if "rate_total_per_phase_point" in res:
        print(f"total rate {res['rate_total_per_phase_point']:.4e} per phase point from {res['rate_source']}")
    else:
        print("no WHAM result yet: run `inft wham` (e.g. on combo_N.toml/.txt) to get the total rate")
    return 0


if __name__ == "__main__":
    sys.exit(main())

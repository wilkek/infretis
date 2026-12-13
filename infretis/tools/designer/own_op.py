"""Own order parameters (custom op, an uploaded Python file) that name end states, and their safeguard.

An OrderParameter class of an own module declares the states it can recognise with a class attribute::

    class VacancyOP(OrderParameter):
        END_STATES = ["P1", "P2"]          # labels of the states it recognises

and returns ``[lambda, code, ...]``: column 1 of the order data is the end-state code, 1..N for
``end_states[k-1]`` (a constructor argument), 0 = still in the start state / undefined / none of the listed
states, a negative code = the order parameter refuses the frame (e.g. a flip angle after a hop).

InfRETISsimo fills the constructor arguments from the drawing (``complete``):

- ``end_states``: the label of every head of the arrow, in head order (codes 1..N), then the labels of the other
  states of the scheme (codes N+1...), which the safeguard rejects. A state's label is the longest of the class's
  labels that appears as a word in its name ("Br_i P1f other site" -> P1f). Settings that give ``end_states``
  themselves name the heads' labels (one per head).
- ``start``: the labels that count as the start state on the start site: the start state's own label and those
  of the states marked equivalent to it (``equivalent_to``) that are not heads of the arrow.
- whatever the class's ``designer_kwargs(structure, kwargs)`` (classmethod, optional) adds from the start
  state's structure (atom indices, the defect site, ...).

"Other states of the scheme" are the states connected to the start state by arrows (either direction) or by
``equivalent_to``, apart from the start state and the heads; one without a label is not guarded.

A run of an arrow with several heads gets ``[designer] end_state_column = 1`` and ``end_state_codes = [1..N]``:
``endstates.py`` splits its rate over the heads. The safeguard of an own module is ``op_guard.py`` (written into
the run): ``ForbiddenStates`` around the own class, rejecting a trial path (status UNP) on a frame whose code is a
forbidden one or negative. The state MDs and ``place_interfaces`` evaluate the order parameter without it.

``crossover`` checks an order parameter on the state MDs of the project: it must not reach lambda_B (or the
start region) in a state it should not, and lambda_B has to come with the right end-state code.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

GUARD_MODULE = "op_guard.py"


# ------------------------------------------------------------------ the class and its labels

def load_class(section: Dict[str, Any], files: Dict[str, str]):
    """The class of an order-parameter section, imported from the module text in ``files``."""
    tmp = tempfile.mkdtemp(prefix="designer_ownop_")
    try:
        for fname, content in files.items():
            with open(os.path.join(tmp, fname), "w", encoding="utf-8") as fh:
                fh.write(content)
        path = os.path.join(tmp, section["module"])
        spec = importlib.util.spec_from_file_location(f"designer_ownop_{os.path.basename(tmp)}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not hasattr(mod, section["class"]):
        raise ValueError(f"{section['module']} has no class {section['class']}")
    return getattr(mod, section["class"])


def labels_of(cls) -> List[str]:
    labels = getattr(cls, "END_STATES", None)
    return [str(x) for x in labels] if isinstance(labels, (list, tuple)) else []


def label_of(name: str, labels: List[str]) -> Optional[str]:
    """The longest label that is a word of the state name (letters and digits around it end the word)."""
    hits = [lab for lab in labels if re.search(r"(?<![A-Za-z0-9])" + re.escape(lab) + r"(?![A-Za-z0-9])", name)]
    return max(hits, key=len) if hits else None


def _states(system: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {s["id"]: s for s in system["states"]}


def _targets(t: Dict[str, Any]) -> List[str]:
    return [x for x in (t.get("targets") or ([t["to"]] if t.get("to") else [])) if x]


def root_of(system: Dict[str, Any], sid: str) -> str:
    """The representative of a state (``equivalent_to``, followed to its end)."""
    st = _states(system)
    seen = set()
    while sid in st and st[sid].get("equivalent_to") and sid not in seen:
        seen.add(sid)
        sid = st[sid]["equivalent_to"]
    return sid


def equivalents(system: Dict[str, Any], sid: str) -> List[str]:
    """The other states with the same representative."""
    r = root_of(system, sid)
    return [x["id"] for x in system["states"] if x["id"] != sid and root_of(system, x["id"]) == r]


def component(system: Dict[str, Any], sid: str) -> List[str]:
    """The states connected to ``sid`` by arrows (any direction) or equivalence, ``sid`` included."""
    nb: Dict[str, set] = {s["id"]: set() for s in system["states"]}
    for t in system.get("transitions", []):
        for x in _targets(t):
            if t["from"] in nb and x in nb:
                nb[t["from"]].add(x)
                nb[x].add(t["from"])
    for s in system["states"]:
        r = root_of(system, s["id"])
        if r != s["id"] and r in nb:
            nb[s["id"]].add(r)
            nb[r].add(s["id"])
    out, todo = [], [sid]
    while todo:
        x = todo.pop()
        if x in out:
            continue
        out.append(x)
        todo.extend(nb.get(x, ()))
    return out


def complete(system: Dict[str, Any], spec: Dict[str, Any], files: Dict[str, Any]) -> Dict[str, Any]:
    """``files`` of an own order parameter (section + module texts) with the end-state settings filled in.

    Unchanged when the class declares no END_STATES. Adds ``files["end_states"]`` = {heads: labels in head order,
    start: labels, forbidden: [{label, code, states}]}.
    """
    from infretis.tools.designer.xyz import parse_xyz

    sec = dict(files["section"])
    if not sec.get("module") or sec["module"] not in files["files"]:
        return files
    cls = load_class(sec, files["files"])
    labels = labels_of(cls)
    if not labels:
        return files
    st = _states(system)
    heads = list(spec["targets"])
    given = sec.get("end_states")
    if given and len(given) == len(heads) and all(x in labels for x in given):
        head_labels = [str(x) for x in given]
    else:
        head_labels = []
        for h in heads:
            lab = label_of(st[h]["name"], labels)
            if lab is None and len(heads) == 1:
                head_labels = []          # one head the class cannot name: no code for it (no split needed)
                break
            if lab is None:
                raise ValueError(f"end state {st[h]['name']}: its name has none of the labels of {sec['class']} "
                                 f"({', '.join(labels)}) as a word")
            head_labels.append(lab)
    if len(set(head_labels)) < len(head_labels):
        raise ValueError(f"two heads of the arrow have the same label ({', '.join(head_labels)}): the order parameter "
                         "cannot tell them apart")
    own = label_of(st[spec["from"]]["name"], labels)
    start = [own] if own else []
    for e in equivalents(system, spec["from"]):
        lab = label_of(st[e]["name"], labels)
        if e not in heads and lab and lab not in start:
            start.append(lab)
    forbidden: Dict[str, List[str]] = {}
    eq = equivalents(system, spec["from"])
    for sid in component(system, spec["from"]):
        if sid == spec["from"] or sid in heads:
            continue
        lab = label_of(st[sid]["name"], labels)
        # a copy of the start state that is no head (e.g. "P1 other site" in a run P1 -> P2) is rejected off the
        # start site; on the start site its label counts as the start (``start`` comes first in the class)
        if lab and lab not in head_labels and (lab not in start or sid in eq):
            forbidden.setdefault(lab, []).append(st[sid]["name"])
    sec["end_states"] = head_labels + list(forbidden)
    sec["start"] = start
    if hasattr(cls, "designer_kwargs"):
        base = {k: v for k, v in sec.items() if k not in ("class", "module")}
        kw = cls.designer_kwargs(parse_xyz(st[spec["from"]]["xyz"]), base)
        sec = {"class": sec["class"], "module": sec["module"], **kw}
    out = dict(files)
    out["section"] = sec
    out["end_states"] = {"heads": head_labels, "start": start,
                         "forbidden": [{"label": lab, "code": len(head_labels) + 1 + k, "states": names}
                                       for k, (lab, names) in enumerate(forbidden.items())]}
    return out


def structure_check(system: Dict[str, Any], t: Dict[str, Any], files: Dict[str, Any]) -> List[str]:
    """Warnings when the end-state code of the order parameter in the structures of the states is not the expected
    one: 0 in the start state, k in head k, the rejected code in another labelled state of the scheme."""
    from infretis.tools.designer.xyz import parse_xyz

    st = _states(system)
    sec = files["section"]
    op = load_class(sec, files["files"])(**{k: v for k, v in sec.items() if k not in ("class", "module")})
    es = files.get("end_states") or {}
    heads = _targets(t)
    want = {t["from"]: [0]}
    want.update({h: [k + 1 if es.get("heads") else 0] for k, h in enumerate(heads)})
    for f in es.get("forbidden", []):
        for sid, s in st.items():
            if s["name"] in f["states"]:
                want[sid] = [f["code"]]
    for sid in equivalents(system, t["from"]):
        if sid not in heads:
            want[sid] = want.get(sid, []) + [0]     # on the start site (a flip copy) or rejected off it

    class _S:
        def __init__(self, x):
            self.pos, self.box, self.vel = x["pos"], np.asarray(x["box"], dtype=float), None

    out = []
    n0 = st[t["from"]].get("natoms")
    for sid, codes in want.items():
        s = st[sid]
        if not s.get("xyz") or (n0 and s.get("natoms") and s["natoms"] != n0):
            continue
        try:
            res = list(op.calculate(_S(parse_xyz(s["xyz"]))))
        except Exception as exc:  # pylint: disable=broad-except
            out.append(f"end state of {s['name']}: the order parameter fails on its structure ({exc})")
            continue
        code = int(round(float(res[1]))) if len(res) > 1 else None
        if code not in codes and not (code is not None and code < 0 and sid != t["from"] and sid not in heads):
            out.append(f"end-state code {code} in the structure of {s['name']}, expected {codes[0]}")
    return out


# ------------------------------------------------------------------ the safeguard of an own module

GUARD_TEMPLATE = '''"""Safeguard of InfRETISsimo for the own order-parameter module {own} (written by the designer).

ForbiddenStates wraps a class of {own}: a frame whose end-state code (column {column}) is the code of another state
of the rate scheme, or negative (the order parameter refuses the frame), rejects the trial path (status UNP).
The classes of {own} are importable from here too, so that the run's order parameter without the safeguard is
this module's class (place_interfaces, md_lambdas). {own}: sha1 {sha}
"""
import importlib.util
import os

from infretis.classes.orderparameter import OrderParameter

OWN_MODULE = "{own}"


def _load_own():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), OWN_MODULE)
    spec = importlib.util.spec_from_file_location("own_" + os.path.splitext(OWN_MODULE)[0], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_OWN = _load_own()
globals().update({{k: v for k, v in vars(_OWN).items() if isinstance(v, type) and not k.startswith("_")}})


class ForbiddenState(RuntimeError):
    """A frame entered another state of the rate scheme: the trial is rejected (status UNP), the run goes on."""

    reject = True


class ForbiddenStates(OrderParameter):
    """The own order parameter plus the safeguard (codes of the other states of the scheme, negative codes)."""

    def __init__(self, main, forbidden=None, column={column}):
        self.main = getattr(_OWN, main["class"])(**dict(main.get("kwargs") or {{}}))
        super().__init__(description=getattr(self.main, "description", main["class"]) + " + safeguard",
                         velocity=getattr(self.main, "velocity_dependent", False))
        self.codes = {{int(f["code"]): str(f["state"]) for f in forbidden or []}}
        self.column = int(column)

    def calculate(self, system):
        out = self.main.calculate(system)
        code = int(round(float(out[self.column]))) if len(out) > self.column else 0
        if code in self.codes:
            raise ForbiddenState("entered another state of the scheme: " + self.codes[code])
        if code < 0:
            raise ForbiddenState(f"refused by the order parameter (end-state code {{code}})")
        return out
'''


def guard_source(own_module: str, own_text: str, column: int = 1) -> str:
    sha = hashlib.sha1(own_text.encode("utf-8")).hexdigest()
    return GUARD_TEMPLATE.format(own=own_module, sha=sha, column=column)


def guarded(op: Dict[str, Any], files: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str], List[str]]:
    """The [orderparameter] of a run with an own end-state class wrapped in the safeguard, the guard module and
    the safeguard lines for [designer]. Unchanged (no files) when the class names no end states."""
    es = files.get("end_states")
    if not es:
        return op, {}, []
    forbidden = [{"state": " / ".join(f["states"]), "code": f["code"]} for f in es["forbidden"]]
    new = {"class": "ForbiddenStates", "module": GUARD_MODULE,
           "main": {"class": op["class"], "kwargs": {k: v for k, v in op.items() if k not in ("class", "module")}},
           "forbidden": forbidden, "column": 1}
    lines = [f"{' / '.join(f['states'])}: end-state code {f['code']} ({f['label']})" for f in es["forbidden"]]
    lines.append("a negative end-state code (the order parameter refuses the frame)")
    return new, {GUARD_MODULE: guard_source(op["module"], files["files"].get(op["module"], ""))}, lines


# ------------------------------------------------------------------ crossover check on the state MDs

def read_lammpstrj(path: str, want: Optional[List[int]] = None):
    """Frames (positions sorted by atom id, orthorhombic box lengths) of a LAMMPS dump; only the frame numbers in
    ``want`` when given."""
    wanted = set(want) if want is not None else None
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        k = -1
        while True:
            line = fh.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            k += 1
            fh.readline()
            fh.readline()
            n = int(fh.readline())
            fh.readline()
            box = []
            for _ in range(3):
                lo, hi = fh.readline().split()[:2]
                box.append(float(hi) - float(lo))
            cols = fh.readline().split()[2:]
            rows = [fh.readline() for _ in range(n)]
            if wanted is not None and k not in wanted:
                continue
            arr = np.array([r.split() for r in rows], dtype=float)
            ix, x0 = cols.index("id"), cols.index("x")
            arr = arr[np.argsort(arr[:, ix])]
            out.append((arr[:, x0:x0 + 3].copy(), np.array(box)))
    return out


def md_trajectory(workdir: str, state: Dict[str, Any], skip: float, nmax: int):
    """Up to ``nmax`` evenly spaced frames of a state's MD (after the skipped start), or None without an MD."""
    from infretis.tools.designer.generate import md_dir

    mdir = md_dir(workdir, state)
    try:
        with open(os.path.join(mdir, "md_frames.json"), encoding="utf-8") as fh:
            info = json.load(fh)
        frames = info.get("frames") or []
    except (OSError, ValueError):
        return None
    if not frames:
        return None
    lo = int(len(frames) * min(max(skip, 0.0), 0.9))
    pick = np.unique(np.linspace(lo, len(frames) - 1, min(nmax, len(frames) - lo)).astype(int))
    by_file: Dict[str, List[int]] = {}
    for i in pick:
        f, k = frames[i]
        by_file.setdefault(f, []).append(int(k))
    out = []
    for f, ks in by_file.items():
        path = os.path.join(mdir, f)
        if not path.endswith(".lammpstrj") or not os.path.isfile(path):
            return None
        out += read_lammpstrj(path, ks)
    return out


def _pct(x: np.ndarray) -> Dict[str, float]:
    return {f"p{q}": float(np.percentile(x, q)) for q in (1, 5, 20, 50, 80, 95, 99)}


def crossover(system: Dict[str, Any], t: Dict[str, Any], files: Dict[str, Any], lam_b: float,
              workdir: Optional[str] = None, nmax: int = 300) -> Dict[str, Any]:
    """The order parameter (and its end-state column) of arrow ``t`` on every state MD of its part of the scheme.

    Flags: start-MD frames at lambda_B; a head MD at lambda_B with another code than its own; a state that is
    neither start nor head reaching lambda_B without being rejected (crossover); frames at lambda_B with code 0
    or a code that is no head; start and head distributions that overlap (start p99 >= head p1).
    """
    from infretis.tools.designer.generate import DEFAULTS

    st = _states(system)
    workdir = workdir or system.get("workdir") or "."
    skip = float({**DEFAULTS, **system.get("settings", {})}.get("md_skip", 0.2))
    sec = files["section"]
    op = load_class(sec, files["files"])(**{k: v for k, v in sec.items() if k not in ("class", "module")})
    es = files.get("end_states") or {"heads": [], "forbidden": [], "start": []}
    heads = _targets(t)
    head_code = {h: (k + 1 if es.get("heads") else 0) for k, h in enumerate(heads)}
    nh = len(es.get("heads") or [])
    forb_code = {}
    for f in es["forbidden"]:
        for name in f["states"]:
            forb_code[name] = f["code"]
    n0 = st[t["from"]].get("natoms")
    rows, warns = [], []
    dist: Dict[str, np.ndarray] = {}

    class _S:
        def __init__(self, pos, box):
            self.pos, self.box, self.vel = pos, box, None

    for sid in component(system, t["from"]):
        s = st[sid]
        if n0 and s.get("natoms") and s["natoms"] != n0:
            continue
        role = ("start" if sid == t["from"] else f"head {heads.index(sid) + 1}" if sid in head_code else
                "start (equivalent)" if root_of(system, sid) == root_of(system, t["from"]) and sid not in heads else
                "rejected (other state)" if s["name"] in forb_code else "other state")
        row: Dict[str, Any] = {"state": s["name"], "role": role}
        frames = md_trajectory(workdir, s, skip, nmax)
        if not frames:
            row["note"] = "no MD yet"
            rows.append(row)
            continue
        vals = np.array([(list(op.calculate(_S(p, b))) + [0.0])[:2] for p, b in frames], dtype=float)
        lam, code = vals[:, 0], np.round(vals[:, 1]).astype(int)
        dist[sid] = lam
        at_b = lam >= lam_b
        row.update({"frames": int(len(lam)), **_pct(lam), "at_lambda_b": float(np.mean(at_b)),
                    "codes": {str(c): int(n) for c, n in zip(*np.unique(code, return_counts=True))}})
        bad = 0
        if sid == t["from"] or role == "start (equivalent)":
            guard = forb_code.get(s["name"]) if sid != t["from"] else None
            bad = int(np.sum(at_b & ~((code == guard) | (code < 0)))) if guard else int(np.sum(at_b))
            if bad:
                warns.append(f"crossover: {bad} of {len(lam)} frames of the {s['name']} MD ({role}) reach λ_B = {lam_b:g}")
            # the start: code 0; a copy of it: 0 on the start site, a rejected (or negative) code off it
            off = int(np.sum(code != 0) if sid == t["from"] else np.sum((code > 0) & (code <= nh)))
            if off > 0.02 * len(lam):
                warns.append(f"{s['name']} MD ({role}): {off} of {len(lam)} frames have end-state code ≠ 0 "
                             f"({row['codes']}), the start state is not recognised as such")
        elif sid in head_code:
            wrong = at_b & (code != head_code[sid])
            bad = int(np.sum(wrong))
            if bad:
                warns.append(f"{s['name']} MD (head {head_code[sid]}): {bad} frames at λ ≥ λ_B carry code "
                             f"{sorted(set(code[wrong].tolist()))} instead of {head_code[sid]}")
            mine = float(np.mean(code == head_code[sid]))
            row["own_code"] = mine
            if mine < 0.9:
                warns.append(f"{s['name']} MD (head {head_code[sid]}): only {100 * mine:.0f} % of the frames carry its "
                             f"end-state code {head_code[sid]}")
        else:
            guard = forb_code.get(s["name"])
            passes = at_b & ~((code == guard) | (code < 0)) if guard else at_b & ~(code < 0)
            bad = int(np.sum(passes))
            if bad:
                warns.append(f"crossover: {bad} of {len(lam)} frames of the {s['name']} MD ({role}) reach λ_B = "
                             f"{lam_b:g} without being rejected (codes {sorted(set(code[passes].tolist()))})")
        undefined = int(np.sum(at_b & ((code == 0) | (code > nh)) & (code >= 0) & (sid != t["from"])))
        row["undefined_at_lambda_b"] = undefined
        row["flagged"] = bad
        rows.append(row)
    a = dist.get(t["from"])
    sep = []
    if a is not None:
        a99 = float(np.percentile(a, 99))
        for h in heads:
            if h in dist:
                h1 = float(np.percentile(dist[h], 1))
                sep.append({"head": st[h]["name"], "start_p99": a99, "head_p1": h1, "gap": h1 - a99})
                if h1 <= a99:
                    warns.append(f"overlap: λ of {st[t['from']]['name']} (p99 {a99:.3g}) and {st[h]['name']} (p1 "
                                 f"{h1:.3g}) overlap")
        for sid, x in dist.items():
            if sid != t["from"] and sid not in heads and float(np.percentile(x, 1)) <= a99:
                sep.append({"state": st[sid]["name"], "start_p99": a99, "p1": float(np.percentile(x, 1)),
                            "note": "a state that is no head overlaps the start region (it reads as the start state "
                                    "by λ; harmless only when the safeguard or the end-state code tells it apart)"})
    return {"lambda_b": lam_b, "states": rows, "separation": sep, "warnings": warns,
            "passed": not any(w.startswith(("crossover", "overlap")) or "instead of" in w for w in warns)}

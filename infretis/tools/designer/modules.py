"""Optional modules of a designer project (see ROADMAP.md, section 1.2).

The core pages (drawing, MD, RETIS, Rates) are always there. Optional modules are switched on per
project and stored as ``"modules": [...]`` in ``system.json``. A module may need another module
(``requires``) or something outside the project (``needs``: a callable that returns ``""`` when
available, otherwise the reason why not); the page greys such a module out with that reason.
"""

from __future__ import annotations

import importlib.util
from typing import Any, Callable, Dict, List

CORE_PAGES = ["scheme", "md", "retis", "rates"]


def _has_minus_weights() -> str:
    """The free energy over the whole range needs the [0-] path weights of inftools (#68)."""
    if importlib.util.find_spec("inftools") is None:
        return "inftools is not installed"
    try:
        import inspect

        from inftools.tistools.path_weights import get_path_weights
        if "minus" in inspect.signature(get_path_weights).parameters:
            return ""
    except Exception:
        pass
    return "needs the [0-] path weights of inftools (upstream #68, get_path_weights -minus): only the [0+] side can be shown"


def _has_spglib() -> str:
    return "" if importlib.util.find_spec("spglib") is not None else "needs spglib (pip install spglib) for the site detection"


MODULES: Dict[str, Dict[str, Any]] = {
    "temperature": {
        "title": "Temperature series + Arrhenius",
        "help": "every state and run once per temperature (own MD, own interfaces); the Rates page gets a "
                "temperature selector and Arrhenius plots of every arrow, state and network quantity",
        "requires": [],
        "pages": [],            # no page of its own: a temperature axis on the existing pages
    },
    "crystal": {
        "title": "Crystal defects",
        "help": "point-defect sites and one-hop migrations from a host structure; hops to symmetry copies of "
                "the start site (loops), hop vectors, diffusion tensor on the Rates page",
        "requires": [],
        "needs": _has_spglib,
        "pages": [],            # the detection is a step on the drawing page
    },
    "cv": {
        "title": "CVs + free energy",
        "help": "collective variables evaluated on every stored path; 1D/2D free energy from the reweighted "
                "path ensemble",
        "requires": [],
        "needs": _has_minus_weights,
        "pages": ["cv"],
    },
    "predictive": {
        "title": "Predictive power",
        "help": "which CVs predict whether an attempt succeeds: T_A and skill per CV at chosen crossing "
                "probabilities, best CV pair, mechanism families",
        "requires": ["cv"],
        "pages": [],            # a part of the CV analysis page (step 10), next to the free energy
    },
}

# page order in the step bar: the CV analysis page (CV + free energy, CV + predictive power) follows Rates
# (step 10; user 2026-12-12); "predictive" is kept as a name for old remembered places
PAGE_ORDER = ["scheme", "md", "retis", "rates", "cv", "predictive"]


def enabled(system: Dict[str, Any]) -> List[str]:
    """The project's switched-on modules, known ones only, in registry order."""
    want = set(system.get("modules") or [])
    return [m for m in MODULES if m in want]


def availability(name: str) -> str:
    """'' when the module can be used in this environment, otherwise the reason."""
    needs: Callable[[], str] | None = MODULES[name].get("needs")
    return needs() if needs else ""


def check(mods: List[str]) -> Dict[str, str]:
    """Problems of a module selection: {module: reason}; empty when it is consistent.
    Unknown names and missing required modules are problems; a missing external need is not
    (the module still works partly, the page shows the reason)."""
    out: Dict[str, str] = {}
    sel = set(mods)
    for m in mods:
        if m not in MODULES:
            out[m] = "unknown module"
            continue
        missing = [r for r in MODULES[m]["requires"] if r not in sel]
        if missing:
            out[m] = "needs " + ", ".join(MODULES[r]["title"] for r in missing)
    return out


def set_modules(system: Dict[str, Any], mods: List[str]) -> Dict[str, Any]:
    """Switch modules on/off; required modules are switched on along (predictive → cv).
    Raises ValueError for unknown names."""
    unknown = [m for m in mods if m not in MODULES]
    if unknown:
        raise ValueError("unknown module(s): " + ", ".join(unknown))
    sel = set(mods)
    changed = True
    while changed:
        changed = False
        for m in list(sel):
            for r in MODULES[m]["requires"]:
                if r not in sel:
                    sel.add(r)
                    changed = True
    system["modules"] = [m for m in MODULES if m in sel]
    return system


def pages(system: Dict[str, Any]) -> List[str]:
    """Pages of the step bar for this project: the core pages plus those of the enabled modules."""
    have = set(CORE_PAGES)
    for m in enabled(system):
        have.update(MODULES[m]["pages"])
    return [p for p in PAGE_ORDER if p in have]


def describe(system: Dict[str, Any]) -> List[Dict[str, Any]]:
    """For the landing page / module menu: every module with its state and the reason it is greyed out."""
    on = set(enabled(system))
    out = []
    for name, m in MODULES.items():
        out.append({"id": name, "title": m["title"], "help": m["help"], "requires": list(m["requires"]),
                    "enabled": name in on, "unavailable": availability(name)})
    return out

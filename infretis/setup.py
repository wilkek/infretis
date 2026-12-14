"""Setup all that is needed for the infretis simulation."""

import logging
import os
from typing import Optional, Tuple

import numpy as np
import tomli

from infretis.asyncrunner import aiorunner, future_list
from infretis.classes.engines.factory import create_engines
from infretis.classes.formatter import get_log_formatter
from infretis.classes.packedstore import path_on_disk
from infretis.classes.path import load_paths_from_disk
from infretis.classes.repex import REPEX_state
from infretis.core.tis import run_md

logger = logging.getLogger("main")
logger.setLevel(logging.DEBUG)


class TOMLConfigError(Exception):
    """Raised when there is an error in the .toml configuration."""

    pass
    # def __init__(self, message):
    #    super().__init__(message)


def repair_active_paths(config: dict, paths: list, ensembles: dict) -> list:
    """Discard active paths that do not start and end in a state.

    Such a path is incomplete (an MD that failed or was cut short, accepted
    by an older version): it cannot be an ensemble's path, and its weights
    break the replica exchange. Its ensemble gets another active path that
    is valid there (the nearest ensemble's), under a new path number (an
    alias of it in the packed store, a symlink otherwise), as infinit does
    between rounds; the incomplete path is released and never counted.

    [0^-] (ensemble 000) can take a path only from itself: when its own
    path is broken there is no other active path to copy. With the packed
    store it then gets a short path made of stored frames instead (see
    :py:func:`minus_path_from`), which the first accepted move in [0^-]
    replaces. Ensembles 001 and up are repaired first, so a broken [0^+]
    path does not block this.
    """
    from infretis.classes.packedstore import get_store, storage_mode
    from infretis.classes.path import load_path
    from infretis.core.tis import path_end_problem

    bad = {}
    for i, path in enumerate(paths):
        problem = path_end_problem(path, ensembles[i])
        if problem:
            bad[i] = problem
    cur = config["current"]
    if not bad:
        fix_stale_locks(cur, {})
        return paths
    replaced = {}
    load_dir = config["simulation"]["load_dir"]
    packed = storage_mode(config) == "packed"
    store = get_store(load_dir) if packed else None
    # [0^-] last: it may need a repaired [0^+] path (see minus_path_from)
    for i in sorted(bad, key=lambda k: (k == 0, k)):
        problem = bad[i]
        ens = ensembles[i]
        left, middle, right = ens["interfaces"]
        start_cond = ens["start_cond"]
        old = paths[i]
        cands = []
        for j, cand in enumerate(paths):
            if j in bad or path_end_problem(cand, ens):
                continue
            if cand.get_start_point(left, right) not in start_cond:
                continue
            if i >= 1 and cand.ordermax[0] <= middle:
                continue  # does not cross the ensemble's interface
            cands.append((abs(j - i), j))
        if not cands and i == 0 and packed:
            sources = [
                (j, cand)
                for j, cand in enumerate(paths)
                if j >= 1 and j not in bad
            ]
            new_pn = int(cur["traj_num"])
            new_path = minus_path_from(
                sources, ens, store, new_pn, int(cur.get("cstep", 0))
            )
            if new_path is not None:
                cur["traj_num"] = new_pn + 1
                new_path.maxlen = old.maxlen
                logger.warning(
                    "Active path %s of ensemble 000 %s, and no other path is "
                    "valid in [0^-]: it continues with path %s, 3 stored "
                    "frames of active path %s (see minus_path_from); the "
                    "first accepted [0^-] move replaces it.",
                    old.path_number, problem, new_pn, new_path.source_pn,
                )
                paths[i] = new_path
                cur["active"][i] = new_pn
                replaced[int(old.path_number)] = new_pn
                cur.get("frac", {}).pop(str(old.path_number), None)
                if int(old.path_number) not in [int(a) for a in cur["active"]]:
                    store.release(load_dir, int(old.path_number))
                del bad[i]
                continue
        if not cands:
            raise RuntimeError(
                f"Active path {old.path_number} of ensemble {i:03d} {problem}, "
                "and no other active path is valid there: replace it by hand "
                "(restart.toml [current] active) or start the run anew."
            )
        j = min(cands)[1]
        src = paths[j].path_number
        new_pn = int(cur["traj_num"])
        cur["traj_num"] = new_pn + 1
        if packed:
            store.alias(new_pn, int(src))
            new_path = store.load(new_pn)
        else:
            os.symlink(
                os.path.abspath(os.path.join(load_dir, str(src))),
                os.path.join(load_dir, str(new_pn)),
                target_is_directory=True,
            )
            new_path = load_path(os.path.join(load_dir, str(new_pn)))
        new_path.generated = old.generated
        new_path.maxlen = old.maxlen
        new_path.path_number = new_pn
        logger.warning(
            "Active path %s of ensemble %03d %s: discarded; the ensemble "
            "continues with path %s (a copy of active path %s).",
            old.path_number, i, problem, new_pn, src,
        )
        paths[i] = new_path
        cur["active"][i] = new_pn
        replaced[int(old.path_number)] = new_pn
        cur.get("frac", {}).pop(str(old.path_number), None)
        if packed and int(old.path_number) not in [int(a) for a in cur["active"]]:
            store.release(load_dir, int(old.path_number))
        del bad[i]  # repaired: a valid source for the ensembles after it
    fix_stale_locks(cur, replaced)
    return paths


def stale_locks(cur: dict) -> list:
    """The moves in flight at the stop ([current] locked) that name a path
    which is not active (any more): a restart would fail to pick them."""
    active = {int(a) for a in cur.get("active", [])}
    return [
        lock for lock in cur.get("locked", []) or []
        if any(int(pn) not in active for pn in lock[1])
    ]


def fix_stale_locks(cur: dict, replaced: dict) -> list:
    """Point the moves in flight ([current] locked) at the paths that
    replaced theirs (``replaced``: old -> new path number); drop the ones
    that still name a path that is not active (they are picked anew).
    Returns notes of what changed."""
    notes = []
    locks = cur.get("locked", []) or []
    for lock in locks:
        new = [str(replaced.get(int(pn), pn)) for pn in lock[1]]
        if new != [str(pn) for pn in lock[1]]:
            notes.append(f"move in flight {lock[1]} -> {new}")
            lock[1] = new
    stale = stale_locks(cur)
    if stale:
        cur["locked"] = [lock for lock in locks if lock not in stale]
        notes.append(f"dropped moves in flight naming inactive paths: {[lock[1] for lock in stale]}")
    for note in notes:
        logger.warning("Restart: %s", note)
    return notes


def minus_path_from(sources: list, ens0: dict, store, new_pn: int, cycle: int):
    """A [0^-] path made of stored frames of a path of another ensemble.

    Every path of ensemble 001 and up starts in A: its first frame p0 lies
    below lambda_A, its second p1 at or above it. [p1 reversed, p0 reversed,
    p1] starts and ends at lambda_A and visits A in between: an accepted
    [0^-] path by its ends, 3 frames long, stored under ``new_pn`` without
    copying frames (they stay in their chunks). It is a stopgap, not an MD
    trajectory: the velocities flip at p0. The first accepted move in
    [0^-] replaces it (a shooting move from p0 draws new velocities; a zero
    swap propagates from the first frame of the [0^+] path).

    ``sources`` are (ensemble index, path) of valid active paths, nearest
    ensemble first. Returns the stored path (``source_pn`` set), or None
    when none fits (no frames, lambda_-1 above p0, ...).
    """
    from infretis.classes.path import Path
    from infretis.core.tis import path_end_problem

    left, _, right = ens0["interfaces"]
    for _, src in sorted(sources, key=lambda x: x[0]):
        if src.length < 2:
            continue
        p0, p1 = src.phasepoints[0], src.phasepoints[1]
        if not (left < p0.order[0] < right <= p1.order[0]):
            continue
        new = Path(maxlen=max(3, src.maxlen or 3))
        for point, flip in ((p1, True), (p0, True), (p1, False)):
            frame = point.copy()
            if flip:
                frame.vel_rev = not bool(point.vel_rev)
            new.append(frame)
        if path_end_problem(new, ens0):
            continue
        new.path_number = new_pn
        new.status = "ACC"
        stored = store.store(new, cycle, status="ACC")
        stored.path_number = new_pn
        stored.status = "ACC"
        stored.source_pn = src.path_number
        return stored
    return None


def release_unused_paths(config: dict) -> int:
    """Release the stored paths a (re)started run cannot use any more.

    With delete_old and the packed store: every live path but the active
    ones and, with keep_maxop_trajs, the one with the highest order
    parameter. Paths the run replaced wait in a delete queue that lives
    only in memory, and infinit continues every round with aliases of the
    active paths: without this, every restart and every infinit round
    left their trajectories on disk for good. Returns the number released.
    """
    from infretis.classes.packedstore import get_store, storage_mode

    if storage_mode(config) != "packed" or not config["output"].get(
        "delete_old", False
    ):
        return 0
    load_dir = config["simulation"]["load_dir"]
    store = get_store(load_dir)
    active = {int(a) for a in config["current"]["active"]}
    live = store.live_paths()
    keep = set(active)
    if config["output"].get("keep_maxop_trajs", False):
        best, best_op = None, float("-inf")
        for pn in live:
            try:
                op = float(store.order_array(pn)[:, 1].max())
            except Exception:  # pylint: disable=broad-except
                continue
            if op > best_op:
                best, best_op = pn, op
        if best is not None:
            keep.add(best)
    unused = sorted(live - keep)
    for pn in unused:
        store.release(load_dir, pn)
    if unused:
        logger.info(
            "Released %i stored paths the run does not use any more "
            "(kept: %i active%s).",
            len(unused),
            len(active),
            " and the highest-lambda path" if len(keep) > len(active) else "",
        )
    return len(unused)


def setup_internal(config: dict) -> Tuple[dict, REPEX_state]:
    """Run the various setup functions.

    Args
        config: the configuration dictionary

    Returns:
        A blank md_items dict
        An initialized REPEX state
    """
    # setup logger
    setup_logger()

    # setup repex
    state = REPEX_state(config, minus=True)

    # setup ensembles
    state.initiate_ensembles()

    # load paths from disk and add to repex
    paths = load_paths_from_disk(config)
    paths = repair_active_paths(config, paths, state.ensembles)
    state.load_paths(paths)
    release_unused_paths(config)
    if state.storage == "packed":
        # no path is out at a worker yet: compact all there is (bounded)
        for _ in range(1000):
            if not state.compact_store(protect=()):
                break

    # create first md_items dict
    md_items = {
        "mc_moves": state.mc_moves,
        "interfaces": state.interfaces,
        "cap": state.cap,
    }

    # setup the engine_occupation list
    _, engine_occ = create_engines(config)
    state.engine_occ = engine_occ

    return md_items, state


def setup_runner(state: REPEX_state) -> Tuple[aiorunner, future_list]:
    """Set the task runner class up.

    Args:
        state: A REPEX state from which to get the config dict
    """
    # setup client with state.workers workers
    runner = aiorunner(state.config, state.config["runner"]["workers"])

    # Attach the run_md task and start the runner's workers
    runner.set_task(run_md)
    runner.start()

    # A managed list of futures
    futures = future_list()

    return runner, futures


def _valid_in_slot(order: "np.ndarray", slot: int, intf: list) -> bool:
    """Is a path with this order (column 1) valid in ensemble slot ``slot``
    (1: [0^+], 2: [1^+], ...)? It starts left of lambda_0 (in A), crosses the
    slot's interface and ends in A or beyond the last interface (B)."""
    lam = order[:, 1]
    if slot < 1 or len(lam) < 2:
        return False
    return bool(lam[0] < intf[0] and lam.max() > intf[slot - 1]
                and (lam[-1] < intf[0] or lam[-1] > intf[-1]))


def adopt_unsaved_paths(config: dict) -> list:
    """Active paths of restart.toml that the packed store lost, replaced by
    the path the unsaved step had accepted in their place.

    A step that stores its new path, then fails before restart.toml is
    written (a full disk) leaves restart.toml naming the replaced path. When
    that path is gone as well (released by the full-disk clean-up of
    versions before 2026-12-15), the restart has an active path without data.
    The store still holds the step's new path: a number at or above
    [current] traj_num that no active path has. It takes the lost path's
    place when it is valid in that ensemble; traj_num moves past it and the
    moves in flight that named the lost path are dropped (picked anew).
    Returns notes (also logged)."""
    from infretis.classes.packedstore import get_store, storage_mode

    cur = config["current"]
    load_dir = config["simulation"].get("load_dir", "load")
    if storage_mode(config) != "packed":
        return []
    active = [int(a) for a in cur["active"]]
    lost = [(i, pn) for i, pn in enumerate(active) if not path_on_disk(config, pn)]
    if not lost:
        return []
    store = get_store(load_dir)
    traj_num = int(cur.get("traj_num", 0))
    unsaved = sorted(pn for pn in store.live_paths() if pn >= traj_num and pn not in active)
    intf = [float(x) for x in config["simulation"]["interfaces"]]
    notes = []
    for i, pn in lost:
        for cand in unsaved:
            try:
                ok = _valid_in_slot(store.order_array(cand), i, intf)
            except Exception:  # pylint: disable=broad-except
                ok = False
            if ok:
                active[i] = cand
                unsaved.remove(cand)
                cur["traj_num"] = max(int(cur.get("traj_num", 0)), cand + 1)
                notes.append(f"active path {pn} of ensemble {i:03d} is not in the store: "
                             f"path {cand}, which the unsaved last step had accepted there, takes its place")
                break
    if notes:
        cur["active"] = active
        gone = {str(pn) for _, pn in lost}
        cur["locked"] = [lk for lk in cur.get("locked", []) or [] if not gone & {str(x) for x in lk[1]}]
        for note in notes:
            logger.warning("Restart: %s", note)
            print(" *** Restart: " + note)
    return notes


def setup_config(
    inp: str = "infretis.toml", re_inp: str = "restart.toml"
) -> Optional[dict]:
    """Set dict from *toml file up.

    Arg
        inp: a string specifying the input file (def: infretis.toml)
        re_inp: a string specifying the restart file (def: restart.toml)

    Return
        A dictionary containing the configuration parameters or None
    """
    # sets up the dict from *toml file.

    # load input:
    if os.path.isfile(inp):
        with open(inp, mode="rb") as read:
            config = tomli.load(read)
    else:
        logger.info("%s file not found, exit.", inp)
        return None

    # check if restart.toml exist
    if inp != re_inp and os.path.isfile(re_inp):
        msg = f"Restart file '{re_inp}' found, but its not the run file!"
        raise ValueError(msg)

    # in case we restart, toml file has a 'current' subdict.
    if "current" in config:
        curr = config["current"]

        # if cstep and steps are equal, we stop here.
        if curr.get("cstep") == curr.get("restarted_from", -1):
            return None

        # set 'restarted_from'
        curr["restarted_from"] = config["current"]["cstep"]

        # check active paths: one lost by a step that was not saved (a full
        # disk) is taken over by the path that step had accepted instead
        adopt_unsaved_paths(config)
        for act in config["current"]["active"]:
            if not path_on_disk(config, act):
                msg = (f"Path {act} not found in storage, exit (an active path of "
                       f"{re_inp} that the store does not hold; no unsaved path "
                       "to take its place)")
                logger.info(msg)
                print(" *** " + msg)
                return None
    else:
        # no 'current' in toml, start from step 0.
        size = len(config["simulation"]["interfaces"])
        config["current"] = {
            "traj_num": size,
            "cstep": 0,
            "active": list(range(size)),
            "locked": [],
            "size": size,
            "frac": {},
            "wsubcycles": [0 for _ in range(config["runner"]["workers"])],
            "tsubcycles": 0,
        }

        # write/overwrite infretis_data.txt
        write_header(config)

    # quantis or any other method requiring different engines in each ensemble
    has_ens_engs = config["simulation"].get("ensemble_engines", False)
    if not has_ens_engs:
        ens_engs = []
        for itnf in config["simulation"]["interfaces"]:
            ens_engs.append(["engine"])
        config["simulation"]["ensemble_engines"] = ens_engs

    # set all keywords only once, so they appear in restart.toml
    # and we can avoid the .get() in other parts
    if "seed" not in config["simulation"].keys():
        config["simulation"]["seed"] = 0

    # [simulation] defaults
    config["simulation"].setdefault("load_dir", "load")
    config["simulation"].setdefault("zeroswap", 0.5)
    config["simulation"].setdefault("pick_scheme", 0)

    # [simulation.tis_set] defaults
    config["simulation"]["tis_set"].setdefault("quantis", False)
    config["simulation"]["tis_set"].setdefault("lambda_minus_one", False)
    config["simulation"]["tis_set"].setdefault("accept_all", False)
    # we do not set default interface_cap here, it defaults to
    # interfaces[-1] in wf already.

    # [output] defaults
    config["output"].setdefault("keep_maxop_trajs", False)
    config["output"].setdefault("delete_old", False)
    config["output"].setdefault("delete_old_all", False)
    config["output"].setdefault("keep_traj_fnames", [])
    config["output"].setdefault("keep_status", [])

    # validation for output settings
    keep_maxop_trajs = config["output"]["keep_maxop_trajs"]
    delete_old = config["output"]["delete_old"]
    delete_old_all = config["output"]["delete_old_all"]
    if not delete_old and keep_maxop_trajs:
        raise TOMLConfigError("keep_maxop_trajs=True requires delete_old=True")
    if delete_old_all and keep_maxop_trajs:
        msg = (
            "delete_old_all=True will delete all trajectories. Set "
            "keep_maxop_trajs to False in the [output] section"
        )
        raise TOMLConfigError(msg)

    # handle quantis configuration
    quantis = config["simulation"]["tis_set"]["quantis"]
    if quantis and not has_ens_engs:
        config["simulation"]["ensemble_engines"][0] = ["engine0"]

    check_config(config)

    return config


def check_config(config: dict) -> None:
    """Perform some checks on the settings from the .toml file.

    Args
        config: the configuration dictionary
    """
    intf = config["simulation"]["interfaces"]
    n_ens = len(config["simulation"]["interfaces"])
    n_workers = config["runner"]["workers"]
    sh_moves = config["simulation"]["shooting_moves"]
    n_sh_moves = len(sh_moves)
    lambda_minus_one = config["simulation"]["tis_set"]["lambda_minus_one"]
    intf_cap = config["simulation"]["tis_set"].get("interface_cap", False)

    if lambda_minus_one is not False and lambda_minus_one >= intf[0]:
        raise TOMLConfigError(
            "lambda_minus_one interface must be less than the first interface!"
        )

    if n_ens < 2:
        raise TOMLConfigError("Define at least 2 interfaces!")

    if n_workers > n_ens - 1:
        raise TOMLConfigError("Too many workers defined!")

    if sorted(intf) != intf:
        raise TOMLConfigError("Your interfaces are not sorted!")

    if len(set(intf)) != len(intf):
        raise TOMLConfigError("Your interfaces contain duplicate values!")

    if n_ens > n_sh_moves:
        raise TOMLConfigError(
            f"N_interfaces {n_ens} > N_shooting_moves {n_sh_moves}!"
        )

    if intf_cap and intf_cap > intf[-1]:
        raise TOMLConfigError(
            f"Interface_cap {intf_cap} > interface[-1]={intf[-1]}"
        )
    if intf_cap and intf_cap < intf[0]:
        raise TOMLConfigError(
            f"Interface_cap {intf_cap} < interface[-2]={intf[-2]}"
        )

    # engine checks
    unique_engines = []
    for engines in config["simulation"]["ensemble_engines"]:
        for engine in engines:
            if engine not in unique_engines:
                unique_engines.append(engine)

    for key1 in unique_engines:
        if key1 not in config.keys():
            raise TOMLConfigError(f"Engine '{key1}' not defined!")

    # gromacs check
    for key1 in unique_engines:
        if config[key1]["class"] == "gromacs":
            eng1 = config[key1].copy()
            inp_path1 = eng1.pop("input_path")
            for key2 in unique_engines:
                eng2 = config[key2].copy()
                inp_path2 = eng2.pop("input_path")
                if eng1 != eng2 and inp_path1 == inp_path2:
                    raise TOMLConfigError(
                        "Found differing engine settings with identic"
                        + "al 'input_path'. This would overwrite the"
                        + " settings of one of the engines in"
                        + " 'infretis.mdp'!"
                    )

    # check wsubcycles and tsubcycles in case restarting from old version
    if "wsubcycles" not in config["current"]:
        list_of_zeros = [0 for _ in range(config["runner"]["workers"])]
        config["current"]["wsubcycles"] = list_of_zeros
    if "tsubcycles" not in config["current"]:
        config["current"]["tsubcycles"] = 0
    # if increased number of workers
    wsub_num = len(config["current"]["wsubcycles"])
    if wsub_num < config["runner"]["workers"]:
        extra = config["runner"]["workers"] - wsub_num
        config["current"]["wsubcycles"] += [0] * extra


def write_header(config: dict) -> None:
    """Write infretis_data.txt header.

    Args
        config: the configuration dictionary
    """
    size = config["current"]["size"]
    data_dir = config["output"]["data_dir"]
    data_file = os.path.join(data_dir, "infretis_data.txt")
    if os.path.isfile(data_file):
        for i in range(1, 1000):
            data_file = os.path.join(data_dir, f"infretis_data_{i}.txt")
            if not os.path.isfile(data_file):
                break

    config["output"]["data_file"] = data_file
    with open(data_file, "w", encoding="utf-8") as write:
        write.write("# " + "=" * (34 + 8 * size) + "\n")
        ens_str = "\t".join([f"{i:03.0f}" for i in range(size)])
        write.write("# " + f"\txxx\tlen\tmax OP\t\t{ens_str}\n")
        write.write("# " + "=" * (34 + 8 * size) + "\n")


def setup_logger(inp: str = "sim.log") -> None:
    """Set main logger.

    Args
        inp: a string specifying the main log file
    """
    # Define a console logger. This will log to sys.stderr:
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(get_log_formatter(logging.WARNING))
    logger.addHandler(console)
    fileh = logging.FileHandler(inp, mode="a")
    log_levl = getattr(logging, "info".upper(), logging.INFO)
    fileh.setLevel(log_levl)
    fileh.setFormatter(get_log_formatter(log_levl))
    logger.addHandler(fileh)

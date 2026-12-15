"""Command line tool for the packed path store.

Usage::

    infretis-store ls LOAD_DIR [--all]
    infretis-store check LOAD_DIR
    infretis-store pack LOAD_DIR [--remove]
    infretis-store unpack LOAD_DIR PN [PN ...] [--out DIR] [--start A] [--stop B]
    infretis-store export-h5 LOAD_DIR OUT.h5 [--no-traj]
    infretis-store compact-text LOAD_DIR [--dry]
    infretis-store compress LOAD_DIR [--level N] [--dry]

``pack`` converts a classic ``load`` directory (one directory per path)
into a packed store in the same directory. Symbolic links between path
directories (as made by ``inft infinit``) become aliases. With
``--remove`` the path directories are deleted after a verified import.
Never run ``pack`` on the load directory of a running simulation.

``unpack`` writes classic path directories (``order.txt``, ``energy.txt``,
``traj.txt`` and ``accepted/<trajectory>``) for selected paths, so that
existing analysis tools can be used on them. With ``--start A`` and/or
``--stop B`` only the steps A..B (inclusive, the step numbers of
``order.txt``) are written; for text formats the trajectory file then holds
just those frames, indexed from 0, while the first column of ``traj.txt``
keeps the original step numbers. In opaque mode (binary formats) the
segment files the selected steps refer to are copied as they are.

``compact-text`` rewrites ``energy.txt`` and ``traj.txt`` without the blocks of
paths whose frames are gone (``order.txt`` stays whole; see
:py:meth:`PackedStore.compact_text`); infretis does this by itself at a start
when it pays off. Never run it on the load directory of a running simulation.

``compress`` compresses every full (sealed) chunk frame by frame (zlib;
the frames read back bit for bit, see :py:meth:`PackedStore.compress_chunk`);
infretis does one chunk per stored path by itself (``[output]
compress_chunks = false`` turns it off). Use it for the chunks a run left
before that. Never run it on the load directory of a running simulation.

``export-h5`` writes the text blocks into a HDF5 archive with the layout
``inft store_txt`` produces (``{pn}/order.txt`` etc.), for the analysis
tools that read that archive. Requires ``h5py``.
"""

import argparse
import os
import shutil
import sys
import time
from typing import List, Optional

import numpy as np

from infretis.classes import storelock
from infretis.classes.packedstore import (
    CHUNK_RE,
    PackedStore,
    frame_lines_of,
    read_frame_text,
)


def _path_dirs(load_dir: str) -> List[str]:
    """Return the classic path directories of a load directory, sorted."""
    dirs = []
    for entry in os.scandir(load_dir):
        if entry.name.isdigit() and (entry.is_dir() or entry.is_symlink()):
            if os.path.isfile(os.path.join(entry.path, "traj.txt")):
                dirs.append(entry.name)
    return sorted(dirs, key=int)


def cmd_ls(args: argparse.Namespace) -> int:
    """List the stored paths."""
    store = PackedStore(args.load_dir, readonly=True)
    print(store)
    print(f"{'pn':>8} {'cycle':>8} {'status':>6} {'length':>7} {'chunks':>8} live")
    pns = sorted(set(store.records) | set(store.aliases))
    for pn in pns:
        live = store.has_path(pn)
        if not live and not args.all:
            continue
        rec = store.record(pn)
        alias = f" -> {store.aliases[pn]}" if pn in store.aliases else ""
        uses = ",".join(str(c) for c in rec.uses)
        print(
            f"{pn:>8} {rec.cycle:>8} {rec.status:>6} {rec.length:>7} "
            f"{uses:>8} {'yes' if live else 'no'}{alias}"
        )
    return 0


def _check_path(store: PackedStore, pn: int) -> Optional[str]:
    """Check one path; return a message when something is wrong."""
    rec = store.record(pn)
    frames = store.frames(pn)
    order = store.order_array(pn)
    energy = store.energy_array(pn)
    if len(frames) != rec.length or len(order) != rec.length:
        return f"{len(frames)} frames, {len(order)} order rows, length {rec.length}"
    if len(energy) not in (0, rec.length):
        return f"{len(energy)} energy rows for length {rec.length}"
    for fname, idx, _ in frames:
        if store.opaque:
            if not os.path.isfile(fname):
                return f"missing segment file {os.path.basename(fname)}"
            continue
        try:
            text = read_frame_text(fname, idx, 0)
        except (OSError, IndexError) as err:
            return f"frame {idx} of {os.path.basename(fname)}: {err}"
        if not text.endswith("\n"):
            return f"frame {idx} of {os.path.basename(fname)} is incomplete"
    return None


def cmd_check(args: argparse.Namespace) -> int:
    """Check that every live path can be read."""
    store = PackedStore(args.load_dir, readonly=True)
    print(store)
    bad = 0
    live = sorted(store.live_paths())
    for pn in live:
        msg = _check_path(store, pn)
        if msg:
            bad += 1
            print(f"path {pn}: {msg}")
    # chunk usage
    sizes = {}
    for entry in os.scandir(store.load_dir):
        match = CHUNK_RE.match(entry.name)
        if match and match.group(2) == store.ext:
            sizes[int(match.group(1))] = entry.stat().st_size
    for chunk in sorted(sizes):
        refs = store.chunk_refs.get(chunk, set())
        print(
            f"chunk {chunk:6d}: {sizes[chunk] / 2**20:9.1f} MiB, "
            f"{len(refs)} live paths"
        )
    print(f"{len(live)} live paths checked, {bad} problems")
    return 1 if bad else 0


RECENT_WRITE = 600.0   # s: a store written this recently may have a run from before the writer lock


def _open_writer(load_dir: str, tool: str, force: bool = False, yields: bool = True) -> Optional[PackedStore]:
    """The store opened for writing, or None (printed why): it is locked, or a run wrote it just now."""
    load_dir = os.path.abspath(load_dir)
    rec = storelock.read_lock(load_dir)
    if rec is not None and not storelock.stale_reason(load_dir, rec) and not storelock._is_ours(rec):
        print(f"skipped {load_dir}: in use by {storelock.describe(rec)}", file=sys.stderr)
        return None
    if not force and rec is None:
        # a run started with code from before the writer lock writes without one: its index moves
        try:
            age = time.time() - os.stat(os.path.join(load_dir, "index.txt")).st_mtime
        except OSError:
            age = None
        if age is not None and age < RECENT_WRITE:
            print(f"skipped {load_dir}: written {age:.0f} s ago, a run may be writing it (one from before the "
                  f"writer lock); --force to go on anyway", file=sys.stderr)
            return None
    try:
        return PackedStore(load_dir, tool=tool, yields=yields)
    except storelock.StoreLocked as err:
        print(f"skipped {load_dir}: {err}", file=sys.stderr)
        return None


def cmd_pack(args: argparse.Namespace) -> int:
    """Convert a classic load directory into a packed store."""
    load_dir = os.path.abspath(args.load_dir)
    if os.path.isfile(os.path.join(os.path.dirname(load_dir), "restart.toml")):
        print(
            "Note: a restart.toml exists next to the load directory; make "
            "sure no simulation is running there.",
            file=sys.stderr,
        )
    dirs = _path_dirs(load_dir)
    if not dirs:
        print("No path directories found.", file=sys.stderr)
        return 1
    store = _open_writer(load_dir, "infretis-store pack", force=args.force, yields=False)
    if store is None:
        return 3
    aliases = []
    imported = 0
    text_only = 0
    for name in dirs:
        pn = int(name)
        pdir = os.path.join(load_dir, name)
        if store.has_path(pn):
            continue
        if os.path.islink(pdir):
            target = os.path.basename(os.path.realpath(pdir))
            if target.isdigit():
                aliases.append((pn, int(target)))
                continue
        # directories whose trajectory files were deleted (delete_old)
        # keep only their text blocks
        try:
            if store.import_dir(pdir, pn) is None:
                text_only += 1
            else:
                imported += 1
        except (FileNotFoundError, IndexError, ValueError) as err:
            print(f"path {pn}: not imported ({err})", file=sys.stderr)
    for new, old in aliases:
        if store.has_path(old) and not store.has_path(new):
            store.alias(new, old)
    print(
        f"Imported {imported} paths, {text_only} without trajectory files, "
        f"{len(aliases)} aliases; {store}"
    )
    if args.remove:
        # verify before deleting anything
        for name in dirs:
            pn = int(name)
            if store.has_path(pn):
                msg = _check_path(store, pn)
                if msg:
                    print(f"path {pn}: {msg}; nothing removed", file=sys.stderr)
                    return 1
        removed = 0
        for name in dirs:
            pdir = os.path.join(load_dir, name)
            pn = int(name)
            if pn not in store.records and pn not in store.aliases:
                continue
            if os.path.islink(pdir):
                os.remove(pdir)
            else:
                shutil.rmtree(pdir)
            removed += 1
        print(f"Removed {removed} path directories")
    return 0


def cmd_unpack(args: argparse.Namespace) -> int:
    """Write classic path directories for selected paths."""
    store = PackedStore(args.load_dir, readonly=True)
    out_dir = os.path.abspath(args.out or args.load_dir)
    for pn in args.pn:
        if not store.has_path(pn):
            print(f"path {pn}: not in the store (or released)", file=sys.stderr)
            continue
        try:
            pdir = store.unpack(pn, out_dir, start=args.start, stop=args.stop)
        except ValueError as err:
            print(f"path {pn}: {err}", file=sys.stderr)
            continue
        print(f"wrote {pdir}")
    return 0


def cmd_export_h5(args: argparse.Namespace) -> int:
    """Export the text blocks to a HDF5 archive (inft store_txt layout)."""
    try:
        import h5py
    except ImportError:
        print("h5py is not installed", file=sys.stderr)
        return 1
    store = PackedStore(args.load_dir, readonly=True)
    dtype_traj = [("time", "u4"), ("trajfile", "S30"), ("index", "u4"), ("vel", "i1")]
    pns = sorted(set(store.records) | set(store.aliases))
    with h5py.File(args.out, "a") as h5:
        for pn in pns:
            grp = h5.require_group(str(pn))
            blocks = {"order.txt": store.order_array(pn), "energy.txt": store.energy_array(pn)}
            if not args.no_traj:
                rows = [
                    (i, os.path.basename(f).encode(), idx, -1 if rev else 1)
                    for i, (f, idx, rev) in enumerate(store.frames(pn))
                ]
                blocks["traj.txt"] = np.array(rows, dtype=dtype_traj)
            for name, arr in blocks.items():
                if name in grp:
                    del grp[name]
                grp.create_dataset(name, data=arr, compression="gzip", chunks=True)
    print(f"wrote {len(pns)} paths to {args.out}")
    return 0


def cmd_compact_text(args: argparse.Namespace) -> int:
    """Drop the energy / traj blocks of paths without frames."""
    store = PackedStore(args.load_dir, readonly=True) if args.dry else _open_writer(args.load_dir, "infretis-store compact-text", args.force)
    if store is None:
        return 3
    waste, total = store.text_waste()
    print(f"energy.txt + traj.txt: {total / 2**30:.2f} GiB, about {waste / 2**30:.2f} GiB to free")
    if args.dry:
        return 0
    if store.yield_wanted():
        print("a run waits for this store: not compacted (the run compacts its text itself)")
        store.close()
        return 0
    for note in store.compact_text(force=True):
        print(note)
    store.close()
    return 0


def cmd_compress(args: argparse.Namespace) -> int:
    """Compress the sealed chunks of a store."""
    store = PackedStore(args.load_dir, readonly=True) if args.dry else _open_writer(args.load_dir, "infretis-store compress", args.force)
    if store is None:
        return 3
    for note in store.notes:
        print(note)
    chunks = [c for c in sorted(store.chunk_refs) if c < store.cur_chunk
              and os.path.isfile(store.chunk_idx_file(c)) and os.path.isfile(store.chunk_file(c))]
    total = sum(os.path.getsize(store.chunk_file(c)) for c in chunks)
    print(f"{len(chunks)} sealed chunks to compress, {total / 2**30:.2f} GiB")
    if args.dry:
        return 0
    saved = 0
    for k, chunk in enumerate(chunks):
        if store.yield_wanted():
            print(f"a run waits for this store: stopped after {k}/{len(chunks)} chunks (the run compresses the rest itself)")
            break
        gain = store.compress_chunk(chunk, level=args.level)
        saved += gain
        print(f"chunk {chunk}: saved {gain / 2**20:.1f} MiB ({k + 1}/{len(chunks)}, {saved / 2**30:.2f} GiB so far)", flush=True)
    store.close()
    print(f"saved {saved / 2**30:.2f} GiB")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Run the tool."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ls", help="list stored paths")
    p.add_argument("load_dir")
    p.add_argument("--all", action="store_true", help="include released paths")
    p.set_defaults(func=cmd_ls)
    p = sub.add_parser("check", help="verify that every live path is readable")
    p.add_argument("load_dir")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("pack", help="convert a classic load directory")
    p.add_argument("load_dir")
    p.add_argument("--remove", action="store_true", help="delete the path directories after a verified import")
    p.add_argument("--force", action="store_true", help="go on although the store was written in the last 10 min")
    p.set_defaults(func=cmd_pack)
    p = sub.add_parser("unpack", help="write classic path directories")
    p.add_argument("load_dir")
    p.add_argument("pn", type=int, nargs="+")
    p.add_argument("--out", help="output directory (default: the load directory)")
    p.add_argument("--start", type=int, help="first step to unpack (default: 0)")
    p.add_argument("--stop", type=int, help="last step to unpack, inclusive (default: the path's last step)")
    p.set_defaults(func=cmd_unpack)
    p = sub.add_parser("export-h5", help="export order/energy/traj blocks to HDF5")
    p.add_argument("load_dir")
    p.add_argument("out")
    p.add_argument("--no-traj", action="store_true")
    p.set_defaults(func=cmd_export_h5)
    p = sub.add_parser("compact-text", help="drop energy/traj blocks of paths without frames")
    p.add_argument("load_dir")
    p.add_argument("--dry", action="store_true", help="only report what it would free")
    p.add_argument("--force", action="store_true", help="go on although the store was written in the last 10 min")
    p.set_defaults(func=cmd_compact_text)
    p = sub.add_parser("compress", help="compress the full chunks frame by frame (exact)")
    p.add_argument("load_dir")
    p.add_argument("--level", type=int, default=1, help="zlib level (default 1: about x2 at ~90 MB/s)")
    p.add_argument("--dry", action="store_true", help="only report what it would compress")
    p.add_argument("--force", action="store_true", help="go on although the store was written in the last 10 min")
    p.set_defaults(func=cmd_compress)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    finally:
        # a tool gives the writer lock back when it is done (in a run's process it would not be called)
        if getattr(args, "load_dir", None):
            storelock.release(args.load_dir)


if __name__ == "__main__":
    sys.exit(main())

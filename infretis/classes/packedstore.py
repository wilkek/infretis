"""Packed, append-only storage of accepted paths.

The default storage (:py:class:`.PathStorage`) creates one directory per
accepted path, holding three text files and an ``accepted`` directory with
the trajectory files. A long RETIS run therefore creates 5-7 inodes per
accepted path. This module stores the same information in a handful of
files inside ``load_dir``::

    index.txt         commit log: one line per stored path (+ releases, aliases)
    order.txt         all per-path ``order.txt`` blocks, concatenated
    energy.txt        all per-path ``energy.txt`` blocks, concatenated
    traj.txt          all per-path ``traj.txt`` blocks, concatenated
    traj_000000.<ext> trajectory chunk: verbatim frames of the engine's text
                      trajectory format, i.e. a valid multi-frame trajectory
    traj_000000.idx   byte offset and length of every frame in that chunk

The ``order.txt``/``energy.txt``/``traj.txt`` blocks have exactly the
format of the per-path files, so existing parsers only need to split the
files on the ``# Cycle:`` header lines. A path's frames are copied in path
order into the current chunk, so a freshly shot path is one contiguous
byte range of one chunk. Frames that already live in a chunk (after a
swap, a time reversal, or a partial reuse) are referenced, never copied.

Safety model:

* Only one process (the infretis scheduler) ever writes. Workers only read.
* Every write is an append. A path exists only once its ``P`` line is in
  ``index.txt``, and that line is written (and fsynced) after the frames
  and the text blocks are on disk.
* On opening for writing, the store truncates every file back to the state
  recorded by the last complete commit line. So a crash at any point in a
  commit (killed job, node failure, full disk) leaves a consistent store:
  at worst the path being committed is lost, which infretis then redoes.
* No binary container library is involved; every file is plain text (or
  the engine's own trajectory text) and can be inspected with standard
  tools.

Chunk files are released when no live path references them anymore
(``delete_old``), which keeps the number of files bounded by the number of
chunks still referenced by live paths.

Compaction: a chunk is only deleted once every path with frames in it is
released, so one long-lived path keeps a whole chunk of released frames on
disk. :py:meth:`PackedStore.compact` copies the live frames of a chunk that
is less than half used (``below``) into the current chunk, writes a new
``traj.txt`` block for every path that used it, commits that with one
``M`` line per path, and then deletes the old chunk. A crash before the
``M`` lines leaves the copied frames beyond the committed end of the
current chunk, which the recovery truncates; the old chunk is untouched
until the moves are committed. infretis compacts after the releases of a
move and at every start; a chunk that a path out at a worker uses is left
for later (the trial path refers to its frames), and at most ``max_copy``
bytes are copied at a time. A chunk only starts after a whole path, so a
path longer than ``chunk_size`` makes a chunk of its own.

Text compaction: ``order.txt`` keeps the block of every path ever stored
(the free energy and the CV analysis read all of them), but a released
path needs neither its ``energy.txt`` block nor the frame list of its
``traj.txt`` block once its frames are gone. :py:meth:`PackedStore.compact_text`
rewrites ``energy.txt`` and ``traj.txt`` with the blocks of the paths that
still have frames on disk; every other path keeps a short ``traj.txt`` block
(its two header lines and ``# released N rev A-B,...``: the frames with
reversed velocities, which the CV analysis needs for odd CVs) and an empty
energy block. The new files are written next to the old ones, a journal
(``compact_text.json``) names them, and they replace the old ones in one
roll-forward step that the next writable open completes after a crash.

Compressed chunks: a chunk that is full (sealed: only the current chunk is
ever appended to) can be compressed frame by frame with zlib
(:py:meth:`PackedStore.compress_chunk`; infretis does one per stored path,
``[output] compress_chunks``). The file keeps its name; it starts with
``ZMAGIC`` and holds one zlib stream per frame, and ``traj_000123.zdx``
lists the offset and length of each stream in place of the ``.idx``. Every
frame decompresses to its exact original bytes (checked before the swap), so
a reader sees no difference: :py:func:`read_frame_text` looks at the first
bytes of the file. The swap writes both files under temporary names, renames
the ``.zdx`` first and the chunk second, then deletes the ``.idx``; the next
writable open completes or undoes a swap that stopped in between. Text
frames of oxDNA dumps shrink to about half.

Trajectory formats whose frames cannot be byte-copied (binary formats such
as ASE ``.traj`` or GROMACS ``.trr``) use the *opaque* mode: every segment
file written by the engine is moved into the load directory as its own
chunk (``traj_000123.traj``), never appended to, with any side files of
``keep_traj_fnames`` renamed alongside it (``traj_000123.edr``). The text
blocks, the commit log, aliasing, reference counting and deletion work the
same way; only the per-path directories disappear.
"""

from __future__ import annotations

import io
import logging
import os
import re
import zlib
import shutil
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from infretis.classes.formatter import (
    EnergyFormatter,
    EnergyPathFormatter,
    OrderPathFormatter,
    PathExtFormatter,
)
from infretis.classes import storelock
from infretis.classes.path import Path
from infretis.classes.system import System

# "main" is the logger infretis writes to sim.log
logger = logging.getLogger("main")
logger.addHandler(logging.NullHandler())

INDEX_FILE = "index.txt"
ORDER_FILE = "order.txt"
ENERGY_FILE = "energy.txt"
TRAJ_FILE = "traj.txt"
CHUNK_RE = re.compile(r"^traj_(\d{6})(\.[A-Za-z0-9]+)$")
DEFAULT_CHUNK_SIZE = 1 << 28  # 256 MiB; a longer path still goes into one chunk
COMPACT_BELOW = 0.5  # compact a chunk whose live frames are below this fraction
COMPACT_MAX_COPY = 1 << 29  # 512 MiB copied at most per compaction (~1-2 s)

INDEX_HEADER = (
    "# infretis packed path store, version 1\n"
    "# P pn cycle status length order_beg order_end energy_beg energy_end"
    " traj_beg traj_end chunk chunk_end chunk_nframes uses\n"
    "# R pn               (trajectory frames of pn released)\n"
    "# A new_pn old_pn    (new_pn is an alias of old_pn)\n"
    "# E ext [opaque]     (trajectory file extension; opaque: one segment"
    " file per chunk)\n"
    "# D pn               (pn forgotten: stored after the run's last saved"
    " state, its number is given out again)\n"
    "# U pn               (release of pn undone: it is active again after a"
    " restart)\n"
    "# M pn traj_beg traj_end chunk chunk_end chunk_nframes uses  (compaction:"
    " the frames of pn were copied, its traj.txt block is now traj_beg..traj_end)\n"
)
TEXT_FORMATS = (".lammpstrj", ".xyz")
ZMAGIC = b"# infretis packed chunk, zlib frames v1\n"   # first bytes of a compressed chunk
ZIDX_EXT = ".zdx"                     # its table: offset and length of each compressed frame
COMPRESS_MIN_GAIN = 0.05              # a chunk is only swapped when it shrinks by this share
COMPRESS_LEVEL = 1                    # zlib level: x1.96 on oxDNA dumps at ~90 MB/s (level 6: x2.05, 37 MB/s)
TEXT_JOURNAL = "compact_text.json"   # compact_text: the new files that replace the old ones
RELEASED_FRAMES = "released-frames"  # the (missing) frame file of a released path's short traj.txt block
COMPACT_TEXT_MIN = 1 << 28           # compact_text at a start: at least 256 MiB to gain ...
COMPACT_TEXT_FRACTION = 0.3          # ... and at least this share of energy.txt + traj.txt
COMPACT_TEXT_RUN_MIN = 1 << 30       # during a run: once the released text reaches 1 GiB (and the share above)


def frame_lines_of(filename: str) -> int:
    """Return the number of text lines per frame of a trajectory file.

    Supported: LAMMPS ``.lammpstrj`` dumps (9 header lines + atoms) and
    ``.xyz`` files (2 header lines + atoms), with a constant number of
    atoms.
    """
    ext = os.path.splitext(filename)[1]
    with open(filename, encoding="utf-8") as fh:
        head = [fh.readline() for _ in range(4)]
    if ext == ".lammpstrj":
        if not head[0].startswith("ITEM: TIMESTEP"):
            raise ValueError(f"{filename} is not a LAMMPS dump")
        return int(head[3]) + 9
    if ext == ".xyz":
        return int(head[0]) + 2
    raise ValueError(
        f"Packed storage does not support '{ext}' trajectories ({filename})"
    )


def scan_frame_offsets(filename: str, frame_lines: int) -> np.ndarray:
    """Return the byte offsets of the frames in a text trajectory.

    The returned array has ``nframes + 1`` entries; the last one is the
    end of the last complete frame. Incomplete trailing frames are ignored.
    The file is streamed, so arbitrarily large files are fine.
    """
    starts = [0]
    nlines = 0
    pos = 0
    block = 8 << 20
    with open(filename, "rb") as fh:
        while True:
            data = fh.read(block)
            if not data:
                break
            arr = np.frombuffer(data, dtype=np.uint8)
            newlines = np.flatnonzero(arr == 10)
            if newlines.size:
                counts = nlines + np.arange(1, newlines.size + 1)
                ends = newlines[counts % frame_lines == 0]
                starts.extend((pos + ends + 1).tolist())
                nlines += newlines.size
            pos += len(data)
    return np.asarray(starts, dtype=np.int64)


def _read_idx_lines(idx_file: str) -> np.ndarray:
    """Read a chunk ``.idx`` file into an (n, 2) int64 array."""
    with open(idx_file, "rb") as fh:
        data = fh.read()
    # only complete lines count (a reader may see a partial append)
    last = data.rfind(b"\n")
    data = data[: last + 1] if last >= 0 else b""
    if not data:
        return np.zeros((0, 2), dtype=np.int64)
    return np.array(
        [line.split() for line in data.decode().splitlines() if line],
        dtype=np.int64,
    ).reshape(-1, 2)


_IDX_CACHE: Dict[str, Tuple[int, np.ndarray]] = {}


def chunk_offsets(idx_file: str) -> np.ndarray:
    """Return the (offset, length) table of a chunk, cached by file size."""
    size = os.path.getsize(idx_file)
    hit = _IDX_CACHE.get(idx_file)
    if hit is not None and hit[0] == size:
        return hit[1]
    table = _read_idx_lines(idx_file)
    _IDX_CACHE[idx_file] = (size, table)
    return table


def idx_file_of(traj_file: str) -> str:
    """Return the name of the ``.idx`` side file of a chunk file."""
    return os.path.splitext(traj_file)[0] + ".idx"


def zidx_file_of(traj_file: str) -> str:
    """Return the name of the ``.zdx`` table of a compressed chunk."""
    return os.path.splitext(traj_file)[0] + ZIDX_EXT


def is_compressed(traj_file: str) -> bool:
    """True when ``traj_file`` is a compressed chunk (it starts with ``ZMAGIC``)."""
    try:
        with open(traj_file, "rb") as fh:
            return fh.read(len(ZMAGIC)) == ZMAGIC
    except OSError:
        return False


def read_frame_text(traj_file: str, idx: int, frame_lines: int) -> str:
    """Return the text of frame ``idx`` of a text trajectory.

    A chunk of the packed store is read with one seek through its
    ``.idx`` table (a compressed chunk through its ``.zdx`` table, the frame
    decompressed); any other file is read by skipping lines. A chunk that is
    compressed while it is read (the old file open, its ``.idx`` just gone)
    is opened again.
    """
    for attempt in range(3):
        with open(traj_file, "rb") as fh:
            if fh.read(len(ZMAGIC)) == ZMAGIC:
                table = chunk_offsets(zidx_file_of(traj_file))
                if idx >= len(table):
                    raise IndexError(f"Frame {idx} not in {traj_file} ({len(table)})")
                offset, length = table[idx]
                fh.seek(int(offset))
                return zlib.decompress(fh.read(int(length))).decode("utf-8")
            idx_file = idx_file_of(traj_file)
            if os.path.isfile(idx_file):
                try:
                    table = chunk_offsets(idx_file)
                except FileNotFoundError:
                    continue   # compressed just now: open the new file
                if idx < len(table):
                    offset, length = table[idx]
                    fh.seek(int(offset))
                    return fh.read(int(length)).decode("utf-8")
                raise IndexError(f"Frame {idx} not in {traj_file} ({len(table)})")
            if os.path.isfile(zidx_file_of(traj_file)) and attempt < 2:
                continue   # the swap is under way: the compressed file is about to appear
        break
    lines: List[str] = []
    with open(traj_file, encoding="utf-8") as fh:
        for _ in range(idx * frame_lines):
            if not fh.readline():
                raise IndexError(f"Frame {idx} not in {traj_file}")
        for _ in range(frame_lines):
            line = fh.readline()
            if not line:
                raise IndexError(f"Frame {idx} incomplete in {traj_file}")
            lines.append(line)
    return "".join(lines)


@dataclass
class PathRecord:
    """One committed path."""

    pn: int
    cycle: int
    status: str
    length: int
    order: Tuple[int, int]
    energy: Tuple[int, int]
    traj: Tuple[int, int]
    chunk: int
    chunk_end: int
    chunk_nframes: int
    uses: List[int] = field(default_factory=list)

    def to_line(self) -> str:
        """Format the commit line."""
        uses = ",".join(str(i) for i in self.uses) or "-"
        return (
            f"P {self.pn} {self.cycle} {self.status} {self.length} "
            f"{self.order[0]} {self.order[1]} "
            f"{self.energy[0]} {self.energy[1]} "
            f"{self.traj[0]} {self.traj[1]} "
            f"{self.chunk} {self.chunk_end} {self.chunk_nframes} {uses}\n"
        )

    @classmethod
    def from_line(cls, line: str) -> PathRecord:
        """Parse a commit line."""
        tok = line.split()
        if len(tok) != 15 or tok[0] != "P":
            raise ValueError(line)
        uses = [] if tok[14] == "-" else [int(i) for i in tok[14].split(",")]
        return cls(
            pn=int(tok[1]),
            cycle=int(tok[2]),
            status=tok[3],
            length=int(tok[4]),
            order=(int(tok[5]), int(tok[6])),
            energy=(int(tok[7]), int(tok[8])),
            traj=(int(tok[9]), int(tok[10])),
            chunk=int(tok[11]),
            chunk_end=int(tok[12]),
            chunk_nframes=int(tok[13]),
            uses=uses,
        )


def _fsync_dir(dirname: str) -> None:
    """Flush directory metadata (new files, truncations) to disk."""
    try:
        fd = os.open(dirname, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _append(filename: str, data: bytes) -> Tuple[int, int]:
    """Append bytes to a file, fsync, return (begin, end) offsets."""
    with open(filename, "ab") as fh:
        beg = fh.tell()
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
        end = fh.tell()
    return beg, end


def _truncate(filename: str, size: int, notes: List[str]) -> None:
    if not os.path.isfile(filename):
        return
    if os.path.getsize(filename) > size:
        notes.append(
            f"Truncated {os.path.basename(filename)} from "
            f"{os.path.getsize(filename)} to {size} bytes"
        )
        with open(filename, "r+b") as fh:
            fh.truncate(size)
            fh.flush()
            os.fsync(fh.fileno())


def _parse_move(text: str) -> Tuple[int, Tuple[int, int], Tuple[int, int, int], List[int]]:
    """Parse an ``M`` (compaction) line: pn, traj span, chunk state, uses."""
    tok = text.split()
    if len(tok) != 8 or tok[0] != "M":
        raise ValueError(text)
    uses = [] if tok[7] == "-" else [int(i) for i in tok[7].split(",")]
    return (
        int(tok[1]),
        (int(tok[2]), int(tok[3])),
        (int(tok[4]), int(tok[5]), int(tok[6])),
        uses,
    )


class PackedStore:
    """Append-only, single-writer store of accepted paths."""

    target = "packed-archive"

    def __init__(
        self,
        load_dir: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        readonly: bool = False,
        tool: str = "infretis run",
        yields: bool = False,
    ) -> None:
        """Open (and, if writable, recover) the store in ``load_dir``.

        A writable store takes the writer lock first (:py:mod:`.storelock`):
        ``tool`` names the writer in it, ``yields`` makes it give way to a
        run (it then watches :py:meth:`yield_wanted` between its steps).
        """
        self.load_dir = os.path.abspath(load_dir)
        self.chunk_size = int(chunk_size)
        self.readonly = readonly
        self.ext: Optional[str] = None
        # opaque: segment files are moved as a whole, one per chunk
        self.opaque = False
        self.records: Dict[int, PathRecord] = {}
        self.aliases: Dict[int, int] = {}
        self.released: Set[int] = set()
        self.chunk_refs: Dict[int, Set[int]] = {}
        self.cur_chunk = 0
        self.cur_end = 0
        self.cur_nframes = 0
        self.keep_traj_fnames: list = []
        # what recovery did on opening; logged by the caller as well since
        # the store is often opened before the log file exists
        self.notes: List[str] = []
        self._index_size = -1
        # set by a release: compact() has something to look at
        self.compact_due = True
        # energy/traj text of paths released since the last compact_text (an estimate: a pinned chunk keeps it)
        self.text_released = 0
        # sealed chunks with nothing to compress: done already, or no gain (looked at once per store object)
        self._no_gain: Set[int] = set()
        if not readonly:
            os.makedirs(self.load_dir, exist_ok=True)
            storelock.acquire(self.load_dir, tool=tool, yields=yields)
        self._open()
        for note in self.notes:
            logger.warning("Packed store recovery: %s", note)

    def yield_wanted(self) -> bool:
        """A run waits for this store (a yielding tool stops after its current step)."""
        return storelock.wanted(self.load_dir)

    def close(self) -> None:
        """Give the writer lock back (a tool that is done; a run keeps it until its process ends)."""
        if not self.readonly:
            storelock.release(self.load_dir)

    def refresh(self) -> None:
        """Re-read the index if another store object appended to it.

        inftools' infinit runs infretis in its own process and adds
        aliases between rounds; a cached store object must see them.
        """
        try:
            st = os.stat(self.index_file)
        except OSError:
            return
        # a text compaction replaces the file (a new inode, maybe the same size)
        if st.st_size != self._index_size or st.st_ino != getattr(self, "_index_ino", st.st_ino):
            self._open()

    # ------------------------------------------------------------------
    # files
    # ------------------------------------------------------------------
    @property
    def index_file(self) -> str:
        return os.path.join(self.load_dir, INDEX_FILE)

    @property
    def order_file(self) -> str:
        return os.path.join(self.load_dir, ORDER_FILE)

    @property
    def energy_file(self) -> str:
        return os.path.join(self.load_dir, ENERGY_FILE)

    @property
    def traj_file(self) -> str:
        return os.path.join(self.load_dir, TRAJ_FILE)

    def chunk_file(self, chunk: int) -> str:
        """Return the file name of a chunk."""
        if self.ext is None:
            raise RuntimeError("Trajectory extension not known yet")
        return os.path.join(self.load_dir, f"traj_{chunk:06d}{self.ext}")

    def chunk_idx_file(self, chunk: int) -> str:
        """Return the ``.idx`` file name of a chunk."""
        return os.path.join(self.load_dir, f"traj_{chunk:06d}.idx")

    def is_chunk_file(self, filename: str) -> Optional[int]:
        """Return the chunk number if ``filename`` is a chunk of this store."""
        full = os.path.abspath(filename)
        if os.path.dirname(full) != self.load_dir:
            return None
        match = CHUNK_RE.match(os.path.basename(full))
        if match is None or match.group(2) == ".idx":
            return None
        if self.ext is not None and match.group(2) != self.ext:
            return None
        return int(match.group(1))

    @staticmethod
    def is_packed(load_dir: str) -> bool:
        """Check if ``load_dir`` holds a packed store."""
        return os.path.isfile(os.path.join(load_dir, INDEX_FILE))

    # ------------------------------------------------------------------
    # open / recover
    # ------------------------------------------------------------------
    def _finish_text_compaction(self) -> None:
        """Complete a compact_text that stopped while it swapped the files (roll forward)."""
        import json   # pylint: disable=import-outside-toplevel

        journal = os.path.join(self.load_dir, TEXT_JOURNAL)
        if not os.path.isfile(journal):
            return
        with open(journal, encoding="utf-8") as fh:
            names = json.load(fh)["files"]
        for name in names:
            new = os.path.join(self.load_dir, name + ".new")
            if os.path.isfile(new):
                os.replace(new, os.path.join(self.load_dir, name))
        os.remove(journal)
        _fsync_dir(self.load_dir)
        self.notes.append("Completed an interrupted text compaction")

    def _open(self) -> None:
        if not self.readonly:
            self._finish_text_compaction()
        if not os.path.isfile(self.index_file):
            if self.readonly:
                raise FileNotFoundError(self.index_file)
            os.makedirs(self.load_dir, exist_ok=True)
            for name in (self.order_file, self.energy_file, self.traj_file):
                open(name, "ab").close()
            with open(self.index_file, "w", encoding="utf-8") as fh:
                fh.write(INDEX_HEADER)
            _fsync_dir(self.load_dir)
        last_good = self._read_index()
        if not self.readonly:
            self._finish_compression()
            if (self.ext is not None and not self.opaque
                    and is_compressed(self.chunk_file(self.cur_chunk))):
                # a sealed chunk is never appended to again (a larger chunk_size than when it rolled)
                self.notes.append(f"Chunk {self.cur_chunk} is compressed: new frames go to chunk {self.cur_chunk + 1}")
                self.cur_chunk, self.cur_end, self.cur_nframes = self.cur_chunk + 1, 0, 0
            self._recover(last_good)
        self._index_size = os.path.getsize(self.index_file)
        self._index_ino = os.stat(self.index_file).st_ino

    def _parse_index(self) -> List[Tuple[int, int, str]]:
        """Parse the commit log into (line_start, line_end, text) entries.

        Parsing stops at the first partial or malformed line.
        """
        entries: List[Tuple[int, int, str]] = []
        with open(self.index_file, "rb") as fh:
            raw = fh.read()
        pos = 0
        for line in raw.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break  # partial last line
            text = line.decode("utf-8", errors="replace").strip()
            if text and not text.startswith("#"):
                try:
                    if text.startswith("P "):
                        PathRecord.from_line(text)
                    elif text.startswith("R "):
                        int(text.split()[1])
                    elif text.startswith("A "):
                        _, new, old = text.split()
                        int(new), int(old)
                    elif text.startswith("E "):
                        text.split()[1]
                    elif text.startswith(("D ", "U ")):
                        int(text.split()[1])
                    elif text.startswith("M "):
                        _parse_move(text)
                    else:
                        raise ValueError(text)
                except (ValueError, IndexError):
                    self.notes.append(f"Ignored bad index line: {text!r}")
                    break
            entries.append((pos, pos + len(line), text))
            pos += len(line)
        return entries

    def _apply(self, entries: List[Tuple[int, int, str]]) -> None:
        """Rebuild the in-memory state from index entries."""
        self.records = {}
        self.aliases = {}
        self.released = set()
        self.chunk_refs = {}
        self.cur_chunk, self.cur_end, self.cur_nframes = 0, 0, 0
        cur: Optional[Tuple[int, int, int]] = None
        for _, _, text in entries:
            if not text or text.startswith("#"):
                continue
            if text.startswith("P "):
                rec = PathRecord.from_line(text)
                self.records[rec.pn] = rec
                for chunk in rec.uses:
                    self.chunk_refs.setdefault(chunk, set()).add(rec.pn)
                cur = (rec.chunk, rec.chunk_end, rec.chunk_nframes)
            elif text.startswith("M "):
                pn, span, cur, uses = _parse_move(text)
                if pn in self.records:
                    self._apply_move(pn, span, uses)
                else:
                    logger.warning("Move of unknown path ignored: %r", text)
            elif text.startswith("R "):
                self._mark_released(int(text.split()[1]))
            elif text.startswith("A "):
                _, new, old = text.split()
                try:
                    self._add_alias(int(new), int(old))
                except KeyError:
                    logger.warning("Alias of unknown path ignored: %r", text)
            elif text.startswith("E "):
                tok = text.split()
                self.ext = tok[1]
                self.opaque = len(tok) > 2 and tok[2] == "opaque"
            elif text.startswith("D "):
                self._drop(int(text.split()[1]))
            elif text.startswith("U "):
                self._unrelease(int(text.split()[1]))
        if cur is not None:
            self.cur_chunk, self.cur_end, self.cur_nframes = cur
            # a full chunk was closed after its last path: not in the index
            if not self.opaque and self.cur_end >= self.chunk_size:
                self.cur_chunk, self.cur_end, self.cur_nframes = (
                    self.cur_chunk + 1, 0, 0
                )
        # forget chunks nothing refers to anymore
        self.chunk_refs = {
            chunk: refs
            for chunk, refs in self.chunk_refs.items()
            if refs or chunk == self.cur_chunk
        }

    def _consistent(self, rec: PathRecord) -> bool:
        """Check that the files hold everything a commit line promises."""
        for name, span in (
            (self.order_file, rec.order),
            (self.energy_file, rec.energy),
            (self.traj_file, rec.traj),
        ):
            if not os.path.isfile(name) or os.path.getsize(name) < span[1]:
                return False
        if rec.chunk_end > 0 and not self._chunk_complete(rec.chunk, rec.chunk_end, rec.chunk_nframes):
            return False
        if rec.pn not in self.released:
            for chunk in rec.uses:
                if not os.path.isfile(self.chunk_file(chunk)):
                    return False
        return True

    def _consistent_move(self, text: str) -> bool:
        """Check that the files hold what a compaction line promises."""
        pn, span, (chunk, chunk_end, nframes), _ = _parse_move(text)
        if not os.path.isfile(self.traj_file) or os.path.getsize(self.traj_file) < span[1]:
            return False
        if chunk_end > 0 and not self._chunk_complete(chunk, chunk_end, nframes):
            return False
        rec = self.records.get(pn)
        if rec is not None and self._holders(pn):
            return all(os.path.isfile(self.chunk_file(c)) for c in rec.uses)
        return True

    def _chunk_complete(self, chunk: int, chunk_end: int, nframes: int) -> bool:
        """Check that a chunk holds ``nframes`` frames (``chunk_end`` bytes when it is not compressed)."""
        cfile = self.chunk_file(chunk)
        if not os.path.isfile(cfile):
            return False
        if is_compressed(cfile):
            zdx = zidx_file_of(cfile)
            return os.path.isfile(zdx) and len(_read_idx_lines(zdx)) >= nframes
        idx = self.chunk_idx_file(chunk)
        if not os.path.isfile(idx):
            return False
        return os.path.getsize(cfile) >= chunk_end and len(_read_idx_lines(idx)) >= nframes

    def _read_index(self) -> int:
        """Parse the commit log. Return the byte end of the last good line.

        When the store is writable, the last commit is checked against
        the data files; a commit whose data is not fully there (which
        cannot happen with ordered, fsynced writes, but is cheap to
        guard against) is rolled back, together with everything after it.
        """
        entries = self._parse_index()
        self._apply(entries)
        while not self.readonly and self.records:
            commits = [
                i for i, (_, _, t) in enumerate(entries)
                if t.startswith(("P ", "M "))
            ]
            if not commits:
                break
            last_i = commits[-1]
            text = entries[last_i][2]
            if text.startswith("P "):
                ok = self._consistent(PathRecord.from_line(text))
            else:
                ok = self._consistent_move(text)
            if ok:
                break
            self.notes.append(
                f"Rolled back incomplete commit: {entries[last_i][2]!r}"
            )
            entries = entries[:last_i]
            self._apply(entries)
        return entries[-1][1] if entries else 0

    def _recover(self, good_end: int) -> None:
        """Truncate everything written after the last complete commit."""
        notes = self.notes
        _truncate(self.index_file, good_end, notes)
        recs = list(self.records.values())
        # per file: a compaction appends traj.txt blocks after the last path
        _truncate(self.order_file, max((r.order[1] for r in recs), default=0), notes)
        _truncate(self.energy_file, max((r.energy[1] for r in recs), default=0), notes)
        _truncate(self.traj_file, max((r.traj[1] for r in recs), default=0), notes)
        if self.ext is not None and not self.opaque:
            # the current chunk: back to the committed end
            _truncate(self.chunk_file(self.cur_chunk), self.cur_end, notes)
            idx = self.chunk_idx_file(self.cur_chunk)
            if os.path.isfile(idx):
                table = _read_idx_lines(idx)
                if len(table) > self.cur_nframes:
                    notes.append(
                        f"Truncated {os.path.basename(idx)} from "
                        f"{len(table)} to {self.cur_nframes} frames"
                    )
                    keep = table[: self.cur_nframes]
                    with open(idx, "w", encoding="utf-8") as fh:
                        for off, length in keep:
                            fh.write(f"{off} {length}\n")
                        fh.flush()
                        os.fsync(fh.fileno())
        if self.ext is not None:
            # chunks created after the last commit, or no longer referenced
            for entry in os.scandir(self.load_dir):
                match = CHUNK_RE.match(entry.name)
                if match is None:
                    continue
                chunk = int(match.group(1))
                # opaque: cur_chunk is the next free id, nothing is
                # appended, so every id >= cur_chunk is uncommitted
                stale = chunk >= self.cur_chunk if self.opaque else (
                    chunk > self.cur_chunk
                )
                if stale or (
                    chunk < self.cur_chunk and chunk not in self.chunk_refs
                ):
                    notes.append(f"Removed stale chunk file {entry.name}")
                    os.remove(entry.path)
        _fsync_dir(self.load_dir)

    # ------------------------------------------------------------------
    # bookkeeping helpers
    # ------------------------------------------------------------------
    def _mark_released(self, pn: int) -> None:
        self.released.add(pn)
        rec = self.records.get(self.aliases.get(pn, pn))
        if rec is None:
            return
        for chunk in rec.uses:
            refs = self.chunk_refs.get(chunk)
            if refs is not None:
                refs.discard(pn)

    def _drop(self, pn: int) -> None:
        """Forget pn (a path or an alias) and its references to chunks."""
        if pn in self.aliases:
            old = self.aliases.pop(pn)
            rec = self.records.get(old)
        else:
            rec = self.records.pop(pn, None)
        if rec is not None:
            for chunk in rec.uses:
                refs = self.chunk_refs.get(chunk)
                if refs is not None:
                    refs.discard(pn)
        self.released.discard(pn)

    def _unrelease(self, pn: int) -> None:
        self.released.discard(pn)
        rec = self.records.get(self.aliases.get(pn, pn))
        if rec is not None:
            for chunk in rec.uses:
                self.chunk_refs.setdefault(chunk, set()).add(pn)

    def forget_after(self, next_pn: int, active: Iterable[int] = ()) -> List[str]:
        """Match the store to a run's saved state (restart.toml) on a restart.

        A job that stops between storing a path and saving its state (killed,
        time limit, disk full) leaves paths in the store that the saved state
        does not know: their numbers (>= ``next_pn``, the saved traj_num) are
        given out again after the restart. They are forgotten here, as the
        directory storage overwrote such a folder. A path of the saved
        ``active`` set that the lost moves released is taken back, as long as
        its frames are still there. Returns what was done (for the log).
        """
        if self.readonly:
            raise PermissionError("Store opened read-only")
        done: List[str] = []
        active = [int(a) for a in active]
        late = sorted((p for p in set(self.records) | set(self.aliases) if p >= int(next_pn)), reverse=True)
        for pn in late:   # aliases (higher numbers) before the paths they point to
            if pn in active:
                raise ValueError(f"Path {pn} is active in the saved state but numbered after it (traj_num {next_pn})")
            self._index_append(f"D {pn}\n")
            self._drop(pn)
            done.append(f"forgot path {pn}: stored after the last saved state (traj_num {next_pn})")
        for pn in active:
            if pn not in self.released:
                continue
            rec = self.records.get(self.aliases.get(pn, pn))
            missing = [] if rec is None else ([
                f for f, _, _ in self.frames(pn) if not os.path.isfile(f)
            ] or ([] if self.frames(pn) else ["no frames"])) if not self.opaque else [
                self.chunk_file(c) for c in rec.uses if not os.path.isfile(self.chunk_file(c))
            ]
            if rec is None or missing:
                raise ValueError(f"Active path {pn} was released and its frames are gone: the run cannot restart here")
            self._index_append(f"U {pn}\n")
            self._unrelease(pn)
            done.append(f"took back path {pn}: active in the saved state, released by a move that was lost")
        return done

    def _holders(self, rec_pn: int) -> List[int]:
        """The live path numbers (the path and its aliases) of a record."""
        out = [rec_pn] if rec_pn not in self.released else []
        out += [a for a, o in self.aliases.items() if o == rec_pn and a not in self.released]
        return out

    def _apply_move(self, pn: int, span: Tuple[int, int], uses: List[int]) -> None:
        """Point record ``pn`` at its new traj.txt block and chunks."""
        rec = self.records[pn]
        holders = self._holders(pn)
        for chunk in rec.uses:
            refs = self.chunk_refs.get(chunk)
            if refs is not None:
                refs.difference_update(holders)
        rec.traj = span
        rec.uses = list(uses)
        for chunk in rec.uses:
            self.chunk_refs.setdefault(chunk, set()).update(holders)

    def _add_alias(self, new: int, old: int) -> None:
        old = self.aliases.get(old, old)
        rec = self.records[old]
        self.aliases[new] = old
        for chunk in rec.uses:
            self.chunk_refs.setdefault(chunk, set()).add(new)

    def _index_append(self, line: str) -> None:
        if self.readonly:
            raise PermissionError("Store opened read-only")
        size0 = os.path.getsize(self.index_file) if os.path.isfile(self.index_file) else 0
        try:
            self._index_size = _append(self.index_file, line.encode("utf-8"))[1]
        except OSError:
            # never leave half a line in the index (a full disk): undo it
            _truncate(self.index_file, size0, [])
            raise

    def live_paths(self) -> Set[int]:
        """Path numbers whose frames are still on disk."""
        live = (set(self.records) | set(self.aliases)) - self.released
        return live

    def has_path(self, pn: int) -> bool:
        """Check if a path is stored and not released."""
        return self.aliases.get(pn, pn) in self.records and pn not in (
            self.released
        )

    # ------------------------------------------------------------------
    # writing
    # ------------------------------------------------------------------
    def _ensure_ext(self, filename: str) -> None:
        ext = os.path.splitext(filename)[1]
        if self.ext is None:
            self.opaque = ext not in TEXT_FORMATS
            if not self.opaque:
                frame_lines_of(filename)  # raises if malformed
                if self.keep_traj_fnames:
                    raise ValueError(
                        "keep_traj_fnames is not supported for packed "
                        f"{ext} chunks"
                    )
            self.ext = ext
            self._index_append(f"E {ext}{' opaque' if self.opaque else ''}\n")
        elif ext != self.ext:
            raise ValueError(
                f"Trajectory extension {ext} differs from store's {self.ext}"
            )

    def _move_files(
        self, path: Path, move: bool
    ) -> Tuple[List[Tuple[str, int]], List[int]]:
        """Opaque mode: every new segment file becomes its own chunk."""
        configs: List[Tuple[str, int]] = []
        uses: Set[int] = set()
        moved: Dict[str, int] = {}
        for phasepoint in path.phasepoints:
            src, idx = phasepoint.config
            chunk = self.is_chunk_file(src)
            if chunk is None:
                src = os.path.abspath(src)
                if src not in moved:
                    self._ensure_ext(src)
                    chunk = self.cur_chunk
                    self.cur_chunk += 1
                    transfer = shutil.move if move else shutil.copy2
                    transfer(src, self.chunk_file(chunk))
                    base = os.path.splitext(src)[0]
                    for side_ext in self.keep_traj_fnames:
                        side = base + side_ext
                        if os.path.isfile(side):
                            transfer(
                                side,
                                os.path.join(
                                    self.load_dir, f"traj_{chunk:06d}{side_ext}"
                                ),
                            )
                    moved[src] = chunk
                chunk = moved[src]
            configs.append((self.chunk_file(chunk), 0 if idx is None else int(idx)))
            uses.add(chunk)
        return configs, sorted(uses)

    def _copy_frames(self, path: Path) -> Tuple[List[Tuple[str, int]], List[int]]:
        """Copy the frames of ``path`` that are not yet in a chunk.

        Returns the new (file, index) configs and the chunks used.
        """
        configs: List[Tuple[str, int]] = []
        uses: Set[int] = set()
        src_offsets: Dict[str, np.ndarray] = {}
        src_handles: Dict[str, Any] = {}
        chunk_fh = None
        idx_fh = None
        try:
            for phasepoint in path.phasepoints:
                src, idx = phasepoint.config
                chunk = self.is_chunk_file(src)
                if chunk is not None:
                    configs.append((self.chunk_file(chunk), int(idx)))
                    uses.add(chunk)
                    continue
                if idx is None:
                    idx = 0
                src = os.path.abspath(src)
                if src not in src_offsets:
                    self._ensure_ext(src)
                    src_offsets[src] = scan_frame_offsets(
                        src, frame_lines_of(src)
                    )
                    src_handles[src] = open(src, "rb")
                offs = src_offsets[src]
                if idx + 1 >= len(offs):
                    raise IndexError(
                        f"Frame {idx} not complete in {src} "
                        f"({len(offs) - 1} frames)"
                    )
                fh = src_handles[src]
                fh.seek(int(offs[idx]))
                data = fh.read(int(offs[idx + 1] - offs[idx]))
                if chunk_fh is None:
                    chunk_fh = open(self.chunk_file(self.cur_chunk), "ab")
                    idx_fh = open(self.chunk_idx_file(self.cur_chunk), "a")
                    if chunk_fh.tell() != self.cur_end:
                        raise RuntimeError(
                            f"Chunk {self.cur_chunk} has size "
                            f"{chunk_fh.tell()}, expected {self.cur_end}"
                        )
                chunk_fh.write(data)
                idx_fh.write(f"{self.cur_end} {len(data)}\n")
                configs.append((self.chunk_file(self.cur_chunk), self.cur_nframes))
                uses.add(self.cur_chunk)
                self.cur_end += len(data)
                self.cur_nframes += 1
        finally:
            for fh in src_handles.values():
                fh.close()
            if chunk_fh is not None:
                chunk_fh.flush()
                os.fsync(chunk_fh.fileno())
                chunk_fh.close()
            if idx_fh is not None:
                idx_fh.flush()
                os.fsync(idx_fh.fileno())
                idx_fh.close()
        return configs, sorted(uses)

    def store(
        self, path: Path, cycle: int, status: str = "ACC", move: bool = True
    ) -> Path:
        """Store an accepted path; return a copy pointing into the store.

        ``move`` only matters in opaque mode: the engine's segment files
        are moved (default) or copied into the store.
        """
        if self.readonly:
            raise PermissionError("Store opened read-only")
        if path.path_number is None:
            raise ValueError("Path has no path number")
        pn = int(path.path_number)
        if pn in self.records or pn in self.aliases:
            raise ValueError(f"Path {pn} is already stored")
        if self.ext is None and path.phasepoints:
            self._ensure_ext(path.phasepoints[0].config[0])
        if self.opaque:
            configs, uses = self._move_files(path, move)
        else:
            # a failed write (full disk) is undone, so the path can be stored
            # again later: the chunk keeps only complete, counted frames
            chunk0, end0, nframes0 = self.cur_chunk, self.cur_end, self.cur_nframes
            idx0 = (
                os.path.getsize(self.chunk_idx_file(chunk0))
                if os.path.isfile(self.chunk_idx_file(chunk0))
                else 0
            )
            try:
                configs, uses = self._copy_frames(path)
            except OSError:
                notes: List[str] = []
                _truncate(self.chunk_file(chunk0), end0, notes)
                _truncate(self.chunk_idx_file(chunk0), idx0, notes)
                _IDX_CACHE.pop(self.chunk_idx_file(chunk0), None)
                self.cur_chunk, self.cur_end, self.cur_nframes = chunk0, end0, nframes0
                raise
        new_path = path.copy()
        for phasepoint, config in zip(new_path.phasepoints, configs):
            phasepoint.config = config
        # text blocks, in the classic per-path formats
        order = self._block(OrderPathFormatter(), cycle, new_path, status)
        energy = self._block(EnergyPathFormatter(), cycle, new_path, status)
        traj = self._block(PathExtFormatter(), cycle, new_path, status)
        o_span = _append(self.order_file, order)
        e_span = _append(self.energy_file, energy)
        t_span = _append(self.traj_file, traj)
        rec = PathRecord(
            pn=pn,
            cycle=int(cycle),
            status=status,
            length=new_path.length,
            order=o_span,
            energy=e_span,
            traj=t_span,
            chunk=self.cur_chunk,
            chunk_end=self.cur_end,
            chunk_nframes=self.cur_nframes,
            uses=uses,
        )
        self._index_append(rec.to_line())
        self.records[pn] = rec
        for chunk in uses:
            self.chunk_refs.setdefault(chunk, set()).add(pn)
        # roll the chunk between paths, never inside one
        if not self.opaque and self.cur_end >= self.chunk_size:
            self.cur_chunk += 1
            self.cur_end = 0
            self.cur_nframes = 0
        return new_path

    @staticmethod
    def _block(fmt: Any, cycle: int, path: Path, status: str) -> bytes:
        lines = [f"{line}\n" for line in fmt.format(cycle, (path, status))]
        return "".join(lines).encode("utf-8")

    def output(self, step: int, data: Dict[str, Any]) -> Path:
        """Same interface as :py:meth:`.PathStorage.output` (accepted paths only)."""
        if data.get("status", "ACC") != "ACC":
            raise NotImplementedError(
                "the packed store keeps accepted paths only ([output] keep_status)"
            )
        return self.store(data["path"], step)

    def import_dir(self, pdir: str, pn: Optional[int] = None) -> Optional[Path]:
        """Import a path stored in the classic directory layout.

        A directory whose trajectory files were already deleted
        (``delete_old``) is imported as text only: its blocks are kept
        and the path is marked released. None is returned in that case.
        """
        from infretis.classes.path import load_path  # circular import

        if pn is None:
            pn = int(os.path.basename(pdir.rstrip(os.sep)))
        cycle, status = 0, "ACC"
        with open(os.path.join(pdir, "traj.txt"), encoding="utf-8") as fh:
            first = fh.readline()
        match = re.match(r"#\s*Cycle:\s*(\d+),\s*status:\s*(\w+)", first)
        if match:
            cycle, status = int(match.group(1)), match.group(2)
        try:
            path = load_path(pdir)
        except AssertionError:
            self._import_text_only(pdir, pn, cycle, status)
            return None
        path.path_number = pn
        return self.store(path, cycle, status, move=False)

    def _import_text_only(
        self, pdir: str, pn: int, cycle: int, status: str
    ) -> None:
        """Keep the text blocks of a path whose frames are gone."""
        if pn in self.records or pn in self.aliases:
            raise ValueError(f"Path {pn} is already stored")
        spans = []
        for name in (ORDER_FILE, ENERGY_FILE, TRAJ_FILE):
            src = os.path.join(pdir, name)
            data = b""
            if os.path.isfile(src):
                with open(src, "rb") as fh:
                    data = fh.read()
                if data and not data.endswith(b"\n"):
                    data += b"\n"
            spans.append(_append(os.path.join(self.load_dir, name), data))
        length = sum(
            1 for _ in self._data_lines(self._read_span(self.traj_file, spans[2]))
        )
        rec = PathRecord(
            pn=pn,
            cycle=cycle,
            status=status,
            length=length,
            order=spans[0],
            energy=spans[1],
            traj=spans[2],
            chunk=self.cur_chunk,
            chunk_end=self.cur_end,
            chunk_nframes=self.cur_nframes,
            uses=[],
        )
        self._index_append(rec.to_line() + f"R {pn}\n")
        self.records[pn] = rec
        self._mark_released(pn)

    def alias(self, new_pn: int, old_pn: int) -> None:
        """Make ``new_pn`` refer to the stored path ``old_pn``."""
        if not self.has_path(old_pn):
            raise KeyError(f"Path {old_pn} is not in the store")
        if new_pn in self.records or new_pn in self.aliases:
            raise ValueError(f"Path {new_pn} is already stored")
        self._index_append(f"A {new_pn} {old_pn}\n")
        self._add_alias(new_pn, old_pn)

    @staticmethod
    def is_link(load_dir: str, pn: Any) -> bool:
        """Aliases are reference counted, so nothing needs protecting."""
        return False

    @staticmethod
    def release_txt(load_dir: str, pn: Any) -> None:
        """The text blocks are small and stay in the store."""
        return None

    def release(
        self, load_dir: Any, pn: Any, adresses: Optional[Iterable[str]] = None
    ) -> None:
        """Drop the trajectory frames of ``pn`` (delete_old).

        Same call signature as :py:meth:`.PathStorage.release`; the
        ``load_dir`` and ``adresses`` arguments are not needed here.
        The text blocks stay; chunk files whose frames are no longer
        referenced by any live path are deleted.
        """
        pn = int(pn)
        if pn in self.released or not self.has_path(pn):
            return
        self._index_append(f"R {pn}\n")
        self._mark_released(pn)
        rec = self.records.get(self.aliases.get(pn, pn))
        if rec is not None and not self._holders(rec.pn):
            self.text_released += (rec.energy[1] - rec.energy[0]) + (rec.traj[1] - rec.traj[0])
        self._gc()
        self.compact_due = True

    def _gc(self) -> None:
        for chunk, refs in list(self.chunk_refs.items()):
            if refs or chunk == self.cur_chunk:
                continue
            prefix = f"traj_{chunk:06d}."
            for entry in os.scandir(self.load_dir):
                if entry.name.startswith(prefix):
                    os.remove(entry.path)
            self.chunk_refs.pop(chunk)
            _IDX_CACHE.pop(self.chunk_idx_file(chunk), None)

    def compact(
        self,
        protect: Iterable[int] = (),
        below: float = COMPACT_BELOW,
        max_copy: int = COMPACT_MAX_COPY,
    ) -> Dict[str, Dict[int, Tuple[str, int]]]:
        """Copy the live frames of sparsely used chunks; delete those chunks.

        A chunk qualifies when its frames used by live paths take less than
        ``below`` of its size. Chunks used by a path of ``protect`` (paths
        out at a worker: their trial paths refer to the frames) and the
        current chunk are left alone; at most ``max_copy`` bytes are copied.
        Returns {old chunk file: {old frame index: (new file, new index)}}
        so that the caller can update the Path objects it holds.
        """
        self.compact_due = False
        if self.readonly or self.opaque or self.ext is None or below <= 0:
            return {}
        t_0 = time.time()
        protect_recs = {self.aliases.get(int(p), int(p)) for p in protect}
        recs = {self.aliases.get(pn, pn) for pn in self.live_paths()}
        frames = {r: self.frames(r) for r in recs if r in self.records}
        used: Dict[int, Set[int]] = {}
        users: Dict[int, Set[int]] = {}
        for r, frs in frames.items():
            for fname, idx, _ in frs:
                chunk = self.is_chunk_file(fname)
                if chunk is not None:
                    used.setdefault(chunk, set()).add(idx)
                    users.setdefault(chunk, set()).add(r)
        cands = []
        for chunk, idxs in used.items():
            if chunk == self.cur_chunk:
                continue
            cfile = self.chunk_file(chunk)
            if not os.path.isfile(cfile):
                continue
            size = os.path.getsize(cfile)
            table, _ = self._chunk_table(chunk)
            if any(i >= len(table) for i in idxs):
                logger.warning("Packed store: chunk %i lacks frames, not compacted", chunk)
                continue
            live = int(sum(int(table[i][1]) for i in idxs))
            if size <= 0 or live >= below * size:
                continue
            if users[chunk] & protect_recs:
                self.compact_due = True  # try again once the path is back
                continue
            cands.append((size - live, live, size, chunk))
        cands.sort(reverse=True)
        budget = int(max_copy)
        chosen = []
        for dead, live, size, chunk in cands:
            if live > budget:
                self.compact_due = True
                continue
            chosen.append((chunk, live, size))
            budget -= live
        if not chosen:
            return {}
        # 1) copy the live frames to the end of the current chunk
        dst = self.chunk_file(self.cur_chunk)
        dst_idx = self.chunk_idx_file(self.cur_chunk)
        saved = (self.cur_end, self.cur_nframes)
        remap: Dict[str, Dict[int, Tuple[str, int]]] = {}
        try:
            with open(dst, "ab") as out, open(dst_idx, "a", encoding="utf-8") as out_idx:
                if out.tell() != self.cur_end:
                    raise RuntimeError(
                        f"Chunk {self.cur_chunk} has size {out.tell()}, expected {self.cur_end}"
                    )
                for chunk, _, _ in chosen:
                    src = self.chunk_file(chunk)
                    table, packed = self._chunk_table(chunk)
                    moved: Dict[int, Tuple[str, int]] = {}
                    with open(src, "rb") as fh:
                        for i in sorted(used[chunk]):
                            off, length = int(table[i][0]), int(table[i][1])
                            fh.seek(off)
                            data = fh.read(length)
                            if len(data) != length:
                                raise IOError(f"Frame {i} of {src} is incomplete")
                            if packed:
                                data = zlib.decompress(data)
                                length = len(data)
                            out.write(data)
                            out_idx.write(f"{self.cur_end} {length}\n")
                            moved[i] = (dst, self.cur_nframes)
                            self.cur_end += length
                            self.cur_nframes += 1
                    remap[src] = moved
                out.flush()
                os.fsync(out.fileno())
                out_idx.flush()
                os.fsync(out_idx.fileno())
            # 2) a new traj.txt block for every path that used the chunks
            affected = sorted({r for chunk, _, _ in chosen for r in users[chunk]})
            blocks, new_uses = [], []
            for r in affected:
                text, uses = self._moved_block(r, remap)
                blocks.append(text.encode("utf-8"))
                new_uses.append(uses)
            beg, _ = _append(self.traj_file, b"".join(blocks))
        except BaseException:
            # nothing is committed: back to the committed end of the chunk
            self.cur_end, self.cur_nframes = saved
            _truncate(dst, saved[0], [])
            if os.path.isfile(dst_idx):
                keep = _read_idx_lines(dst_idx)[: saved[1]]
                with open(dst_idx, "w", encoding="utf-8") as fh:
                    for off, length in keep:
                        fh.write(f"{off} {length}\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            raise
        # 3) commit: one M line per path, in one append
        lines, spans = [], []
        for r, block, uses in zip(affected, blocks, new_uses):
            span = (beg, beg + len(block))
            beg = span[1]
            spans.append(span)
            lines.append(
                f"M {r} {span[0]} {span[1]} {self.cur_chunk} {self.cur_end} "
                f"{self.cur_nframes} {','.join(str(c) for c in uses) or '-'}\n"
            )
        self._index_append("".join(lines))
        for r, span, uses in zip(affected, spans, new_uses):
            self._apply_move(r, span, uses)
        # 4) the old chunks have no references left
        self._gc()
        copied = sum(live for _, live, _ in chosen)
        freed = sum(size for _, _, size in chosen)
        logger.info(
            "Packed store: compacted chunk%s %s: copied %.1f MB used by %i "
            "path%s into chunk %i, deleted %.1f MB (%.1f s).",
            "s" if len(chosen) > 1 else "",
            ", ".join(str(c) for c, _, _ in chosen),
            copied / 1e6,
            len(affected),
            "s" if len(affected) > 1 else "",
            self.cur_chunk,
            freed / 1e6,
            time.time() - t_0,
        )
        if self.cur_end >= self.chunk_size:
            self.cur_chunk += 1
            self.cur_end = 0
            self.cur_nframes = 0
        return remap

    # ------------------------------------------------------------------
    # compressed chunks
    # ------------------------------------------------------------------
    def _chunk_table(self, chunk: int) -> Tuple[np.ndarray, bool]:
        """(offset, length) table of a chunk's frames and whether they are compressed."""
        cfile = self.chunk_file(chunk)
        if is_compressed(cfile):
            return chunk_offsets(zidx_file_of(cfile)), True
        return chunk_offsets(self.chunk_idx_file(chunk)), False

    def _finish_compression(self) -> None:
        """Complete or undo a compression that stopped during its swap; remove its temporary files."""
        if self.ext is None or self.opaque:
            return
        changed = False
        for entry in list(os.scandir(self.load_dir)):
            name = entry.name
            if name.endswith((".ztmp", ZIDX_EXT + ".tmp")) and name.startswith("traj_"):
                os.remove(entry.path)
                changed = True
                continue
            match = CHUNK_RE.match(name)
            if match is None or match.group(2) != ZIDX_EXT:
                continue
            cfile = self.chunk_file(int(match.group(1)))
            idx = self.chunk_idx_file(int(match.group(1)))
            if not os.path.isfile(cfile):
                continue
            if is_compressed(cfile):
                if os.path.isfile(idx):   # stopped after the chunk was swapped: the old table goes
                    os.remove(idx)
                    _IDX_CACHE.pop(idx, None)
                    changed = True
                    self.notes.append(f"Completed the compression of {os.path.basename(cfile)}")
            else:   # stopped before the chunk was swapped: it stays as it is
                os.remove(entry.path)
                changed = True
                self.notes.append(f"Undid the compression of {os.path.basename(cfile)} (it was not swapped yet)")
        if changed:
            _fsync_dir(self.load_dir)

    def compressible(self, protect: Iterable[int] = ()) -> List[int]:
        """Sealed chunks (before the current one) that are not compressed yet, oldest first.

        Chunks a path of ``protect`` uses (out at a worker) wait, as in compaction.
        """
        if self.readonly or self.opaque or self.ext is None:
            return []
        busy: Set[int] = set()
        for p in protect:
            rec = self.records.get(self.aliases.get(int(p), int(p)))
            if rec is not None:
                busy.update(rec.uses)
        out = []
        for chunk, refs in sorted(self.chunk_refs.items()):
            if chunk >= self.cur_chunk or not refs or chunk in busy or chunk in self._no_gain:
                continue
            if os.path.isfile(self.chunk_idx_file(chunk)) and os.path.isfile(self.chunk_file(chunk)):
                out.append(chunk)
            else:   # compressed already (or gone): not looked at again
                self._no_gain.add(chunk)
        return out

    def compress_chunk(self, chunk: int, level: int = COMPRESS_LEVEL) -> int:
        """Compress a sealed chunk frame by frame; return the bytes it saved (0: left as it was).

        Every compressed frame is decompressed and compared with the original
        before the swap. A failure (full disk, short read) leaves the chunk as
        it was and removes the temporary files.
        """
        if self.readonly:
            raise PermissionError("Store opened read-only")
        if self.opaque or self.ext is None or chunk >= self.cur_chunk:
            raise ValueError(f"Chunk {chunk} is not a sealed text chunk")
        cfile, idx = self.chunk_file(chunk), self.chunk_idx_file(chunk)
        if is_compressed(cfile) or not os.path.isfile(idx):
            return 0
        zdx = zidx_file_of(cfile)
        ctmp, ztmp = cfile + ".ztmp", zdx + ".tmp"
        table = _read_idx_lines(idx)
        size = os.path.getsize(cfile)
        if len(table) and int(table[-1][0] + table[-1][1]) > size:
            logger.warning("Packed store: chunk %i is shorter than its table, not compressed", chunk)
            self._no_gain.add(chunk)
            return 0
        try:
            pos = len(ZMAGIC)
            with open(cfile, "rb") as src, open(ctmp, "wb") as out, open(ztmp, "w", encoding="utf-8") as out_idx:
                out.write(ZMAGIC)
                for off, length in table:
                    src.seek(int(off))
                    data = src.read(int(length))
                    comp = zlib.compress(data, level)
                    if len(data) != int(length) or zlib.decompress(comp) != data:
                        raise IOError(f"frame at {off} of {cfile} did not survive compression")
                    out.write(comp)
                    out_idx.write(f"{pos} {len(comp)}\n")
                    pos += len(comp)
                out.flush()
                os.fsync(out.fileno())
                out_idx.flush()
                os.fsync(out_idx.fileno())
            if pos > (1 - COMPRESS_MIN_GAIN) * size:
                os.remove(ctmp)
                os.remove(ztmp)
                self._no_gain.add(chunk)
                return 0
            os.replace(ztmp, zdx)
            _fsync_dir(self.load_dir)
            os.replace(ctmp, cfile)
            os.remove(idx)
            _fsync_dir(self.load_dir)
        except BaseException:
            for tmp in (ctmp, ztmp):
                if os.path.isfile(tmp):
                    os.remove(tmp)
            if os.path.isfile(zdx) and not is_compressed(cfile):
                os.remove(zdx)
            raise
        _IDX_CACHE.pop(idx, None)
        _IDX_CACHE.pop(zdx, None)
        return size - pos

    def compress_sealed(
        self, protect: Iterable[int] = (), max_chunks: int = 1, level: int = COMPRESS_LEVEL
    ) -> int:
        """Compress up to ``max_chunks`` sealed chunks; return the bytes saved."""
        saved = 0
        for chunk in self.compressible(protect)[: max(0, int(max_chunks))]:
            t_0 = time.time()
            size = os.path.getsize(self.chunk_file(chunk))
            gain = self.compress_chunk(chunk, level=level)
            saved += gain
            if gain:
                logger.info(
                    "Packed store: compressed chunk %i, %.1f MB -> %.1f MB (%.1f s).",
                    chunk, size / 1e6, (size - gain) / 1e6, time.time() - t_0,
                )
        return saved

    def _moved_block(
        self, pn: int, remap: Dict[str, Dict[int, Tuple[str, int]]]
    ) -> Tuple[str, List[int]]:
        """Return the traj.txt block of record ``pn`` with moved frames."""
        out, uses = [], set()
        for line in self.traj_block(pn).splitlines():
            tok = line.split()
            if not tok or line.lstrip().startswith("#"):
                out.append(line)
                continue
            fname = os.path.join(self.load_dir, tok[1])
            new = remap.get(fname, {}).get(int(tok[2]))
            if new is not None:
                fname = new[0]
                line = PathExtFormatter.FMT.format(
                    int(tok[0]), os.path.basename(new[0]), new[1], int(tok[3])
                )
            out.append(line)
            chunk = self.is_chunk_file(fname)
            if chunk is not None:
                uses.add(chunk)
        return "\n".join(out) + "\n", sorted(uses)

    # ------------------------------------------------------------------
    # reading
    # ------------------------------------------------------------------
    def _text_keep(self) -> Set[int]:
        """Records whose energy.txt / traj.txt blocks stay whole: a live holder, or a chunk file still on disk."""
        keep = set()
        for pn, rec in self.records.items():
            if self._holders(pn):
                keep.add(pn)
                continue
            if self.ext is None:
                continue
            chunks = set(rec.uses) | ({rec.chunk} if rec.chunk_end > 0 or rec.uses else set())
            if any(os.path.isfile(self.chunk_file(c)) for c in chunks):
                keep.add(pn)
        return keep

    def text_waste(self) -> Tuple[int, int]:
        """(bytes compact_text would free, size of energy.txt + traj.txt)."""
        keep = self._text_keep()
        total = sum(os.path.getsize(f) for f in (self.energy_file, self.traj_file) if os.path.isfile(f))
        kept = 0
        for pn, rec in self.records.items():
            if pn in keep:
                kept += (rec.energy[1] - rec.energy[0]) + (rec.traj[1] - rec.traj[0])
            else:
                kept += 120 + rec.length // 50   # the short traj.txt block
        return max(0, total - kept), total

    def text_compaction_due(self, min_bytes: int = COMPACT_TEXT_RUN_MIN,
                            fraction: float = COMPACT_TEXT_FRACTION) -> bool:
        """Cheap check during a run: has enough energy/traj text been released for compact_text?"""
        if self.readonly or self.text_released < min_bytes:
            return False
        total = sum(os.path.getsize(f) for f in (self.energy_file, self.traj_file) if os.path.isfile(f))
        return self.text_released >= fraction * max(total, 1)

    def compact_text(
        self,
        force: bool = False,
        min_bytes: int = COMPACT_TEXT_MIN,
        fraction: float = COMPACT_TEXT_FRACTION,
    ) -> List[str]:
        """Rewrite energy.txt and traj.txt without the blocks of paths whose frames are gone (see the module
        notes). Only with the store open for writing and nothing else writing. Unless ``force``, only when it
        frees at least ``min_bytes`` and ``fraction`` of the two files. Returns notes for the log."""
        import json   # pylint: disable=import-outside-toplevel

        if self.readonly:
            raise PermissionError("Store opened read-only")
        waste, total = self.text_waste()
        self.text_released = 0   # counted again from here
        if not force and (waste < min_bytes or waste < fraction * max(total, 1)):
            return []
        t_0 = time.time()
        keep = self._text_keep()
        emap: Dict[Tuple[int, int], Tuple[int, int]] = {}
        tmap: Dict[Tuple[int, int], Tuple[int, int]] = {}
        enew, tnew, inew = (os.path.join(self.load_dir, n + ".new") for n in (ENERGY_FILE, TRAJ_FILE, INDEX_FILE))
        # energy.txt: the kept blocks, in file order
        with open(self.energy_file, "rb") as src, open(enew, "wb") as dst:
            for rec in sorted((self.records[p] for p in keep), key=lambda r: r.energy[0]):
                if rec.energy in emap or rec.energy[1] <= rec.energy[0]:
                    continue
                src.seek(rec.energy[0])
                beg = dst.tell()
                dst.write(src.read(rec.energy[1] - rec.energy[0]))
                emap[rec.energy] = (beg, dst.tell())
            dst.flush()
            os.fsync(dst.fileno())
        # traj.txt: kept blocks whole, the others as a short block (header + reversed frames)
        with open(self.traj_file, "rb") as src, open(tnew, "wb") as dst:
            for rec in sorted(self.records.values(), key=lambda r: r.traj[0]):
                if rec.traj in tmap or rec.traj[1] <= rec.traj[0]:
                    continue
                src.seek(rec.traj[0])
                data = src.read(rec.traj[1] - rec.traj[0])
                if rec.pn not in keep:
                    data = _short_traj_block(data.decode("utf-8")).encode("utf-8")
                beg = dst.tell()
                dst.write(data)
                tmap[rec.traj] = (beg, dst.tell())
            dst.flush()
            os.fsync(dst.fileno())
        # index.txt: every line as it was, the energy / traj spans pointed at the new files ((0, 0): dropped)
        with open(self.index_file, "rb") as fh:
            raw = fh.read()
        out = []
        for line in raw.splitlines(keepends=True):
            text = line.decode("utf-8")
            tok = text.split()
            if tok and tok[0] == "P" and len(tok) == 15:
                e = emap.get((int(tok[7]), int(tok[8])), (0, 0))
                t = tmap.get((int(tok[9]), int(tok[10])), (0, 0))
                tok[7:11] = [str(e[0]), str(e[1]), str(t[0]), str(t[1])]
                text = " ".join(tok) + "\n"
            elif tok and tok[0] == "M" and len(tok) == 8:
                t = tmap.get((int(tok[2]), int(tok[3])), (0, 0))
                tok[2:4] = [str(t[0]), str(t[1])]
                text = " ".join(tok) + "\n"
            out.append(text)
        with open(inew, "w", encoding="utf-8") as fh:
            fh.write("".join(out))
            fh.flush()
            os.fsync(fh.fileno())
        journal = os.path.join(self.load_dir, TEXT_JOURNAL)
        with open(journal, "w", encoding="utf-8") as fh:
            json.dump({"files": [ENERGY_FILE, TRAJ_FILE, INDEX_FILE]}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        _fsync_dir(self.load_dir)
        self._finish_text_compaction()
        self.notes = [n for n in self.notes if n != "Completed an interrupted text compaction"]
        after = sum(os.path.getsize(f) for f in (self.energy_file, self.traj_file))
        self._open()
        msg = (f"text compaction: energy.txt + traj.txt {total / 2**30:.2f} -> {after / 2**30:.2f} GiB "
               f"({len(self.records) - len(keep)} of {len(self.records)} paths without frames kept short, "
               f"{time.time() - t_0:.0f} s)")
        logger.info("Packed store %s", msg)
        return [msg]

    def _read_span(self, filename: str, span: Tuple[int, int]) -> str:
        with open(filename, "rb") as fh:
            fh.seek(span[0])
            return fh.read(span[1] - span[0]).decode("utf-8")

    def record(self, pn: int) -> PathRecord:
        """Return the record of a path (aliases resolved)."""
        return self.records[self.aliases.get(pn, pn)]

    def order_block(self, pn: int) -> str:
        """Return the ``order.txt`` text of a path."""
        return self._read_span(self.order_file, self.record(pn).order)

    def energy_block(self, pn: int) -> str:
        """Return the ``energy.txt`` text of a path."""
        return self._read_span(self.energy_file, self.record(pn).energy)

    def traj_block(self, pn: int) -> str:
        """Return the ``traj.txt`` text of a path."""
        return self._read_span(self.traj_file, self.record(pn).traj)

    @staticmethod
    def _data_lines(text: str) -> Iterable[List[str]]:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                yield stripped.split()

    def order_array(self, pn: int) -> np.ndarray:
        """Return the order parameters of a path, shape (length, ncol).

        Rows of different widths (a path made of pieces written before and after the order parameter got more
        columns, e.g. the CV columns of the designer's CV library) are padded with NaN to the widest one.
        """
        rows = [[float(i) for i in tok] for tok in self._data_lines(self.order_block(pn))]
        width = max((len(r) for r in rows), default=0)
        if any(len(r) != width for r in rows):
            rows = [r + [np.nan] * (width - len(r)) for r in rows]
        return np.asarray(rows, dtype=np.float64)

    def energy_array(self, pn: int) -> np.ndarray:
        """Return the energies of a path, shape (length, 5)."""
        rows = [[float(i) for i in tok] for tok in self._data_lines(self.energy_block(pn))]
        return np.asarray(rows, dtype=np.float64)

    def frames(self, pn: int) -> List[Tuple[str, int, bool]]:
        """Return (chunk file, frame index, vel_rev) for every frame."""
        out = []
        block = self.traj_block(pn)
        for tok in self._data_lines(block):
            fname = os.path.join(self.load_dir, tok[1])
            out.append((fname, int(tok[2]), int(tok[3]) == -1))
        if not out and "# released " in block:   # compact_text: frames gone, only their reversal flags
            return _released_frames(self.load_dir, block)
        return out

    def frame_text(self, filename: str, idx: int) -> str:
        """Return the text of one frame of a chunk file."""
        if self.opaque:
            raise NotImplementedError(
                f"Frames of {self.ext} files cannot be read as text"
            )
        if os.path.isfile(idx_file_of(filename)) or os.path.isfile(zidx_file_of(filename)):
            return read_frame_text(filename, idx, 0)
        return read_frame_text(filename, idx, frame_lines_of(filename))

    def load(self, pn: int) -> Path:
        """Load a path, like :py:func:`infretis.classes.path.load_path`."""
        if pn in self.released:
            raise FileNotFoundError(f"Frames of path {pn} were released")
        frames = self.frames(pn)
        order = self.order_array(pn)[:, 1:]
        if len(frames) != len(order):
            raise ValueError(f"Path {pn}: {len(frames)} frames, {len(order)} order rows")
        path = Path()
        for (fname, idx, rev), orderp in zip(frames, order):
            frame = System()
            frame.order = orderp
            frame.config = (fname, idx)
            frame.vel_rev = rev
            path.phasepoints.append(frame)
        energy = self.energy_array(pn)
        if len(energy) == len(frames):
            terms = EnergyFormatter.ENERGY_TERMS  # vpot, ekin, etot, temp
            cols = {key: energy[:, i + 1] for i, key in enumerate(terms)}
            path.update_energies(
                cols["ekin"], cols["vpot"], cols["etot"], cols["temp"]
            )
        path.path_number = pn
        path.status = self.record(pn).status
        return path

    def unpack(
        self,
        pn: int,
        out_dir: str,
        start: Optional[int] = None,
        stop: Optional[int] = None,
    ) -> str:
        """Write a path (or the steps ``start``..``stop`` of it, both
        inclusive) as a classic path directory ``out_dir/<pn>``.

        The trajectory file holds only the selected frames, in path
        order; ``traj.txt`` keeps the original step numbers in its first
        column and indexes the new file from 0. ``order.txt`` and
        ``energy.txt`` are the corresponding lines of the stored blocks.
        """
        if not self.has_path(pn):
            raise FileNotFoundError(f"Path {pn} is not in the store")
        frames = self.frames(pn)
        start = 0 if start is None else max(int(start), 0)
        stop = len(frames) - 1 if stop is None else min(int(stop), len(frames) - 1)
        if stop < start:
            raise ValueError(f"Empty step range {start}..{stop} for path {pn}")
        pdir = os.path.join(out_dir, str(pn))
        acc = os.path.join(pdir, "accepted")
        os.makedirs(acc, exist_ok=True)

        def _slice(block: str) -> str:
            kept = []
            for line in block.splitlines():
                tok = line.split()
                if not tok or line.lstrip().startswith("#"):
                    kept.append(line)
                elif start <= int(tok[0]) <= stop:
                    kept.append(line)
            return "\n".join(kept) + "\n"

        with open(os.path.join(pdir, "order.txt"), "w", encoding="utf-8") as fh:
            fh.write(_slice(self.order_block(pn)))
        with open(os.path.join(pdir, "energy.txt"), "w", encoding="utf-8") as fh:
            fh.write(_slice(self.energy_block(pn)))
        lines = []
        if self.opaque:
            # whole segment files; only those the selected steps need
            for fname in sorted({f for f, _, _ in frames[start : stop + 1]}):
                shutil.copy2(fname, os.path.join(acc, os.path.basename(fname)))
            for i, (fname, idx, rev) in enumerate(frames[start : stop + 1]):
                lines.append(
                    f"{start + i:>10}  {os.path.basename(fname):>20s}  "
                    f"{idx:>10}  {-1 if rev else 1:>5}"
                )
        else:
            traj_name = f"traj_{pn}{self.ext}"
            with open(os.path.join(acc, traj_name), "w", encoding="utf-8") as fh:
                for i, (fname, idx, rev) in enumerate(frames[start : stop + 1]):
                    fh.write(self.frame_text(fname, idx))
                    lines.append(
                        f"{start + i:>10}  {traj_name:>20s}  {i:>10}  "
                        f"{-1 if rev else 1:>5}"
                    )
        header = self.traj_block(pn).splitlines()[:2]
        if start > 0 or stop < len(frames) - 1:
            header[0] += f", steps: {start}-{stop} of {len(frames)}"
        with open(os.path.join(pdir, "traj.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(header + lines) + "\n")
        return pdir

    def __str__(self) -> str:
        """Return basic info."""
        return (
            f"{self.__class__.__name__} in {self.load_dir}: "
            f"{len(self.records)} paths, {len(self.released)} released, "
            f"{len(self.chunk_refs)} chunks"
            f"{' (opaque ' + self.ext + ')' if self.opaque else ''}"
        )


def _short_traj_block(block: str) -> str:
    """The traj.txt block of a path whose frames are gone: its header lines and the reversed frames."""
    head, rev, n = [], [], 0
    for line in block.splitlines():
        tok = line.split()
        if not tok:
            continue
        if line.lstrip().startswith("#"):
            if not n:
                head.append(line)
            continue
        if int(tok[3]) == -1:
            rev.append(n)
        n += 1
    ranges = []
    for i in rev:
        if ranges and ranges[-1][1] == i - 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    txt = ",".join(f"{a}-{b}" if b > a else str(a) for a, b in ranges) or "-"
    return "\n".join(head + [f"# released {n} rev {txt}"]) + "\n"


def _released_frames(load_dir: str, block: str) -> List[Tuple[str, int, bool]]:
    """frames() of a short traj.txt block: a missing frame file, the reversal flags kept."""
    for line in block.splitlines():
        tok = line.split()
        if len(tok) >= 5 and tok[0] == "#" and tok[1] == "released":
            n, rev = int(tok[2]), set()
            for part in tok[4].split(","):
                if part and part != "-":
                    a, _, b = part.partition("-")
                    rev.update(range(int(a), int(b or a) + 1))
            fname = os.path.join(load_dir, RELEASED_FRAMES)
            return [(fname, i, i in rev) for i in range(n)]
    return []


_STORES: Dict[str, PackedStore] = {}


def get_store(load_dir: str, chunk_size: Optional[int] = None) -> PackedStore:
    """Return the (single) writable store object of a load directory.

    A ``chunk_size`` given here applies even when the object exists
    already (infinit opens the store before infretis reads its settings).
    """
    key = os.path.abspath(load_dir)
    if key not in _STORES:
        _STORES[key] = PackedStore(
            key, chunk_size=DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
        )
    else:
        _STORES[key].refresh()
        if chunk_size is not None:
            _STORES[key].chunk_size = int(chunk_size)
    return _STORES[key]


def apply_remap(paths: Iterable[Any], remap: Dict[str, Dict[int, Tuple[str, int]]]) -> int:
    """Point the frames of Path objects at their compacted copies.

    Returns the number of frames changed.
    """
    if not remap:
        return 0
    changed = 0
    for path in paths:
        for phasepoint in getattr(path, "phasepoints", None) or ():
            fname, idx = phasepoint.config
            moved = remap.get(os.path.abspath(fname))
            if moved is not None and idx is not None and int(idx) in moved:
                phasepoint.config = moved[int(idx)]
                changed += 1
    return changed


def storage_mode(config: Dict[str, Any]) -> str:
    """Return the storage mode of a configuration: 'dirs' or 'packed'."""
    mode = config.get("output", {}).get("storage", None)
    load_dir = config["simulation"].get("load_dir", "load")
    if mode is None:
        mode = "packed" if PackedStore.is_packed(load_dir) else "dirs"
    if mode not in ("dirs", "packed"):
        raise ValueError(f"Unknown [output] storage = '{mode}'")
    return mode


def path_on_disk(config: Dict[str, Any], pn: int) -> bool:
    """Check that the files of path ``pn`` exist for a restart."""
    load_dir = config["simulation"].get("load_dir", "load")
    if storage_mode(config) == "packed":
        if not PackedStore.is_packed(load_dir):
            return False
        return get_store(load_dir).has_path(int(pn))
    return os.path.isfile(os.path.join(load_dir, str(pn), "traj.txt"))

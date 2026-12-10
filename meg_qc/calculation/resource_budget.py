"""Bound MEEGqc's parallelism by memory as well as by cores: the memory guard.

``--n_jobs`` alone says nothing about RAM. Every recording processed
concurrently is held in memory (MNE loads with ``preload=True`` and keeps
filtered/resampled copies), so a large ``n_jobs`` on big recordings will
exhaust the machine and be killed by the OOM killer with no useful message.
The guard turns "how many cores" into "how many recordings can we actually
hold", and only ever *reduces* concurrency.

It is on by default and can be switched off (``enabled=False``; GUI checkbox,
CLI ``--memory-guard off``). How permissive it is comes from three numbers:

* the share of the currently AVAILABLE RAM a run may use (``mem_fraction``);
* the RAM always left free (``mem_reserve_gb``);
* the RAM one recording needs, as a multiple of its data in memory
  (``expansion``), above what every worker holds (:data:`WORKER_GB`).

A recording's data in memory is what MNE holds when it reads it: 8 bytes a
sample of every channel, computed from all of its files whatever the format
(:mod:`meg_qc.calculation.recording_size`).

Named levels (``GUARD_LEVELS``: cautious, balanced, permissive) fill in all
three; the GUI and the CLI offer the same levels and let any number be set by
hand. The reserve of a level scales with the machine (a share of TOTAL RAM,
capped), because a fixed 32 GB reserve left nothing at all on a 32 GB laptop
and so ran every recording one after another there.

Everything is cross-platform: memory comes from ``psutil`` (already a
dependency) rather than ``/proc/meminfo``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from meg_qc.calculation.recording_size import memory_bytes

# Measured (step 3.4b, macOS, MNE 1.13): the peak memory footprint (resident
# and compressed) of 21 recordings each computed alone with the default
# settings, the largest of every MEG and EEG dataset MEEGqc is tested on (FIF
# MEGIN and CTF, CTF .ds, EDF, BrainVision, EEGLAB), 0.03 to 12.2 GB of data in
# memory. A worker holds 0.5 GB whatever its recording (0.52 GB for one of
# 0.03 GB); above that the peak was 2.9 to 10.6 times the data in memory, by
# recording, not by format (FIF 2.9 to 10.6, CTF .ds 4.4 to 5.5, EDF 4.3 to
# 7.5, BrainVision up to 8.6, EEGLAB 4.8 to 9.4): a recording whose epochs
# overlap needs most (ds004837, 1,500 events of 1.2 s in 8.7 minutes: its
# epochs hold 3.4 times its data). Before, 4 times the size on disk, which was
# 0.4 times what ds_007181's EDF needs (one 1024 Hz signal among 256 Hz ones:
# read at 1024 Hz, 14 times its size on disk) and nothing for a BrainVision
# recording (its .vhdr alone).
#: What every worker holds whatever its recording (Python, NumPy, SciPy, MNE,
#: MEEGqc), in GB.
WORKER_GB = 0.5
#: A recording's need above :data:`WORKER_GB`, as a multiple of its data in
#: memory: 11, above every recording measured.
DEFAULT_EXPANSION = 11.0
DEFAULT_MEM_FRACTION = 0.5

_GB = 1024 ** 3


@dataclass(frozen=True)
class GuardLevel:
    """One named setting of the memory guard.

    The reserve is ``reserve_share`` of the machine's TOTAL RAM, never more
    than ``reserve_cap_gb``: a server keeps the cap, a laptop keeps a share it
    can afford.
    """

    label: str
    mem_fraction: float
    reserve_share: float
    reserve_cap_gb: float
    expansion: float


#: The levels offered by the GUI and by ``--memory-guard``. "balanced" is the
#: default: half the available RAM, 12.5 % of the total kept free (at most
#: 32 GB), 11 times a recording's data in memory, above every recording
#: measured. Cautious assumes 13 (a fifth more, for data unlike any measured);
#: Permissive 6, which 14 of the 21 recordings measured stayed under (a
#: recording with many overlapping epochs needs more).
GUARD_LEVELS: Dict[str, GuardLevel] = {
    "cautious": GuardLevel("Cautious", 0.35, 0.25, 64.0, 13.0),
    "balanced": GuardLevel("Balanced", DEFAULT_MEM_FRACTION, 0.125, 32.0,
                           DEFAULT_EXPANSION),
    "permissive": GuardLevel("Permissive", 0.80, 0.0625, 16.0, 6.0),
}
DEFAULT_GUARD_LEVEL = "balanced"


def level_values(level: str, total_bytes: Optional[int] = None
                 ) -> Tuple[float, float, float]:
    """``(mem_fraction, mem_reserve_gb, expansion)`` of a level on this machine.

    ``total_bytes`` is the machine's total RAM (measured when omitted). The
    reserve is rounded to 0.1 GB so the GUI shows the same number it uses.
    """
    lv = GUARD_LEVELS[level]
    total = memory_total_bytes() if total_bytes is None else total_bytes
    if total is None:
        reserve = lv.reserve_cap_gb
    else:
        reserve = min(lv.reserve_cap_gb, lv.reserve_share * total / _GB)
    return lv.mem_fraction, round(reserve, 1), lv.expansion


def default_reserve_gb(total_bytes: Optional[int] = None) -> float:
    """The default level's reserve on this machine, in GB."""
    return level_values(DEFAULT_GUARD_LEVEL, total_bytes)[1]


# ── memory probe ────────────────────────────────────────────────────────────
def memory_available_bytes() -> Optional[int]:
    """Currently available RAM, or None when it cannot be determined.

    Uses ``psutil`` so Linux, macOS and Windows behave identically. "Available"
    rather than "free" matters: on this machine free was 164 GB while available
    was 896 GB, the difference being reclaimable page cache. Sizing against
    "free" would throttle to nothing on an otherwise idle machine.
    """
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def memory_total_bytes() -> Optional[int]:
    """The machine's total RAM, or None when it cannot be determined."""
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        return None


def usable_bytes(
    *,
    mem_fraction: float = DEFAULT_MEM_FRACTION,
    mem_reserve_gb: Optional[float] = None,
    available: Optional[int] = None,
) -> Tuple[Optional[int], Optional[float]]:
    """``(available, usable)`` in bytes: what the guard may hand to recordings.

    ``usable`` is ``(available - reserve) * mem_fraction``, never negative.
    ``mem_reserve_gb=None`` means the default level's reserve on this machine.
    Both are None when the available memory cannot be measured.
    """
    avail = memory_available_bytes() if available is None else available
    if avail is None:
        return None, None
    reserve = default_reserve_gb() if mem_reserve_gb is None else mem_reserve_gb
    return avail, max(0.0, avail - reserve * _GB) * float(mem_fraction)


# ── the budget ──────────────────────────────────────────────────────────────
def _sizes_largest_first(candidates: Sequence, sizes: Optional[Sequence[int]]) -> list:
    """The candidates' data in memory (``sizes``, else :func:`memory_bytes`),
    largest first, an unmeasurable file charged the median known size rather
    than zero; ``[]`` when none can be measured."""
    if sizes is None:
        sizes = [memory_bytes(c) for c in candidates]
    known = sorted((s for s in sizes if s > 0), reverse=True)
    if not known:
        return []
    # Unmeasurable files are charged the median known size rather than zero.
    median = known[len(known) // 2]
    return sorted((s if s > 0 else median for s in sizes), reverse=True)


def _packed(full: Sequence[int], usable: float, expansion: float) -> int:
    """How many of the recordings ``full`` (largest first) fit together in
    ``usable`` bytes, each needing :func:`need_bytes` (the first always)."""
    total = 0.0
    take = 0
    for s in full:
        cost = need_bytes(s, expansion)
        if take >= 1 and total + cost > usable:
            break
        total += cost
        take += 1
    return take


def memory_budget(
    candidates: Sequence,
    *,
    mem_fraction: float = DEFAULT_MEM_FRACTION,
    mem_reserve_gb: Optional[float] = None,
    expansion: float = DEFAULT_EXPANSION,
    sizes: Optional[Sequence[int]] = None,
) -> Tuple[int, str]:
    """How many of ``candidates`` can be held in RAM at once, right now.

    Each recording needs :func:`need_bytes` of its data in memory
    (:func:`memory_bytes`; ``sizes`` gives them instead). Packs greedily from
    the largest recording down, rather than assuming the mean: a single
    subject can mix a 517 MB and a 1 MB recording, and a mean-based estimate
    is optimistic exactly when it matters.

    ``mem_reserve_gb=None`` means the default level's reserve on this machine.

    Returns ``(count, explanation)``. ``count`` is never below 1 - the guard
    limits concurrency, it never refuses to make progress; the explanation
    says what the largest recording needs and, when that alone is more than
    the memory for recordings, that they run one at a time.
    """
    n = len(candidates)
    if n == 0:
        return 1, "no candidates"

    if mem_reserve_gb is None:
        mem_reserve_gb = default_reserve_gb()
    avail, usable = usable_bytes(mem_fraction=mem_fraction,
                                 mem_reserve_gb=mem_reserve_gb)
    if avail is None:
        return n, "memory unknown (psutil unavailable) - not limiting"

    full = _sizes_largest_first(candidates, sizes)
    if not full:
        return n, "sizes unknown - not limiting"

    take = max(1, min(_packed(full, usable, expansion), n))
    return take, _explained(avail, mem_reserve_gb, mem_fraction, usable, full[0], expansion, take, n)


def _explained(avail: int, reserve_gb: float, fraction: float, usable: float, largest: int, expansion: float,
               take: int, n: int) -> str:
    """What the guard decided, as the log says it: the memory it may give,
    what the ``largest`` recording (its data in memory) needs, how many of
    ``n`` it takes, and that they run one at a time when the largest alone
    needs more than ``usable``."""
    need = need_bytes(largest, expansion)
    why = (
        f"{avail / _GB:.1f} GB available, reserve {reserve_gb:.1f} GB, "
        f"fraction {fraction:.2f}: {usable / _GB:.1f} GB for recordings; "
        f"the largest, {largest / _GB:.2f} GB in memory, needs {need / _GB:.1f} GB "
        f"({WORKER_GB:g} GB + {expansion:g} x its data) -> {take} of {n}"
    )
    if need > usable:
        why += f"; it alone needs more than the {usable / _GB:.1f} GB, so one at a time"
    return why


def need_bytes(memory: int, expansion: float = DEFAULT_EXPANSION) -> float:
    """What a worker is assumed to need for a recording whose data take
    ``memory`` bytes in memory (:func:`memory_bytes`): what every worker
    holds (:data:`WORKER_GB`) and ``expansion`` times the data."""
    return WORKER_GB * _GB + float(expansion) * memory


def effective_jobs(
    requested_jobs: int,
    candidates: Sequence,
    *,
    enabled: bool = True,
    mem_fraction: float = DEFAULT_MEM_FRACTION,
    mem_reserve_gb: Optional[float] = None,
    expansion: float = DEFAULT_EXPANSION,
) -> Tuple[int, Optional[str]]:
    """Clamp a requested worker count to what memory allows.

    ``enabled=False`` switches the guard off: the request is returned as it is.
    ``mem_reserve_gb=None`` means the default level's reserve on this machine.

    Returns ``(jobs, note)``. ``note`` says what the guard decided, so a run's
    log shows it whether or not it reduced anything; it is None only when no
    parallelism was requested (``n_jobs`` 0 or 1), where there is nothing to
    decide.
    """
    if requested_jobs in (0, 1):
        return requested_jobs, None
    cpu = os.cpu_count() or 1
    want = cpu if requested_jobs < 0 else requested_jobs   # -1 means "all cores"

    if not enabled:
        return requested_jobs, (
            f"memory guard off: {want} worker(s) as requested, whatever the "
            f"memory")

    allowed, why = memory_budget(
        candidates, mem_fraction=mem_fraction,
        mem_reserve_gb=mem_reserve_gb, expansion=expansion)
    # memory_budget caps at len(candidates); when everything fits, memory was
    # never the constraint and the guard should not claim credit for a
    # reduction that simply reflects how many recordings exist.
    if allowed >= len(candidates):
        return requested_jobs, (
            f"memory guard: all {len(candidates)} recording(s) fit in memory "
            f"at once ({why})")
    if allowed >= want:
        return requested_jobs, (
            f"memory guard: the {want} requested worker(s) fit in memory ({why})")
    return allowed, (
        f"n_jobs {want} reduced to {allowed} by the memory guard ({why})")



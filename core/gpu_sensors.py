"""GPU clock, temperature and fan while a long job runs, so a card that slows itself down because it is hot says so.

A card at its temperature limit keeps working and simply lowers its clock: training gets slower minute by minute, with
no error anywhere. `Monitor` samples in a thread; `heat_problem` is the judgement, free of any hardware.

Sources, read only: AMD on Windows through the driver's own library (atiadlxx.dll), AMD on Linux through sysfs, NVIDIA
through nvidia-smi. Only the first has been run on real hardware. Anything missing = no readings, never an error.
"""
from __future__ import annotations

import ctypes
import glob
import os
import subprocess
import sys
import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    clock: int                   # MHz, the graphics clock
    temp: int                    # deg C: the hotspot where the card reports one, else the GPU temperature
    fan: int | None = None       # percent
    busy: int = 100              # percent
    limited: bool = False        # the driver itself says heat is holding the clock down (NVIDIA)


# A hotspot this warm is at or near the limit of the AMD cards that report one (110). NVIDIA reports its own reason.
HOT_C = 105
CLOCK_DROP = 0.88                # the clock now, against the best this run has seen


def heat_problem(readings: list[Reading], best_clock: int) -> bool:
    """True when the busy readings show a hot card running well below the clock it reached earlier."""
    busy = [r for r in readings if r.busy >= 90]
    if len(busy) < 3 or best_clock <= 0:
        return False
    clock = sorted(r.clock for r in busy)[len(busy) // 2]
    hot = sum(r.temp >= HOT_C or r.limited for r in busy) >= len(busy) / 2
    return hot and clock < best_clock * CLOCK_DROP


# ---- AMD, Windows --------------------------------------------------------------------------------------------------
class _Adl:
    """The Radeon driver's sensor log (ADL2_New_QueryPMLogData_Get), as its own overlay reads it."""
    CLOCK, FAN, BUSY, EDGE, HOTSPOT = 1, 15, 19, 8, 27

    class _Sensor(ctypes.Structure):
        _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]

    def __init__(self):
        class Out(ctypes.Structure):
            _fields_ = [("size", ctypes.c_int), ("sensors", self._Sensor * 256)]
        self._out = Out
        self._dll = ctypes.WinDLL("atiadlxx.dll")
        self._buffers = []
        self._alloc = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_int)(self._malloc)    # kept: the driver calls it
        self._ctx = ctypes.c_void_p()
        if self._dll.ADL2_Main_Control_Create(self._alloc, 1, ctypes.byref(self._ctx)) != 0:
            raise OSError("the Radeon driver library did not start")
        count = ctypes.c_int()
        self._dll.ADL2_Adapter_NumberOfAdapters_Get(self._ctx, ctypes.byref(count))
        self._adapters = range(min(max(count.value, 1), 32))

    def _malloc(self, size):
        self._buffers.append(ctypes.create_string_buffer(size))
        return ctypes.addressof(self._buffers[-1])

    def _one(self, index):
        out = self._out()
        if self._dll.ADL2_New_QueryPMLogData_Get(self._ctx, index, ctypes.byref(out)) != 0:
            return None
        s = {i: x.value for i, x in enumerate(out.sensors) if x.supported}
        temp = s.get(self.HOTSPOT) or s.get(self.EDGE)
        if not temp or self.CLOCK not in s:
            return None
        return Reading(s[self.CLOCK], temp, s.get(self.FAN), s.get(self.BUSY, 100))

    def read(self):
        """The busiest adapter: one card shows up once per display output, and an integrated GPU beside it idles."""
        found = [r for r in map(self._one, self._adapters) if r]
        return max(found, key=lambda r: (r.busy, r.temp), default=None)


# ---- AMD, Linux ----------------------------------------------------------------------------------------------------
class _Sysfs:
    def __init__(self, root="/sys/class/drm"):
        self._cards = [d for d in glob.glob(os.path.join(root, "card*", "device"))
                       if glob.glob(os.path.join(d, "hwmon", "hwmon*", "freq1_input"))]
        if not self._cards:
            raise OSError("no amdgpu sensors")

    @staticmethod
    def _int(path):
        try:
            with open(path, encoding="ascii") as f:
                return int(f.read())
        except (OSError, ValueError):
            return None

    def _one(self, card):
        mon = glob.glob(os.path.join(card, "hwmon", "hwmon*"))[0]
        clock = self._int(os.path.join(mon, "freq1_input"))
        temp = self._int(os.path.join(mon, "temp2_input")) or self._int(os.path.join(mon, "temp1_input"))
        if not clock or not temp:
            return None
        fan, busy = self._int(os.path.join(mon, "pwm1")), self._int(os.path.join(card, "gpu_busy_percent"))
        return Reading(clock // 1_000_000, temp // 1000, None if fan is None else round(fan / 2.55),
                       100 if busy is None else busy)

    def read(self):
        found = [r for r in map(self._one, self._cards) if r]
        return max(found, key=lambda r: (r.busy, r.temp), default=None)


# ---- NVIDIA --------------------------------------------------------------------------------------------------------
def parse_nvidia_smi(line: str) -> Reading | None:
    """One csv line of clocks.gr, temperature.gpu, fan.speed, utilization.gpu, clocks_throttle_reasons.active."""
    parts = [p.strip() for p in line.split(",")]
    try:
        reasons = int(parts[4], 16)
        return Reading(int(parts[0]), int(parts[1]), int(parts[2]) if parts[2].isdigit() else None,
                       int(parts[3]) if parts[3].isdigit() else 100, bool(reasons & (0x20 | 0x40)))
    except (IndexError, ValueError):
        return None


class _NvidiaSmi:
    _CMD = ["nvidia-smi", "--format=csv,noheader,nounits",
            "--query-gpu=clocks.gr,temperature.gpu,fan.speed,utilization.gpu,clocks_throttle_reasons.active"]

    def __init__(self):
        if self.read() is None:
            raise OSError("nvidia-smi gave no readings")

    def read(self):
        out = subprocess.run(self._CMD, capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        found = [r for r in map(parse_nvidia_smi, out.splitlines()) if r]
        return max(found, key=lambda r: (r.busy, r.temp), default=None)


def open_source():
    """The first source that works here, or None."""
    kinds = ([_Adl] if sys.platform == "win32" else [_Sysfs]) + [_NvidiaSmi]
    for kind in kinds:
        try:
            source = kind()
            if source.read() is not None:
                return source
        except Exception:  # noqa: BLE001 - no such card or driver: the next one, or no readings at all
            continue
    return None


class Monitor:
    """Samples in a daemon thread. `take()` hands over the readings since the last call."""

    def __init__(self, every: float = 5.0, source=None):
        self._every, self._source = every, source
        self._readings: list[Reading] = []
        self._lock, self._stop = threading.Lock(), threading.Event()
        self.best_clock = 0
        self._thread = threading.Thread(target=self._loop, name="gpu-sensors", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _loop(self):
        source = self._source or open_source()
        failures = 0
        while source is not None and failures < 3 and not self._stop.wait(self._every):
            try:
                r = source.read()
                failures = 0
            except Exception:  # noqa: BLE001 - a driver reset, a killed nvidia-smi: give up quietly after three
                r, failures = None, failures + 1
            if r is not None:
                self.add(r)

    def add(self, r: Reading):
        with self._lock:
            self._readings.append(r)
            if r.busy >= 90:
                self.best_clock = max(self.best_clock, r.clock)

    def take(self) -> list[Reading]:
        with self._lock:
            out, self._readings = self._readings, []
        return out

    def stop(self):
        self._stop.set()


def summary(readings: list[Reading], best_clock: int) -> str:
    """"GPU 1420 MHz (best 2105), 111 C, fan 100%" over the busy readings, or ""."""
    busy = [r for r in readings if r.busy >= 90]
    if not busy:
        return ""
    clock = sorted(r.clock for r in busy)[len(busy) // 2]
    fan = max((r.fan for r in busy if r.fan is not None), default=None)
    return (f"GPU {clock} MHz (best {max(best_clock, clock)}), up to {max(r.temp for r in busy)} C"
            + (f", fan {fan}%" if fan is not None else ""))

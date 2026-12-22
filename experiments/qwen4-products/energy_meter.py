"""GPU-reported cumulative energy before and after a blocking generation call."""

import ctypes as C
from time import perf_counter_ns, sleep


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bounds(sample):
    """Use the first post-call reading. Keep adjacent readings for sensitivity."""
    before, after = sample["pre"], sample["post"]
    begin, end = sample["begin_ns"], sample["end_ns"]
    for group in (before, after):
        require(2 <= len(group) <= 512, "Missing adjacent tick")
        last = -1
        for start, finish, value in group:
            require(
                all(type(i) is int and i >= 0 for i in (start, finish, value))
                and last < start <= finish,
                "Bad cumulative energy timestamp",
            )
            last = finish
        require(
            all(x[2] == group[0][2] for x in group[:-1]) and group[-1][2] > group[0][2],
            "Missing or decreasing tick",
        )
    a, b, c, d = before[0], before[-1], after[0], after[-1]
    require(
        type(begin) is int
        and type(end) is int
        and b[1] <= begin < end <= c[0]
        and b[2] < c[2],
        "Reversed counter or time",
    )
    return {
        "outer_ns": end - begin,
        "bracket_ns": c[1] - b[1],
        "mj": c[2] - b[2],
        "next_mj": d[2] - b[2],
        "pre_tick_mj": b[2] - a[2],
        "post_tick_mj": d[2] - c[2],
        "before_wait_ns": b[1] - a[0],
        "after_wait_ns": d[1] - c[0],
    }


class Meter:
    """Read from the sole GPU in this experiment without creating a CUDA context."""

    def __init__(self):
        self.nv = C.CDLL("libnvidia-ml.so.1")
        uint = C.c_uint
        dev = C.c_void_p
        ptr = C.POINTER
        abi = {
            "nvmlInit_v2": [],
            "nvmlDeviceGetCount_v2": [ptr(uint)],
            "nvmlDeviceGetHandleByIndex_v2": [uint, ptr(dev)],
            "nvmlDeviceGetName": [dev, C.c_char_p, uint],
            "nvmlDeviceGetTotalEnergyConsumption": [dev, ptr(C.c_ulonglong)],
            "nvmlDeviceGetTemperature": [dev, C.c_int, ptr(uint)],
            "nvmlSystemGetDriverVersion": [C.c_char_p, uint],
            "nvmlShutdown": [],
        }
        for name, params in abi.items():
            f = getattr(self.nv, name)
            f.argtypes = params
            f.restype = C.c_int
        self._get("nvmlInit_v2")
        try:
            count = uint()
            self._get("nvmlDeviceGetCount_v2", C.byref(count))
            require(count.value == 1, "Need one GB10")
            self.dev = dev()
            self._get("nvmlDeviceGetHandleByIndex_v2", 0, C.byref(self.dev))
            name = C.create_string_buffer(128)
            driver = C.create_string_buffer(128)
            self._get("nvmlDeviceGetName", self.dev, name, len(name))
            self._get("nvmlSystemGetDriverVersion", driver, len(driver))
            self.gpu = name.value.decode()
            self.driver = driver.value.decode()
            require(self.gpu == "NVIDIA GB10", "Wrong device")
            self.zero = perf_counter_ns()
            self.base = self._read()
        except BaseException:
            self._get("nvmlShutdown")
            raise

    def _get(self, fn, *args):
        rc = getattr(self.nv, fn)(*args)
        if rc:
            raise RuntimeError(f"NVML {fn} failed ({rc})")

    def _read(self):
        entry = C.c_ulonglong()
        self._get("nvmlDeviceGetTotalEnergyConsumption", self.dev, C.byref(entry))
        return entry.value

    def temp(self):
        t = C.c_uint()
        self._get("nvmlDeviceGetTemperature", self.dev, 0, C.byref(t))
        return t.value

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._get("nvmlShutdown")

    def now(self):
        return perf_counter_ns() - self.zero

    def tick(self):
        samples = []
        while True:
            start = self.now()
            value = self._read() - self.base
            end = self.now()
            require(
                value >= 0 and (not samples or value >= samples[0][2]),
                "Device counter reset",
            )
            samples.append([start, end, value])
            if value > samples[0][2]:
                return samples
            if end - samples[0][0] > 2_000_000_000 or len(samples) >= 512:
                raise TimeoutError("No new cumulative energy reading")
            sleep(0.012)

    def call(self, generate):
        pre = self.tick()
        begin = self.now()
        value = generate()
        end = self.now()
        post = self.tick()
        window = {"pre": pre, "begin_ns": begin, "end_ns": end, "post": post}
        bounds(window)
        return value, window

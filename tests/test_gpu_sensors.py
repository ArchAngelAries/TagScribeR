"""The heat judgement, the readings' parsing and the sampling thread (no hardware)."""
from core import gpu_sensors as G


def R(clock, temp, busy=100, limited=False, fan=100):
    return G.Reading(clock, temp, fan, busy, limited)


def test_a_hot_card_far_below_its_best_clock_is_a_heat_problem():
    assert G.heat_problem([R(1500, 111), R(1450, 110), R(1420, 111)], 2109)
    assert not G.heat_problem([R(2050, 111)] * 3, 2109)              # hot, but at speed
    assert not G.heat_problem([R(1500, 70)] * 3, 2109)               # a power limit or a light load, not heat
    assert not G.heat_problem([R(1400, 111)] * 2, 2109)              # too few readings to say
    assert not G.heat_problem([R(100, 111, busy=5)] * 9, 2109)       # idle between epochs
    assert G.heat_problem([R(1500, 84, limited=True)] * 3, 2109)     # the driver says so itself


def test_nvidia_smi_lines():
    assert G.parse_nvidia_smi("2520, 71, 45, 99, 0x0000000000000004") == G.Reading(2520, 71, 45, 99, False)
    assert G.parse_nvidia_smi("1800, 88, [N/A], 99, 0x0000000000000020").limited
    assert G.parse_nvidia_smi("[N/A], x") is None


def test_the_monitor_collects_hands_over_and_survives_a_failing_source():
    class Source:
        n = 0

        def read(self):
            self.n += 1
            if self.n > 2:
                raise OSError("driver reset")
            return R(2000 - self.n, 80)
    m = G.Monitor(every=0.005, source=Source()).start()
    m._thread.join(5)
    assert not m._thread.is_alive()                                  # gave up after three failures
    got = m.take()
    assert [r.clock for r in got] == [1999, 1998] and m.best_clock == 1999 and m.take() == []
    assert G.summary(got, 2100) == "GPU 1999 MHz (best 2100), up to 80 C, fan 100%"
    assert G.summary([R(10, 40, busy=0)], 2100) == ""


def test_sysfs_readings(tmp_path):
    mon = tmp_path / "card1" / "device" / "hwmon" / "hwmon3"
    mon.mkdir(parents=True)
    for name, v in (("freq1_input", 1500000000), ("temp1_input", 80000), ("temp2_input", 109000), ("pwm1", 255)):
        (mon / name).write_text(f"{v}\n")
    (mon.parent.parent / "gpu_busy_percent").write_text("99\n")
    assert G._Sysfs(str(tmp_path)).read() == G.Reading(1500, 109, 100, 99)


def test_stop_ends_the_thread():
    m = G.Monitor(every=30, source=object()).start()
    m.stop()
    m._thread.join(5)
    assert not m._thread.is_alive()

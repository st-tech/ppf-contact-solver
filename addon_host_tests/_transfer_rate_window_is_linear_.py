# File: addon_host_tests/_transfer_rate_window_is_linear_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The transfer speed shown during an upload or a fetch is read from the samples
# of the last few seconds, and a sample is taken for every chunk (32 KiB). The
# window filtered all its samples on each one, so a fast link, which holds
# thousands of samples in the window, spent more time on the window than on the
# socket (a 256 MB send over a local socket ran at 130 MB/s, and at 2200 MB/s
# once the window dropped only the samples that left it).
#
# The clock below counts its subtractions, which is what the window does with
# each sample it looks at, so the count holds at this small size where the time
# it saves does not show.
#
#   python -m pytest addon_host_tests/_transfer_rate_window_is_linear_.py

import random

from conftest import load_addon_module

STATUS = load_addon_module("core.status")


class Clock(float):
    """A time that counts the subtractions made with it."""

    looks = 0

    def __sub__(self, other):
        Clock.looks += 1
        return float(self) - float(other)


class OldCalculator:
    """The calculator as it was: the whole window filtered on every sample."""

    def __init__(self, window_seconds=3.0):
        self.window_seconds = window_seconds
        self.samples = []

    def add_sample(self, now, bytes_processed):
        self.samples.append((now, bytes_processed))
        self.samples = [
            (t, b) for t, b in self.samples if now - t <= self.window_seconds
        ]

    def get_bytes_per_second(self):
        if len(self.samples) <= 1:
            return 0.0
        t0, b0 = self.samples[0]
        t1, b1 = self.samples[-1]
        elapsed = t1 - t0
        return (b1 - b0) / elapsed if elapsed > 0 else 0.0


class Time:
    now = 0.0

    @staticmethod
    def time():
        return Clock(Time.now)


def _run(rate_per_s, seconds):
    """Feed *seconds* of a stream of *rate_per_s* chunks a second; the number
    of subtractions the calculator made, and the speeds it read."""
    real, STATUS.time = STATUS.time, Time
    try:
        calc = STATUS.BytesPerSecondCalculator(3.0)
        Clock.looks = 0
        speeds = []
        for i in range(rate_per_s * seconds):
            Time.now = 1000.0 + i / rate_per_s
            calc.add_sample(i * 32768)
            speeds.append(calc.get_bytes_per_second())
        return Clock.looks, speeds
    finally:
        STATUS.time = real


def test_a_sample_costs_a_step_however_many_the_window_holds():
    # Doubling the rate doubles the samples in the window. A filter of the
    # whole window made the work grow with the square of the rate.
    slow, _ = _run(200, 5)
    fast, _ = _run(400, 5)
    # At most one look at the front for the sample added, one per sample
    # dropped and one for the speed read after it.
    assert fast <= 3 * 400 * 5 + 8, fast
    assert fast < 3 * slow, (slow, fast)


def test_the_speeds_are_the_ones_the_old_window_gave():
    rng = random.Random(7)
    for trial in range(20):
        window = rng.choice([0.5, 1.0, 3.0])
        real, STATUS.time = STATUS.time, Time
        try:
            new = STATUS.BytesPerSecondCalculator(window)
            old = OldCalculator(window)
            now, total = 1000.0, 0
            for _ in range(rng.randrange(0, 300)):
                now += rng.choice([0.0, 0.001, 0.01, 0.2, 1.5])
                total += rng.randrange(0, 65536)
                Time.now = now
                new.add_sample(total)
                old.add_sample(now, total)
                assert new.get_bytes_per_second() == old.get_bytes_per_second()
                assert list(new.samples) == old.samples
        finally:
            STATUS.time = real


def test_an_empty_calculator_reads_zero():
    assert STATUS.BytesPerSecondCalculator(3.0).get_bytes_per_second() == 0.0

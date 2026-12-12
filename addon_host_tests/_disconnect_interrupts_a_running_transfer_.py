# File: _disconnect_interrupts_a_running_transfer_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Disconnect raises the flag of a transfer still running for the connection
# it ends. A native or Docker backend's disconnect closes nothing the job
# reads, so the transfer ran to its end with its report dropped, and the next
# connection's first query waited behind it. The jobs of the next connection
# start with a lowered flag.

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def runner_mod():
    return load_addon_module("core.effect_runner")


def test_disconnect_raises_the_running_jobs_flag_and_renews_it(runner_mod):
    class Engine:
        def dispatch(self, event):
            pass

    runner = runner_mod.EffectRunner(Engine())
    runner.stop()
    job_flag = runner._interrupt
    assert not job_flag.is_set()
    runner._do_disconnect()
    assert job_flag.is_set()
    assert runner._interrupt is not job_flag
    assert not runner._interrupt.is_set()


class FailingBackend:
    backend_type = "ssh"

    def exec_command(self, *a, **k):
        raise OSError("closed")


def test_a_probe_of_a_replaced_connection_writes_nothing(runner_mod):
    gpu_devices = load_addon_module("core.gpu_devices")

    class Engine:
        def dispatch(self, event):
            pass

    runner = runner_mod.EffectRunner(Engine())
    runner.stop()
    gpu_devices.forget_devices()
    first = runner._conn_gen
    # The attempt was adopted at *first*; a disconnect and a new connection
    # moved on before its probe began.
    runner._next_connection()
    runner._probe_solver_host_gpus(FailingBackend(), first)
    assert gpu_devices.gpu_probe_error() == ""
    runner._probe_solver_host_gpus(FailingBackend(), runner._conn_gen)
    assert "nvidia-smi" in gpu_devices.gpu_probe_error()
    gpu_devices.forget_devices()

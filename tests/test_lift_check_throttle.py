"""lift_check.py 一启动就在 Windows 上关掉省电节流：只在 Windows 上做，做不成不影响判断。

Windows 11 会把没有窗口的后台进程在跑了约 3 秒以后降速好几倍，
带模型、整张照片另找的那些图因此超过模型那一步的 5 秒。这里的测试在别的系统上用一个假的 kernel32 代替。
"""

import ctypes
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ONSITE = ROOT / "scripts" / "onsite"
sys.path.insert(0, str(ONSITE))
import lift_check as lc  # noqa: E402


class FakeFn:
    """假的 Windows 函数：记下每次调用的参数，返回给定的值或抛给定的异常。argtypes / restype 照样能设。"""

    def __init__(self, result=1, error=None):
        self.result, self.error, self.calls = result, error, []

    def __call__(self, *args):
        self.calls.append(args)
        if self.error is not None:
            raise self.error
        return self.result


class FakeKernel:
    def __init__(self, set_result=1, set_error=None, handle=1234):
        self.GetCurrentProcess = FakeFn(result=handle)
        self.SetProcessInformation = FakeFn(result=set_result, error=set_error)


def windows(monkeypatch, kernel):
    """当成 Windows；kernel 是假的 kernel32，或者一个异常（加载 kernel32 时抛）。"""
    monkeypatch.setattr(lc, "_WINDOWS", True)

    def load():
        if isinstance(kernel, BaseException):
            raise kernel
        return kernel

    monkeypatch.setattr(lc, "_kernel32", load)


def test_not_windows_does_nothing(monkeypatch):
    monkeypatch.setattr(lc, "_WINDOWS", False)
    touched = []
    monkeypatch.setattr(lc, "_kernel32", lambda: touched.append(1) or FakeKernel())
    assert lc.no_power_throttling() is None
    assert touched == []


def test_windows_flag_follows_os_name():
    assert lc._WINDOWS == (lc.os.name == "nt")


def test_windows_asks_for_no_throttling(monkeypatch):
    k = FakeKernel(handle=4321)
    windows(monkeypatch, k)
    assert lc.no_power_throttling() is True
    assert len(k.GetCurrentProcess.calls) == 1
    assert len(k.SetProcessInformation.calls) == 1
    handle, info_class, state, size = k.SetProcessInformation.calls[0]
    assert handle == 4321
    # ProcessPowerThrottling = 4；结构是三个 32 位数：Version 1、ControlMask 1（执行速度节流）、StateMask 0（不要节流）
    assert info_class == 4
    # 要传结构的地址（byref），直接传结构的话真的 Windows 上 c_void_p 不收，会抛 TypeError、一直关不掉
    assert type(state).__name__ == "CArgObject"
    ctypes.c_void_p.from_param(state)
    obj = state._obj
    assert (obj.Version, obj.ControlMask, obj.StateMask) == (1, 1, 0)
    assert size == 12 == ctypes.sizeof(obj)


def test_windows_types_declared(monkeypatch):
    # 64 位 Windows 上句柄是 64 位的：不声明类型的话 ctypes 按 int 传，会被截断。
    k = FakeKernel()
    windows(monkeypatch, k)
    lc.no_power_throttling()
    assert k.GetCurrentProcess.restype is ctypes.c_void_p
    assert list(k.SetProcessInformation.argtypes) == [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]


def test_windows_call_refused(monkeypatch):
    windows(monkeypatch, FakeKernel(set_result=0))
    assert lc.no_power_throttling() is False


@pytest.mark.parametrize("kernel", [OSError("没有 kernel32"), AttributeError("WinDLL"), ValueError("别的")])
def test_windows_cannot_load(monkeypatch, kernel):
    windows(monkeypatch, kernel)
    assert lc.no_power_throttling() is False


def test_windows_function_missing(monkeypatch):
    # Windows 7 的 kernel32 里没有 SetProcessInformation：取这个名字时就抛 AttributeError。
    # （Windows 8 到 Windows 10 1709 之前有这个函数，但不认这一项，返回 0：是 test_windows_call_refused 那种。）
    class Old:
        GetCurrentProcess = FakeFn(result=1)

    windows(monkeypatch, Old())
    assert lc.no_power_throttling() is False


def test_windows_function_raises(monkeypatch):
    windows(monkeypatch, FakeKernel(set_error=OSError("拒绝访问")))
    assert lc.no_power_throttling() is False


def test_run_switches_it_off_before_main(monkeypatch):
    monkeypatch.setitem(lc._THROTTLE, "state", None)
    order = []
    monkeypatch.setattr(lc, "no_power_throttling", lambda: order.append("throttle") or True)
    monkeypatch.setattr(lc, "main", lambda argv: order.append("main") or 0)
    assert lc.run() == 0
    assert order == ["throttle", "main"]


def test_run_goes_on_when_it_raises(monkeypatch):
    monkeypatch.setitem(lc._THROTTLE, "state", None)
    # 万一关节流这一步本身出了没想到的错，判断照常进行，结果和退出码都是 main 给的。
    def boom():
        raise RuntimeError("意外")

    seen = []
    monkeypatch.setattr(lc, "no_power_throttling", boom)
    monkeypatch.setattr(lc, "main", lambda argv: seen.append(argv) or 1)
    assert lc.run() == 1
    assert len(seen) == 1


def test_run_keeps_the_state_for_selftest(monkeypatch):
    monkeypatch.setitem(lc._THROTTLE, "state", None)
    monkeypatch.setattr(lc, "no_power_throttling", lambda: False)
    monkeypatch.setattr(lc, "main", lambda argv: 0)
    lc.run()
    assert lc._THROTTLE["state"] is False


@pytest.mark.parametrize("state, words", [(True, "已向 Windows 申请不节流"), (False, "没关掉"), (None, "不是 Windows")])
def test_throttle_text(state, words):
    assert words in lc._throttle_text(state)


def test_selftest_reports_it():
    out = subprocess.run([sys.executable, str(ONSITE / "lift_check.py"), "--selftest"], capture_output=True, timeout=300)
    err = out.stderr.decode("utf-8", "replace")
    assert out.stdout.decode().strip() == "SELFTEST PASS"
    assert "省电节流" in err
    # 这台不是 Windows 的电脑上
    if sys.platform != "win32":
        assert "不是 Windows" in err


def test_version_output_unchanged():
    out = subprocess.run([sys.executable, str(ONSITE / "lift_check.py"), "--version"], capture_output=True, timeout=60)
    assert out.stdout.decode() == lc.VERSION + "\n"
    assert out.returncode == 0



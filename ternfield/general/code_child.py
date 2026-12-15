"""Child process of the tool `run_code`: one Python interpreter for one episode. Started as
`python -I -S code_child.py`.

It never imports ternfield or mujoco and holds no simulator object: it is told neither the task, the seed nor the
scene, and `robot` is a proxy that sends each call to the parent and returns what comes back. What keeps the code
from the files, the network and other processes is the kernel: after the libraries are loaded a seccomp filter
leaves this process the system calls for computing and for the two pipes it already has, and every other call
(open, socket, fork, exec, kill, ptrace and the rest) fails with EPERM. The limited `import` and the removed
builtins, taken from the programmer arm's child, are there for plain error messages, not as the boundary.

The pipes carry one JSON line per message. From the parent: first the job (libraries, limits, robot calls), then
`{"code": ...}` for every run_code call and the result of every robot call. From here: `{"ready": true}`, a robot
call as `{"call": name, "args": {...}}`, and at the end of a run `{"done": true, ...}`. An image follows its JSON
line as raw bytes, in either direction.
"""

import ctypes
import errno
import importlib
import importlib.util
import json
import linecache
import os
import platform
import struct
import sys
import traceback
import types

SOURCE_NAME = "<run_code {}>"
# What is left after the filter: reading and writing open pipes, memory, signals' return, time, random bytes, exit.
ALLOWED_SYSCALLS = {
    "read": 0, "write": 1, "close": 3, "fstat": 5, "lseek": 8, "mmap": 9, "mprotect": 10, "munmap": 11, "brk": 12,
    "rt_sigaction": 13, "rt_sigprocmask": 14, "rt_sigreturn": 15, "sched_yield": 24, "mremap": 25, "madvise": 28,
    "nanosleep": 35, "getpid": 39, "exit": 60, "gettimeofday": 96, "getrusage": 98, "sigaltstack": 131,
    "futex": 202, "restart_syscall": 219, "clock_gettime": 228, "clock_nanosleep": 230, "exit_group": 231,
    "getrandom": 318,
}  # fmt: skip
AUDIT_ARCH_X86_64 = 0xC000003E
X32_SYSCALL_BIT = 0x40000000
PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2
SECCOMP_RET_ALLOW, SECCOMP_RET_KILL_PROCESS, SECCOMP_RET_ERRNO = 0x7FFF0000, 0x80000000, 0x00050000
BPF_LOAD_WORD, BPF_JUMP_EQUAL, BPF_JUMP_AT_LEAST, BPF_RETURN = 0x20, 0x15, 0x35, 0x06


class RobotCallRefused(RuntimeError):
    """robot.get_image could not give an image; the message carries the status."""


def _close_the_system() -> None:
    """Install the seccomp filter. Raises OSError where the kernel or the machine does not support it."""
    if platform.machine() != "x86_64" or not sys.platform.startswith("linux"):
        raise OSError("the code sandbox needs Linux on x86_64")
    deny = SECCOMP_RET_ERRNO | errno.EPERM
    program = [
        (BPF_LOAD_WORD, 0, 0, 4),  # the architecture of the call
        (BPF_JUMP_EQUAL, 1, 0, AUDIT_ARCH_X86_64),
        (BPF_RETURN, 0, 0, SECCOMP_RET_KILL_PROCESS),
        (BPF_LOAD_WORD, 0, 0, 0),  # the call's number
        (BPF_JUMP_AT_LEAST, 0, 1, X32_SYSCALL_BIT),
        (BPF_RETURN, 0, 0, deny),
    ]
    for number in ALLOWED_SYSCALLS.values():
        program += [(BPF_JUMP_EQUAL, 0, 1, number), (BPF_RETURN, 0, 0, SECCOMP_RET_ALLOW)]
    program.append((BPF_RETURN, 0, 0, deny))
    instructions = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *line) for line in program))
    filter_program = struct.pack("HxxxxxxP", len(program), ctypes.addressof(instructions))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) or libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, filter_program, 0, 0):
        raise OSError(ctypes.get_errno(), "the kernel refused the seccomp filter")


def _view(name: str, allowed: list[str]) -> types.SimpleNamespace:
    """A module's public names; of the modules it carries, only those that may be imported themselves."""
    module = sys.modules[name]
    public = {}
    for key, value in vars(module).items():
        if key.startswith("_"):
            continue
        if not isinstance(value, types.ModuleType):
            public[key] = value
        elif f"{name}.{key}" in allowed and value is sys.modules.get(f"{name}.{key}"):
            public[key] = _view(f"{name}.{key}", allowed)
    return types.SimpleNamespace(**public)


def _limited_import(allowed: list[str]):
    views = {name: _view(name, allowed) for name in allowed if "." not in name}

    def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
        top, *rest = name.split(".")
        if not level and name not in allowed and top in views and name in sys.modules:
            # A library fetching a loaded part of itself from C, which takes the module from sys.modules whatever
            # is returned here. The same statement in the code gets a namespace with nothing in it.
            return types.SimpleNamespace() if fromlist else views[top]
        if level or name not in allowed:
            raise ImportError(f"import of {name!r} is not allowed (allowed: {', '.join(allowed)})")
        view = views[top]
        if fromlist:
            for part in rest:
                view = getattr(view, part)
        return view

    return limited_import


def _plain(value):
    """numpy arrays and numbers as lists and numbers, for the arguments of a robot call."""
    if type(value).__module__ == "numpy" and hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"a robot call cannot take a {type(value).__name__}")


class _Channel:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    def send(self, message: dict, payload: bytes = b"") -> None:
        self.writer.write(json.dumps(message, default=_plain).encode() + b"\n" + payload)
        self.writer.flush()

    def receive(self) -> dict:
        line = self.reader.readline()
        if not line:
            raise SystemExit(0)  # the parent is gone or done with this interpreter
        return json.loads(line)

    def receive_bytes(self, count: int) -> bytes:
        data = self.reader.read(count)
        if len(data) != count:
            raise SystemExit(0)
        return data


def _make_robot(calls: list[dict], image_shape: list[int], channel: _Channel, numpy):
    """An object with one method per robot call and nothing else: no attributes, no simulator."""

    def ask(name: str, parameters: list[str], args: tuple, kwargs: dict) -> dict:
        if len(args) > len(parameters):
            raise TypeError(f"{name}() takes at most {len(parameters)} positional arguments")
        arguments = {**dict(zip(parameters, args)), **kwargs}
        channel.send({"call": name, "args": {key: value for key, value in arguments.items() if value is not None}})
        return channel.receive()

    def method(call: dict):
        name, parameters = call["name"], call["parameters"]

        def robot_call(self, *args, **kwargs):
            result = ask(name, parameters, args, kwargs)
            if name != "get_image":
                return result
            if result["status"] != "ok":
                raise RobotCallRefused(f"get_image: {result['status']}: {result.get('error', '')}")
            pixels = numpy.frombuffer(channel.receive_bytes(result["bytes"]), dtype=numpy.uint8)
            return pixels.reshape(image_shape).copy()

        robot_call.__name__ = name
        return robot_call

    members = {call["name"]: method(call) for call in calls}
    return type("Robot", (), {**members, "__slots__": ()})()


class _Output:
    """What the code prints: the end of it, and whether the beginning was dropped."""

    def __init__(self, limit: int):
        self.limit, self.text, self.cut = limit, "", False

    def write(self, text: str) -> int:
        self.text += text
        if len(self.text) > 2 * self.limit:
            self.text, self.cut = self.text[-self.limit :], True
        return len(text)

    def flush(self) -> None:
        pass

    def end(self) -> tuple[str, bool]:
        return self.text[-self.limit :], self.cut or len(self.text) > self.limit


def _make_show(shown: list, limits: dict, numpy):
    max_height, max_width = limits["show_shape"]

    def show(image, caption=""):
        """Attach an image to this run's result. True when attached, False when the run already has its share."""
        pixels = numpy.asarray(image)
        colour = pixels.ndim == 3 and pixels.shape[2] == 3
        if pixels.dtype != numpy.uint8 or not (pixels.ndim == 2 or colour) or 0 in pixels.shape:
            raise ValueError("show takes a uint8 array of shape (height, width, 3) or (height, width)")
        if pixels.shape[0] > max_height or pixels.shape[1] > max_width:
            raise ValueError(f"show takes an image of at most {max_width} x {max_height} pixels")
        if len(shown) >= limits["show_count"]:
            shown.append(None)
            return False
        shown.append((numpy.ascontiguousarray(pixels).tobytes(), list(pixels.shape), str(caption)[: limits["caption"]]))
        return True

    return show


def _traceback(error: BaseException) -> str:
    """The traceback with the code's own frames only; this runner's and the libraries' paths stay out of it."""
    prefix = SOURCE_NAME.format("")[:-1]
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename.startswith(prefix)]
    lines = traceback.format_list(frames) + traceback.format_exception_only(error)
    return "Traceback (most recent call last):\n" + "".join(lines)


def _run(source: str, name: str, namespace: dict, output: _Output) -> str | None:
    """Execute one run_code call in the episode's namespace; the traceback if it raised."""
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    streams = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = output
    try:
        exec(compile(source, name, "exec"), namespace)
    except BaseException as error:
        return _traceback(error)
    finally:
        sys.stdout, sys.stderr = streams
    return None


def _helpers(path: str) -> types.ModuleType:
    """The programmer arm's child, loaded for its builtins and its resource limits."""
    spec = importlib.util.spec_from_file_location("program_child", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    # The protocol keeps its own handles; nothing the code prints may end up in it.
    channel = _Channel(os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb"))
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    job = channel.receive()
    helpers = _helpers(job["helpers"])
    sys.path.extend(job["library_paths"])
    for name in job["allowed_imports"] + job["preloaded"]:
        importlib.import_module(name)
    del sys.path[-len(job["library_paths"]) :]
    numpy = sys.modules["numpy"]
    limits = job["limits"]
    helpers._apply_limits(limits)
    _close_the_system()

    shown: list = []
    builtins = helpers._program_builtins([], job["forbidden_attributes"])
    builtins["__import__"] = _limited_import(job["allowed_imports"])
    namespace = {
        "__name__": "__main__",
        "__builtins__": builtins,
        "robot": _make_robot(job["robot_calls"], job["image_shape"], channel, numpy),
        "show": _make_show(shown, limits, numpy),
    }
    channel.send({"ready": True})
    runs = 0
    while True:
        source = channel.receive()["code"]
        runs += 1
        shown.clear()
        output = _Output(limits["stdout"])
        error = _run(source, SOURCE_NAME.format(runs), namespace, output)
        text, cut = output.end()
        images = [image for image in shown if image is not None]
        message = {
            "done": True,
            "error": error,
            "stdout": text,
            "stdout_cut": cut,
            "shown": [{"shape": shape, "caption": caption} for _, shape, caption in images],
            "not_shown": len(shown) - len(images),
        }
        channel.send(message, b"".join(data for data, _, _ in images))


if __name__ == "__main__":
    main()

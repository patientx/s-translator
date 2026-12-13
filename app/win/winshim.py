"""Windows compatibility for s-translator, loaded in every venv process by s_translator.pth.
It changes nothing in the project's own files."""
import os
import signal
import subprocess
import sys
import time
import types

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    HERE = os.path.dirname(os.path.abspath(__file__))

    # ---- missing POSIX names
    if not hasattr(signal, "SIGKILL"):
        signal.SIGKILL = signal.SIGTERM
    if not hasattr(os, "sync"):
        os.sync = lambda: None
    if not hasattr(os, "getuid"):
        os.getuid = lambda: os.environ.get("USERNAME", "user")

    # ---- resource.getrusage (only used for the RAM figure in timing.json)
    res = types.ModuleType("resource")
    res.RUSAGE_SELF = 0
    res.getrusage = lambda who: types.SimpleNamespace(ru_maxrss=0)
    sys.modules["resource"] = res

    # ---- durable_write() opens a folder and fsyncs it; final CBZ is fsynced through a read handle
    _open, _fsync = os.open, os.fsync

    def open_(path, flags, *a, **kw):
        if flags == os.O_RDONLY and os.path.isdir(path):
            return _open(os.devnull, os.O_RDWR)
        return _open(path, flags, *a, **kw)

    def fsync_(fd):
        try:
            _fsync(fd)
        except OSError as e:
            if e.errno not in (9, 22):  # EBADF / EINVAL: read handle or NUL
                raise

    os.open, os.fsync = open_, fsync_

    # ---- "die with parent": a job object that kills its processes when this process goes away
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    JOB = k32.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject(JOB, 9, ctypes.byref(info), ctypes.sizeof(info))

    # ---- Popen: no preexec_fn, no bash, our python gets UTF-8 mode
    _init = subprocess.Popen.__init__

    def popen_init(self, args, *a, **kw):
        die = kw.pop("preexec_fn", None) is not None
        if kw.pop("start_new_session", False):
            kw["creationflags"] = kw.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
        if isinstance(args, (list, tuple)) and args:
            args = [str(x) for x in args]
            if args[0] == "bash":  # sys_log.sh: Linux sensor log
                args = [sys.executable, "-I", "-c", "pass"]
            elif args[0].replace("/", "\\").lower().endswith("\\.venv\\bin\\python"):
                args = [sys.executable, "-X", "utf8", *args[1:]]
        _init(self, args, *a, **kw)
        if die:
            k32.AssignProcessToJobObject(JOB, int(self._handle))

    subprocess.Popen.__init__ = popen_init

    # ---- llama-server / sd-server environment (replaces rocm_env.py, which links ELF libraries)
    def server_env(server, environ=None):
        env = dict(os.environ if environ is None else environ)
        dirs = [os.path.dirname(os.path.abspath(server))]
        base = env.get("COMFY_SITE", "")
        for d in ("_rocm_sdk_devel\\bin", "_rocm_sdk_core\\bin", "torch\\lib"):
            if base and os.path.isdir(os.path.join(base, d)):
                dirs.append(os.path.join(base, d))
        env["PATH"] = os.pathsep.join(dirs + [env.get("PATH", "")])
        return env

    env_mod = types.ModuleType("rocm_env")
    env_mod.server_env = server_env
    sys.modules["rocm_env"] = env_mod

    # ---- ANSI escapes (progress line, QR code) in cmd.exe
    try:
        h = k32.GetStdHandle(-11)
        mode = wintypes.DWORD()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 4)
    except (OSError, AttributeError):
        pass

"""The part of fcntl.flock s-translator uses, on msvcrt (Windows only; this folder is on sys.path only there)."""
import msvcrt
import os
import time

LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8
_AT = 1 << 30  # lock one byte far past the end, so the file stays readable and writable


def flock(f, op):
    fd = f if isinstance(f, int) else f.fileno()
    pos = os.lseek(fd, 0, os.SEEK_CUR)
    try:
        while True:
            os.lseek(fd, _AT, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK if op & LOCK_UN else msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if op & LOCK_UN:
                    return
                if op & LOCK_NB:
                    raise
                time.sleep(0.2)
    finally:
        os.lseek(fd, pos, os.SEEK_SET)

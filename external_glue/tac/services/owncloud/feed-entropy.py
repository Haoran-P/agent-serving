"""Supply kernel-generated random bytes to legacy APR inside this chroot."""
import os
from pathlib import Path
import selectors
import stat
import sys

fifo = Path(sys.argv[1])
assert stat.S_ISFIFO(fifo.lstat().st_mode)
descriptor = os.open(fifo, os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW)
with selectors.DefaultSelector() as writable:
    writable.register(descriptor, selectors.EVENT_WRITE)
    while True:
        if writable.select(timeout=1):
            try:
                os.write(descriptor, os.urandom(4096))
            except BlockingIOError:
                pass

"""Use the whole computer, but never more memory than is free.

Everything here looks at the computer at the moment when the work starts. There are no fixed numbers of workers.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import psutil

SHARE = 0.7                                                          # of the free memory may be taken, the rest is for other programs


def cores():
    """Processor threads that this program may use."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def limits():
    """Bytes that this program may use at most, if it was started with a limit: in a container, as a job on a cluster or as a service (Linux)."""
    group = Path("/proc/self/cgroup")
    if group.exists():
        group = Path("/sys/fs/cgroup", group.read_text().rpartition("::")[2].strip().lstrip("/"))
        for g in (group, *group.parents):
            if (g / "memory.max").is_file() and (most := (g / "memory.max").read_text().strip()) != "max":
                yield int(most)


def free():
    """GB of memory that can be taken without pushing other programs out, and without passing a limit."""
    used = psutil.Process().memory_info().rss
    return max(0, min([psutil.virtual_memory().available, *(most - used for most in limits())])) / 2 ** 30


def workers(each):
    """How many pieces of work that take `each` GB fit side by side: one per core, if there is memory for all."""
    return max(1, min(cores(), int(SHARE * free() / each)))


def ahead(items, n=2):
    """The same items in the same order. Another thread prepares the next n while the last one is being worked on."""
    items, end = iter(items), object()
    with ThreadPoolExecutor(1) as thread:
        waiting = deque(thread.submit(next, items, end) for _ in range(n))
        while (item := waiting.popleft().result()) is not end:
            waiting.append(thread.submit(next, items, end))
            yield item

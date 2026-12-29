"""How much work fits this computer: every core is used, but never more jobs at once than fit in the memory that is free now."""

import os

import psutil


def cores():
    """All cores this program may use. SYNC_XDEVICE_CORES sets fewer, for when something else is running."""
    wanted = os.environ.get("SYNC_XDEVICE_CORES")
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(int(wanted), allowed)) if wanted else allowed


def free_memory():
    """Bytes that can be used now. SYNC_XDEVICE_MEMORY_GB sets less."""
    free = psutil.virtual_memory().available
    wanted = os.environ.get("SYNC_XDEVICE_MEMORY_GB")
    return min(free, int(float(wanted) * 1e9)) if wanted else free


def jobs(bytes_each, cores, free, reserved=0):
    """How many jobs of this size may run side by side: 70 % of the free memory, less what is `reserved` for other things."""
    return max(1, min(cores, int((0.7 * free - reserved) // max(1, bytes_each))))

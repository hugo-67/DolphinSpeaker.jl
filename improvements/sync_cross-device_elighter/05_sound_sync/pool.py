"""Parallel work at full capacity without running out of memory: as many workers as there are cores, but never more than fit in the memory that is free now."""
import os
from concurrent.futures import ProcessPoolExecutor
def free_gb(): return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1])/1e6
def workers(gb_each,cores_each=1): return max(1,min(int(os.environ.get("SYNC_CORES",os.cpu_count()))//cores_each,int(.8*free_gb()/gb_each)))
def pool(gb_each,cores_each=1): return ProcessPoolExecutor(workers(gb_each,cores_each))

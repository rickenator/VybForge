import os, glob, time
# Evict the checkpoint from the page cache while the engine runs. On a GB10 the page cache and the
# resident slab compete for the same 121 GB: measured 57.3 GB of the checkpoint held as Cached, which
# left 58 GB allocatable against the 90.1 GB a pair rank needs. Evicting it took free memory 63 -> 117 GB.
files = glob.glob("/srv/models/glm53-checkpoint/**/*", recursive=True)
while True:
    for p in files:
        try:
            fd = os.open(p, os.O_RDONLY)
            if os.fstat(fd).st_size:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except Exception:
            pass
    time.sleep(5)

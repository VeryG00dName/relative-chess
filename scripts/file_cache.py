"""Bounded hashing and advisory reclamation of completed training-file I/O.

These helpers do not modify file contents, unlink evidence, drop global caches,
or evict live Python/Torch objects. Cache advice is best effort on other OSes.
"""
import hashlib
import os


def sha256(path, *, release_cache=False):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    value = h.hexdigest()
    if release_cache:
        release_file_cache(path)
    return value


def release_file_cache(path, *, written=False, minimum_bytes=16 << 20):
    """Advise away a large file's clean pages after its copied data is owned.

    Newly written files are flushed individually first: DONTNEED alone cannot
    reclaim dirty writeback pages. An unavailable/failed hint is not a data I/O
    failure. A new file's actual writeback error still propagates. Call only
    after closing writers and completing loads/hashes; mmap
    users may fault pages back in normally. No system-wide sync or cache flush.
    """
    if not hasattr(os, 'posix_fadvise') or not hasattr(os, 'POSIX_FADV_DONTNEED'):
        return False
    try:
        stream = open(path, 'rb')
    except OSError:
        return False
    with stream:
        if os.fstat(stream.fileno()).st_size < minimum_bytes:
            return False
        if written:
            getattr(os, 'fdatasync', os.fsync)(stream.fileno())
        try:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            return True
        except OSError:
            return False

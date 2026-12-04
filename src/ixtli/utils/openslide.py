"""OpenSlide with libtiff warnings silenced.

Some scanners write TIFF tags that libtiff reports on standard error at every read. The
warnings come from C code, so they are silenced by pointing file descriptor 2 at
``/dev/null`` while OpenSlide opens a slide or reads from it. Threads share the
descriptor, so the redirection is reference-counted: the first block to enter redirects
it, the last to leave restores it, and reads in different threads still run in parallel.

Usage::

    from ixtli.utils.openslide import openslide
    slide = openslide.OpenSlide(path)
"""
import contextlib
import os
import threading

_LOCK = threading.Lock()
_STATE = {'depth': 0, 'saved': None, 'devnull': None}


@contextlib.contextmanager
def quiet_stderr():
    """Redirect file descriptor 2 to ``/dev/null`` while any such block is running."""
    with _LOCK:
        if _STATE['depth'] == 0:
            _STATE['devnull'] = os.open(os.devnull, os.O_WRONLY)
            _STATE['saved'] = os.dup(2)
            os.dup2(_STATE['devnull'], 2)
        _STATE['depth'] += 1
    try:
        yield
    finally:
        with _LOCK:
            _STATE['depth'] -= 1
            if _STATE['depth'] == 0:
                os.dup2(_STATE['saved'], 2)
                os.close(_STATE['saved'])
                os.close(_STATE['devnull'])


with quiet_stderr():
    import openslide as _openslide


class QuietOpenSlide(_openslide.OpenSlide):
    """``openslide.OpenSlide`` whose open, reads and close run with stderr silenced."""

    def __init__(self, filename):
        with quiet_stderr():
            super().__init__(filename)

    @property
    def dimensions(self):
        with quiet_stderr():
            return super().dimensions

    @property
    def level_dimensions(self):
        with quiet_stderr():
            return super().level_dimensions

    def get_thumbnail(self, size):
        with quiet_stderr():
            return super().get_thumbnail(size)

    def read_region(self, location, level, size):
        with quiet_stderr():
            return super().read_region(location, level, size)

    def close(self):
        with quiet_stderr():
            return super().close()


class _Module:
    """The subset of the ``openslide`` module used here, with :class:`QuietOpenSlide`."""

    OpenSlide = QuietOpenSlide
    OpenSlideError = _openslide.OpenSlideError


openslide = _Module()

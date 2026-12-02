"""Bounded cache of data derived from an owner, keyed by the owner's identity."""

from collections import OrderedDict
import threading
import weakref


class WeakIdentityLRU:
    """Cache by owner identity and configuration without retaining the owner.

    Values must not retain their owner. Owners must be weak-referenceable and
    remain unchanged while cached. Factories run outside the lock, so
    simultaneous misses may compute twice. The 32 most recent entries are kept.
    """

    capacity = 32

    def __init__(self):
        self._entries = OrderedDict()
        self._lock = threading.RLock()

    def get_or_create(self, owner, configuration, factory):
        key = (id(owner), configuration)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry[0]() is owner:
                self._entries.move_to_end(key)
                return entry[1]
        value = factory()
        with self._lock:
            self._entries[key] = (weakref.ref(owner), value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
        return value

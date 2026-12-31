"""Determinants as packed integers: what the growth of a basis and the stored matrix pass on, by the million."""

from collections.abc import Sequence

import numpy as np

from impurityModel.ed.ManyBodyUtils import SlaterDeterminant, pack_determinants_ordered_cy


class PackedKeys(Sequence):
    """Determinants as an array, ``words[i]`` the ``uint64`` words of the ``i``-th.

    An object is made of one when it is asked for. A list of objects takes some 100 bytes for each, this takes 8 for
    every 64 orbitals."""

    __slots__ = ("words",)

    def __init__(self, words):
        self.words = words

    @classmethod
    def of(cls, dets, n_words):
        """The determinants ``dets`` of ``n_words`` words each; ``dets`` itself if it is packed already."""
        if isinstance(dets, cls):
            return dets
        dets = list(dets)
        flat = pack_determinants_ordered_cy(dets, np.arange(len(dets), dtype=np.int64), n_words)
        return cls(np.asarray(flat, dtype=np.uint64).reshape(len(dets), n_words))

    def __len__(self):
        return len(self.words)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return PackedKeys(self.words[i])
        return SlaterDeterminant(tuple(self.words[i].tolist()))

    def take(self, rows):
        """Those at ``rows`` (indices or a mask)."""
        return PackedKeys(self.words[rows])

    @property
    def flat(self):
        """The words of all of them, one determinant after another."""
        return np.ascontiguousarray(self.words).reshape(-1)

    def hashes(self):
        """``SlaterDeterminant.get_hash`` of each."""
        out = np.full(len(self.words), 0x9E3779B97F4A7C15, dtype=np.uint64)
        for column in self.words.T:
            c = column ^ (column >> np.uint64(30))
            c *= np.uint64(0xBF58476D1CE4E5B9)
            c ^= c >> np.uint64(27)
            c *= np.uint64(0x94D049BB133111EB)
            c ^= c >> np.uint64(31)
            out ^= c + np.uint64(0x9E3779B9) + (out << np.uint64(6)) + (out >> np.uint64(2))
        return out

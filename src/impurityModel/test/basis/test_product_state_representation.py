"""
Module with tests of functions in product_state_representation.py.
"""

from bitarray import bitarray

# Local
from impurityModel.ed import product_state_representation as psr


def test_tuple2str():
    # Number of spin-orbitals in the system
    n = 7
    # Indices of occupied spin-orbitals
    t = (2, 5)
    assert psr.tuple2str(t, n) == "0010010"


def test_tuple2bitarray():
    # Number of spin-orbitals in the system
    n = 7
    # Indices of occupied spin-orbitals
    t = (2, 5)
    assert bitarray("0010010") == psr.tuple2bitarray(t, n)


def test_tuple2bytes():
    # Number of spin-orbitals in the system
    n = 7
    # Indices of occupied spin-orbitals
    t = (2, 5)
    assert psr.tuple2bytes(t, n) == b"$"


def test_bytes2bitarray():
    # Number of spin-orbitals in the system
    n = 7
    # Bytes representation of a product state.
    bytestr = b"$"
    assert bitarray("0010010") == psr.bytes2bitarray(bytestr, n)

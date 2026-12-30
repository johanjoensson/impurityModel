"""A product state as a tuple of occupied orbitals, a string, a bit array or bytes, and the conversions the solver uses.

Two electrons in orbitals 2 and 5 of 7 are ``(2, 5)``, ``"0010010"``, ``bitarray("0010010")`` and ``b"$"``: orbital 0 is
the first character and the highest bit of the first byte. The state is ``c†_2 c†_5 |0>``, not ``c†_5 c†_2 |0>``. A
tuple or bytes object does not say how many orbitals there are, so the functions that read one take that number.
"""

from bitarray import bitarray


def tuple2str(t, n):
    """
    Returns string representation of product state.

    Parameters
    ----------
    t : tuple
        Product state.
    n : int
        Total number of spin-orbitals in the system.

    """
    s = ""
    for i in range(n):
        if i in t:
            s += "1"
        else:
            s += "0"
    return s


# Functions below are related to bitarray and bytes.


def bytes2bitarray(bytestr, n):
    """
    Returns bitarray representation of product state.

    Parameters
    ----------
    bytestr : bytes
        Represenation of a product state, in terms of a bytes object.
    n : int
        Total number of spin-orbitals in the system.

    """
    if not isinstance(bytestr, (bytes, bytearray)) and hasattr(bytestr, "to_bytearray"):
        bytestr = bytes(bytestr.to_bytearray())
    # Generate a empty bitarray
    bits = bitarray(endian="big")
    # Load this bitarray with the information stored in the byte string.
    bits.frombytes(bytestr)
    # Return the bitarray
    return bits[:n]


def tuple2bitarray(t, n):
    """
    Returns bitarray representation of product state.

    Parameters
    ----------
    t : tuple
        Representation of a product state, in terms of a tuple.
    n : int
        Total number of spin-orbitals in the system.

    """
    return bitarray(tuple2str(t, n), endian="big")


def tuple2bytes(t, n):
    """
    Returns bytes representation of product state.

    Parameters
    ----------
    t : tuple
        Representation of a product state, in terms of a tuple.
    n : int
        Total number of spin-orbitals in the system.

    """
    return tuple2bitarray(t, n).tobytes()

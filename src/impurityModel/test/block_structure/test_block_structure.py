import numpy as np

from impurityModel.ed.block_structure import (
    BlockStructure,
    build_block_structure,
    get_equivalent_blocks,
    get_equivalent_orbs,
)


def test_build_block_structure_matrix():
    mat = np.zeros((7, 7))
    b1 = np.array([[1.0, 0.5], [0.5, 2.0]])
    mat[0:2, 0:2] = b1
    # Identical
    mat[2:4, 2:4] = b1

    b3 = np.array([[3.0]])
    mat[4:5, 4:5] = b3

    # Negative identical (particle-hole without transpose)
    b4 = -b1
    mat[5:7, 5:7] = b4

    bs = build_block_structure(G=None, mat=mat)

    assert len(bs.blocks) == 4
    assert bs.blocks[0] == [0, 1]
    assert bs.blocks[1] == [2, 3]
    assert bs.blocks[2] == [4]
    assert bs.blocks[3] == [5, 6]

    assert bs.identical_blocks[0] == [0, 1]
    assert bs.inequivalent_blocks == [0, 2]


def test_get_equivalent_blocks():
    bs = BlockStructure(
        blocks=[[0, 1], [2, 3], [4]],
        identical_blocks=[[0, 1], [], [2]],
        transposed_blocks=[[], [], []],
        particle_hole_blocks=[[], [], []],
        particle_hole_transposed_blocks=[[], [], []],
        inequivalent_blocks=[0, 2],
    )

    eq_blocks = get_equivalent_blocks(bs)
    assert eq_blocks == [[0, 1], [2]]

    eq_orbs = get_equivalent_orbs(bs)
    assert eq_orbs == [[0, 1, 2, 3], [4]]


def test_build_block_structure_G():
    G = np.zeros((1, 7, 7), dtype=complex)
    b1 = np.array([[[1.0, 0.5], [0.5, 2.0]]])
    G[:, 0:2, 0:2] = b1
    # Identical
    G[:, 2:4, 2:4] = b1

    b3 = np.array([[[3.0]]])
    G[:, 4:5, 4:5] = b3

    # Particle-hole (minus and reverse freq, here shape is 1)
    b4 = -b1
    G[:, 5:7, 5:7] = b4

    bs = build_block_structure(G=G)
    assert len(bs.blocks) == 4
    assert bs.identical_blocks[0] == [0, 1]
    # Check that particle-hole blocks for block 0 include block 3
    assert 3 in bs.particle_hole_blocks[0] or 3 in bs.particle_hole_transposed_blocks[0]


def test_a_class_with_the_value_zero_keeps_its_representative():
    """Each class needs one block to be solved, also the one that is its own particle-hole image."""
    values = [0.6 + 0.3j, 0.6 + 0.3j, 0.0, 0.0, 0.0] * 2  # eg, t2g
    full = np.diag(values).astype(complex)
    bs = build_block_structure(None, mat=full)
    assert bs.inequivalent_blocks == [0, 2]
    assert {frozenset(g) for g in get_equivalent_blocks(bs)} == {
        frozenset({0, 1, 5, 6}),
        frozenset({2, 3, 4, 7, 8, 9}),
    }

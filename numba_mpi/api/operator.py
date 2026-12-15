"""operators supported by MPI"""

from enum import IntEnum

from mpi4py import MPI

_mpi_op_to_mpi4py = {
    # pylint: disable=protected-access
    MPI._addressof(MPI.MAX): MPI.MAX,
    MPI._addressof(MPI.MIN): MPI.MIN,
    MPI._addressof(MPI.SUM): MPI.SUM,
}


class Operator(IntEnum):
    """collection of operators that MPI supports"""

    # pylint: disable=protected-access
    MAX = MPI._addressof(MPI.MAX)
    MIN = MPI._addressof(MPI.MIN)
    SUM = MPI._addressof(MPI.SUM)


def op_create(function, commute=False):
    """
    Wrapper for MPI_Op_create. Create a user-defined reduction operator.

    Args:
        function (callable): User-defined function.
        commute (boolean): Whether the operation is commutative.

    Returns:
        int: Memory address of the MPI operation handle.
    """

    # pylint: disable=protected-access
    op_mpi4py = MPI.Op.Create(function, commute)
    op_mpi = MPI._addressof(op_mpi4py)
    _mpi_op_to_mpi4py[op_mpi] = op_mpi4py
    # pylint: enable=protected-access

    return op_mpi


def op_free(op):
    """Wrapper for MPI_Op_free. Frees the user-defined operation handle.

    Args:
        op (int): Memory address of the MPI operation handle.

    Returns:
        None
    """
    op_mpi4py = _mpi_op_to_mpi4py[op]
    op_mpi4py.Free()

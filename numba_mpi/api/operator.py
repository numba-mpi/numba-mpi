"""operators supported by MPI"""

from enum import IntEnum

from mpi4py import MPI

_mpi_op_to_mpi4py = {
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
    # pylint: enable=protected-access


def op_create(function, commute=False):
    op_mpi4py = MPI.Op.Create(function, commute)
    op_mpi = MPI._addressof(op_mpi4py)
    _mpi_op_to_mpi4py[op_mpi] = op_mpi4py

    return op_mpi


def op_free(op):
    op_mpi4py = _mpi_op_to_mpi4py[op]
    op_mpi4py.Free()

"""FILE CONTAINS MPI_ALLREDUCE() IMPLEMENTATIONS"""

import ctypes
from numbers import Number

import numpy as np
from mpi4py import MPI
from numba.core import types
from numba.extending import overload

from numba_mpi.api.custom_dtypes import _dtype_to_mpitype
from numba_mpi.api.operator import Operator, _mpi_op_to_mpi4py
from numba_mpi.common import (
    ZERO_SIZE_BYTE_ARRAY,
    _MPI_Comm_World_ptr,
    _MpiComm,
    _MpiDatatype,
    _MpiOp,
    libmpi,
)
from numba_mpi.utils import _mpi_addr, _mpi_dtype

_MPI_Allreduce = libmpi.MPI_Allreduce
_MPI_Allreduce.restype = ctypes.c_int
_MPI_Allreduce.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    _MpiDatatype,
    _MpiOp,
    _MpiComm,
]


def allreduce(
    sendobj, recvobj, operator=Operator.SUM
):  # pylint: disable=unused-argument
    """wrapper for MPI_Allreduce
    Note that complex datatypes and user-defined functions are not properly supported.
    Returns integer status code (0 == MPI_SUCCESS)
    """
    if isinstance(sendobj, Number):
        print("number")
        # reduce a single number
        sendobj = np.array([sendobj])
        status = _MPI_Allreduce(
            sendobj.ctypes.data,
            recvobj.ctypes.data,
            sendobj.size,
            _mpi_dtype(sendobj),
            _mpi_addr(operator),
            _mpi_addr(_MPI_Comm_World_ptr),
        )

    elif isinstance(sendobj, np.ndarray):
        if sendobj.dtype.isbuiltin:
            # reduce an array
            sendobj = np.ascontiguousarray(sendobj)
            status = _MPI_Allreduce(
                sendobj.ctypes.data,
                recvobj.ctypes.data,
                sendobj.size,
                _mpi_dtype(sendobj),
                _mpi_addr(operator),
                _mpi_addr(_MPI_Comm_World_ptr),
            )
            return status

        try:
            MPI.COMM_WORLD.Allreduce(
                [sendobj, sendobj.size, _dtype_to_mpitype(sendobj.dtype)],
                [recvobj, recvobj.size, _dtype_to_mpitype(recvobj.dtype)],
                _mpi_op_to_mpi4py[operator],
            )
            status = MPI.SUCCESS
        except MPI.Exception as exception:
            return exception.error_code

    else:
        raise TypeError(f"Unsupported type {sendobj.__class__.__name__}")

    return status


@overload(allreduce)
def ol_allreduce(
    sendobj, recvobj, operator=Operator.SUM
):  # pylint: disable=unused-argument
    """wrapper for MPI_Allreduce
    Note that complex datatypes and user-defined functions are not properly supported.
    Returns integer status code (0 == MPI_SUCCESS)
    """
    if isinstance(sendobj, types.Number):
        # reduce a single number

        def impl(sendobj, recvobj, operator=Operator.SUM):
            sendobj = np.array([sendobj])

            status = _MPI_Allreduce(
                sendobj.ctypes.data,
                recvobj.ctypes.data,
                sendobj.size,
                _mpi_dtype(sendobj),
                _mpi_addr(operator),
                _mpi_addr(_MPI_Comm_World_ptr),
            )

            # The following no-op prevents numba from too aggressive optimizations
            # This looks like a bug in numba (tested for version 0.55)
            sendobj[0]  # pylint: disable=pointless-statement

            return status

    elif isinstance(sendobj, types.Array):
        # reduce an array

        def impl(sendobj, recvobj, operator=Operator.SUM):
            sendobj = np.ascontiguousarray(sendobj)

            datasize = sendobj.size

            dtype = _mpi_dtype(sendobj)

            if dtype == _mpi_dtype(ZERO_SIZE_BYTE_ARRAY):
                datasize = sendobj.nbytes

            status = _MPI_Allreduce(
                sendobj.ctypes.data,
                recvobj.ctypes.data,
                datasize,
                dtype,
                _mpi_addr(operator),
                _mpi_addr(_MPI_Comm_World_ptr),
            )

            return status

    else:
        raise TypeError(f"Unsupported type {sendobj.__class__.__name__}")

    return impl

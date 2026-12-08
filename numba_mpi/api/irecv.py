# pylint: disable=duplicate-code

"""MPI_Irecv() implementation"""

import ctypes

import numba
import numpy as np
from mpi4py import MPI
from mpi4py.MPI import ANY_SOURCE, ANY_TAG

from numba_mpi.api.custom_dtypes import _dtype_to_mpitype
from numba_mpi.api.requests import _allocate_numpy_array_of_request_handles
from numba_mpi.common import (
    ZERO_SIZE_BYTE_ARRAY,
    RequestType,
    _MPI_Comm_World_ptr,
    libmpi,
    send_recv_async_args,
)
from numba_mpi.utils import _cast_mpi4py_req_to_reqtype, _mpi_addr, _mpi_dtype

_MPI_Irecv = libmpi.MPI_Irecv
_MPI_Irecv.restype = ctypes.c_int
_MPI_Irecv.argtypes = send_recv_async_args


def __irecv(data, source=ANY_SOURCE, tag=ANY_TAG):
    assert data.flags.c_contiguous  # TODO #60

    datasize = data.size

    dtype = _mpi_dtype(data)

    if dtype == _mpi_dtype(ZERO_SIZE_BYTE_ARRAY):
        datasize = data.nbytes

    request_buffer = _allocate_numpy_array_of_request_handles()

    status = _MPI_Irecv(
        data.ctypes.data,
        datasize,
        dtype,
        source,
        tag,
        _mpi_addr(_MPI_Comm_World_ptr),
        request_buffer.ctypes.data,
    )

    return status, request_buffer


def irecv(data, source=ANY_SOURCE, tag=ANY_TAG):
    """Wrapper for MPI_Irecv (only handles contiguous arrays, at least for now).
    The default value for `source` is set to `ANY_SOURCE`; `tag` to `ANY_TAG` as in mpi4py.
    Both built-in MPI datatypes, as well as custom datatypes defined in
    user code are supported; transfers of custom-type data are done
    byte-by-byte in JIT-compiled code, without datatype consistency checks,
    while in pure-Python calling scopes, the mpi4py's `Irecv()` function is
    called in order to perform type checks.

    Returns integer status code (`0` indicates `MPI_SUCCESS`) and c-style pointer to valid
    MPI_Request handle that may be used with appropriate wait and test functions.
    """
    if data.dtype.isbuiltin:
        return __irecv(data, source, tag)

    try:
        request_buffer = _allocate_numpy_array_of_request_handles()

        request = MPI.COMM_WORLD.Irecv(
            [data, data.size, _dtype_to_mpitype(data.dtype)],
            source,
            tag,
        )

        request_buffer[0] = _cast_mpi4py_req_to_reqtype(request)
        return MPI.SUCCESS, request_buffer
    except MPI.Exception as exception:
        return exception.error_code


@numba.extending.overload(irecv)
def irecv_numba(data, source=ANY_SOURCE, tag=ANY_TAG):
    return __irecv

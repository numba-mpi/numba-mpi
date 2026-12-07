# pylint: disable=missing-function-docstring,missing-class-docstring,missing-module-docstring
import pytest
from mpi4py.util import dtlib

from numba_mpi.common import _MPI4PY_DTYPES


@pytest.mark.parametrize("np_dtype, mpi_dtype", _MPI4PY_DTYPES.items())
def test_mpi4py_dtypes(np_dtype, mpi_dtype):
    assert dtlib.to_numpy_dtype(mpi_dtype) == np_dtype

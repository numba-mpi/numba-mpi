"""
.. include::../README.md
"""

from importlib.metadata import PackageNotFoundError, version

from .api import custom_dtypes
from .api.allreduce import allreduce
from .api.barrier import barrier
from .api.bcast import bcast
from .api.custom_dtypes import (
    type_commit,
    type_create_resized,
    type_create_struct,
    type_free,
)
from .api.error_class import error_class
from .api.initialized import initialized
from .api.irecv import irecv
from .api.isend import isend
from .api.operator import Operator
from .api.query_thread import query_thread
from .api.rank import rank
from .api.recv import recv
from .api.reduce import reduce
from .api.requests import test, testall, testany, wait, waitall, waitany
from .api.scatter_gather import allgather, gather, scatter
from .api.send import send
from .api.sendrecv import sendrecv
from .api.size import size
from .api.wtime import wtime
from .common import REQUEST_NULL, UNDEFINED, RequestType

SUCCESS = 0

# explicit listing of the public API (in the same order as the imports above)
# so that pdoc documents its elements in the top-level TOC (issue #239)
__all__ = [
    "allreduce",
    "barrier",
    "bcast",
    "type_commit",
    "type_create_resized",
    "type_create_struct",
    "type_free",
    "error_class",
    "initialized",
    "irecv",
    "isend",
    "Operator",
    "query_thread",
    "rank",
    "recv",
    "reduce",
    "test",
    "testall",
    "testany",
    "wait",
    "waitall",
    "waitany",
    "allgather",
    "gather",
    "scatter",
    "send",
    "sendrecv",
    "size",
    "wtime",
    "REQUEST_NULL",
    "UNDEFINED",
    "RequestType",
    "SUCCESS",
]

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # package is not installed
    pass

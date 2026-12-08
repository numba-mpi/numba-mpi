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

# expose every public API element in the pdoc top-level TOC (issue #239),
# generated dynamically so the list cannot go stale as the API evolves;
# the only module-level imports that are not public API are excluded
__all__ = tuple(
    name
    for name in globals()
    if not name.startswith("_") and name not in ("custom_dtypes", "PackageNotFoundError", "version")
)

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # package is not installed
    pass

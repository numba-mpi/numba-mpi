# pylint: disable=missing-function-docstring,missing-class-docstring,missing-module-docstring
import numba
import numpy as np
import pytest
from mpi4py import MPI

import numba_mpi


@numba.njit()
def jit_send(data, dest, tag):
    return numba_mpi.send(data, dest, tag)


@numba.njit()
def jit_recv(data, source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG):
    return numba_mpi.recv(data, source, tag)


@numba.njit()
def jit_isend(data, dest, tag):
    return numba_mpi.isend(data, dest, tag)


@numba.njit()
def jit_irecv(data, source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG):
    return numba_mpi.irecv(data, source, tag)


@numba.njit
def jit_waitall(requests):
    return numba_mpi.waitall(requests)


@numba.njit()
def jit_allreduce(sendobj, recvobj, operator):
    """helper function to produce a jitted version of `allreduce`"""
    return numba_mpi.allreduce(sendobj, recvobj, operator)


# pylint: disable=too-many-arguments,too-many-positional-arguments
@numba.njit()
def jit_sendrecv(
    senddata, dest, recvdata, source=MPI.ANY_SOURCE, sendtag=0, recvtag=MPI.ANY_TAG
):
    return numba_mpi.sendrecv(senddata, dest, recvdata, source, sendtag, recvtag)


@pytest.mark.parametrize(
    "snd, rcv",
    (
        pytest.param(numba_mpi.send, numba_mpi.recv, id="numba disabled"),
        pytest.param(jit_send, jit_recv, id="numba enabled"),
    ),
)
@pytest.mark.parametrize(
    "align",
    (
        True,
        False,
    ),
)
@pytest.mark.parametrize("resize", (True, False))
def test_custom_dtypes(snd, rcv, align, resize):
    particle_dtype = np.dtype(
        [
            ("id", np.intc),
            ("x", np.float64),
            ("y", np.float64, (3)),
            ("z", np.float64),
            ("mass", np.float64),
        ],
        align=align,
    )

    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    world_rank = comm.Get_rank()

    particle_type = numba_mpi.type_create_struct(particle_dtype)

    if resize:
        particle_type = numba_mpi.type_create_resized(
            oldtype=particle_type, lb=0, extent=particle_dtype.itemsize
        )

    try:
        numba_mpi.type_commit(particle_type)
    except ValueError:
        if not resize and not align:
            return
        raise

    numba_mpi.type_commit(particle_type)

    particle = (95, 1.5, [3.4, 1.0, 2.5], -9.2, 10.3)
    p_send = np.array([particle, particle], dtype=particle_dtype)

    if world_rank == 0:
        for i in range(1, world_size):
            snd(p_send, i, 0)
    else:
        p_recv = np.zeros(2, dtype=particle_dtype)
        rcv(p_recv, 0, 0)
        np.testing.assert_equal(p_recv, p_send)

    numba_mpi.type_free(particle_type)


@pytest.mark.parametrize(
    "snd, rcv",
    (
        pytest.param(numba_mpi.send, numba_mpi.recv, id="numba disabled"),
        pytest.param(jit_send, jit_recv, id="numba enabled"),
    ),
)
@pytest.mark.parametrize("align", (True, False))
def test_every_type_in_dtypes(snd, rcv, align):
    test_data = (
        ("uint8", np.uint8, 201),
        ("uint16", np.uint16, 40_001),
        ("uint32", np.uint32, 3_000_000_001),
        ("uint64", np.uint64, (1 << 63) + 12_345),
        ("int16", np.int16, -20_001),
        ("int32", np.int32, -123_456_789),
        ("int64", np.int64, -(1 << 50) - 7),
        ("float32", np.float32, np.float32(-1.45e-20)),
        ("float64", np.float64, 1.123456789012345e-200),
        ("complex64", np.complex64, np.complex64(-1.25e-10 + 5.75e10j)),
        ("complex128", np.complex128, -2.718281828459045e150 - 1.5e-150j),
    )

    every_dtype = np.dtype([(name, dt) for name, dt, _ in test_data], align=align)

    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    world_rank = comm.Get_rank()

    every_type = numba_mpi.type_create_struct(every_dtype)

    every_type = numba_mpi.type_create_resized(
        oldtype=every_type, lb=0, extent=every_dtype.itemsize
    )

    numba_mpi.type_commit(every_type)

    e_send = np.array([tuple(val for _, _, val in test_data)], dtype=every_dtype)

    if world_rank == 0:
        for i in range(1, world_size):
            snd(e_send, i, 0)
    else:
        e_recv = np.zeros_like(e_send)
        rcv(e_recv, 0, 0)
        np.testing.assert_equal(e_send, e_recv)

    numba_mpi.type_free(every_type)


@pytest.mark.parametrize(
    "snd, rcv",
    (
        pytest.param(numba_mpi.send, numba_mpi.recv, id="numba disabled"),
        pytest.param(jit_send, jit_recv, id="numba enabled"),
    ),
)
@pytest.mark.parametrize("align", (True, False))
def test_multiple_custom_dtypes(snd, rcv, align):

    dtypes = {
        "a": np.dtype(
            [("a1", np.intc), ("a2", np.float64), ("a3", np.complex64)], align=align
        ),
        "b": np.dtype(
            [
                ("b1", np.float64),
                ("b2", np.double),
                ("b3", np.int64),
            ],
            align=align,
        ),
        "c": np.dtype([("c1", np.intc), ("c2", np.intc), ("c3", np.intc)], align=align),
    }
    world_size = MPI.COMM_WORLD.Get_size()
    world_rank = MPI.COMM_WORLD.Get_rank()

    a_type = numba_mpi.type_create_struct(dtypes["a"])
    b_type = numba_mpi.type_create_struct(dtypes["b"])
    c_type = numba_mpi.type_create_struct(dtypes["c"])

    c_type = numba_mpi.type_create_resized(
        oldtype=c_type, lb=0, extent=dtypes["c"].itemsize
    )
    a_type = numba_mpi.type_create_resized(
        oldtype=a_type, lb=0, extent=dtypes["a"].itemsize
    )
    b_type = numba_mpi.type_create_resized(
        oldtype=b_type, lb=0, extent=dtypes["b"].itemsize
    )

    numba_mpi.type_commit(a_type)
    numba_mpi.type_commit(b_type)
    numba_mpi.type_commit(c_type)

    a = (100, 53.4e-4, 567 + 890j)
    b = (999.999, -123.321e-4, 2026)
    c = (123, 456, 789)

    send = {
        "a": np.array([a], dtype=dtypes["a"]),
        "b": np.array([b, b], dtype=dtypes["b"]),
        "c": np.array([c, c, c], dtype=dtypes["c"]),
    }

    if world_rank == 0:
        for i in range(1, world_size):
            snd(send["b"], i, 12)
            snd(send["c"], i, 13)
            snd(send["a"], i, 11)
    else:
        recv = {
            "a": np.zeros(1, dtype=dtypes["a"]),
            "b": np.zeros(2, dtype=dtypes["b"]),
            "c": np.zeros(3, dtype=dtypes["c"]),
        }

        rcv(recv["a"], 0, 11)
        rcv(recv["c"], 0, 13)
        rcv(recv["b"], 0, 12)

        np.testing.assert_equal(send["a"], recv["a"])
        np.testing.assert_equal(send["b"], recv["b"])
        np.testing.assert_equal(send["c"], recv["c"])

    numba_mpi.type_free(a_type)
    numba_mpi.type_free(b_type)
    numba_mpi.type_free(c_type)


@pytest.mark.parametrize(
    "sr",
    (
        pytest.param(numba_mpi.sendrecv, id="numba disabled"),
        pytest.param(jit_sendrecv, id="numba enabled"),
    ),
)
@pytest.mark.parametrize(
    "align",
    (
        True,
        False,
    ),
)
@pytest.mark.parametrize("resize", argvalues=(True, False))
def test_sendrecv(sr, align, resize):
    particle_dtype = np.dtype(
        [
            ("id", np.intc),
            ("xyz", np.float64, (3,)),
            ("mass", np.float64),
        ],
        align=align,
    )

    world_rank = MPI.COMM_WORLD.Get_rank()

    particle_type = numba_mpi.type_create_struct(particle_dtype)

    if resize:
        particle_type = numba_mpi.type_create_resized(
            oldtype=particle_type, lb=0, extent=particle_dtype.itemsize
        )

    try:
        numba_mpi.type_commit(particle_type)
    except ValueError:
        if not resize and not align:
            return
        raise

    p1 = (120, [-45.3, 1.2, 0.05], 999.98)
    p1_send = np.array([p1, p1, p1], dtype=particle_dtype)
    p2 = (444, [0.0, -1.0, 22.3], 0.00002)
    p2_send = np.array([p2, p2], dtype=particle_dtype)

    if world_rank == 0:
        p_recv = np.zeros(2, dtype=particle_dtype)

        sr(p1_send, 1, p_recv, 1, 11, 22)

        np.testing.assert_equal(p_recv, p2_send)
    elif world_rank == 1:
        p_recv = np.zeros(3, dtype=particle_dtype)

        sr(p2_send, 0, p_recv, 0, 22, 11)

        np.testing.assert_equal(p_recv, p1_send)

    numba_mpi.type_free(particle_type)


@pytest.mark.parametrize(
    "isnd, ircv, wa",
    (
        pytest.param(
            numba_mpi.isend, numba_mpi.irecv, numba_mpi.waitall, id="numba disabled"
        ),
        pytest.param(jit_isend, jit_irecv, jit_waitall, id="numba enabled"),
    ),
)
def test_isend_irecv_custom_dtypes(isnd, ircv, wa):
    some_dtype = np.dtype(
        [
            ("id", np.intc),
            ("xyz", np.float64, (3,)),
            ("id2", np.int64),
        ],
        align=True,
    )

    rank = numba_mpi.rank()
    size = numba_mpi.size()
    snd_rank = (rank + 1) % size
    rcv_rank = (rank - 1 + size) % size

    some_type = numba_mpi.type_create_struct(some_dtype)

    numba_mpi.type_commit(some_type)

    reqs = np.full((2,), numba_mpi.REQUEST_NULL, dtype=numba_mpi.RequestType)

    xyz_fixed = (0.1, -1.5e-2, 2.98e4)

    p_send = np.array([(rank, xyz_fixed, snd_rank)], dtype=some_dtype)

    status, reqs[0:1] = isnd(p_send, snd_rank, rank)

    assert status == numba_mpi.SUCCESS

    p_recv = np.zeros_like(p_send)

    status, reqs[1:2] = ircv(p_recv, rcv_rank, rcv_rank)

    assert status == numba_mpi.SUCCESS

    wa(reqs)

    desired = np.array(
        [(rcv_rank, xyz_fixed, rank)],
        dtype=some_dtype,
    )

    np.testing.assert_equal(p_recv, desired)

    numba_mpi.type_free(some_type)


@pytest.mark.parametrize(
    "allr",
    (
        pytest.param(numba_mpi.allreduce, id="numba disabled"),
        pytest.param(jit_allreduce, id="numba enabled"),
    ),
)
def test_allreduce_custom_dtypes(allr):

    custom_dtype = np.dtype(
        [
            ("a", np.int64),
            ("b", np.float64),
            ("c", np.float64),
        ],
        align=True,
    )

    a = (100, 11.125, 22.25)

    custom_type = numba_mpi.type_create_struct(custom_dtype)

    send_a = np.array([a], dtype=custom_dtype)
    recv_a = np.zeros_like(send_a)

    exp_a = np.array([tuple(a_ * numba_mpi.size() for a_ in a)], dtype=custom_dtype)

    numba_mpi.type_commit(custom_type)

    def custom_sum_func(invec, inoutvec, datatype):  # pylint: disable=unused-argument
        a = np.frombuffer(invec, dtype=custom_dtype)
        b = np.frombuffer(inoutvec, dtype=custom_dtype)

        b["a"] += a["a"]
        b["b"] += a["b"]
        b["c"] += a["c"]

    custom_sum_op = numba_mpi.op_create(custom_sum_func)

    allr(send_a, recv_a, custom_sum_op)

    np.testing.assert_equal(recv_a, exp_a)

    numba_mpi.type_free(custom_type)
    numba_mpi.op_free(custom_sum_op)

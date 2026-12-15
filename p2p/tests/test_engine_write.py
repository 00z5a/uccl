#!/usr/bin/env python3
"""
Local unit-test for UCCL P2P Engine — server writes data with RDMA-WRITE
using the new one-sided metadata handshake.
"""

from __future__ import annotations
import sys, os, time, multiprocessing, threading
from typing import Tuple

# You must first import torch before importing uccl for AMD GPUs
import torch

try:
    from uccl import p2p
except ImportError as e:
    sys.stderr.write(f"Failed to import p2p: {e}\n")
    raise


def parse_endpoint_meta(meta: bytes) -> Tuple[str, int, str]:
    """Return (ip, port, remote_gpu_bdf)."""
    return p2p.Endpoint.parse_metadata(meta)


def test_local():
    print("Running RDMA-WRITE local test")
    meta_parent, meta_child = multiprocessing.Pipe()
    fifo_parent, fifo_child = multiprocessing.Pipe()

    def server_proc(ep_meta_q, fifo_meta_q):
        ep_meta = ep_meta_q.recv()
        ip, port, r_gpu = parse_endpoint_meta(ep_meta)

        ep = p2p.Endpoint(local_gpu_idx=0)
        ok, conn_id = ep.connect(ip, r_gpu, remote_port=port)
        assert ok, "connect failed"
        print(f"[Server] connected (conn_id={conn_id})")

        tensor = torch.ones(1024, dtype=torch.float32, device="cuda:0")
        ok, mr_id = ep.reg(tensor.data_ptr(), tensor.numel() * 4)
        assert ok

        fifo_meta = fifo_meta_q.recv()
        assert isinstance(fifo_meta, (bytes, bytearray)) and len(fifo_meta) == 64

        ok = ep.write(conn_id, mr_id, tensor.data_ptr(), tensor.numel() * 4, fifo_meta)
        assert ok, "write failed"

        torch.cuda.synchronize()
        print("tensor[:8]:", tensor[:8])
        assert torch.allclose(tensor, torch.ones_like(tensor))
        print("✓ Server write data correctly")

    def client_proc(ep_meta_q, fifo_meta_q):
        ep = p2p.Endpoint(local_gpu_idx=0)
        ep_meta_q.send(bytes(ep.get_metadata()))

        ok, r_ip, r_gpu, conn_id = ep.accept()
        assert ok, "accept failed"
        print(f"[Client] accepted (conn_id={conn_id})")

        tensor = torch.ones(1024, dtype=torch.float32, device="cuda:0")

        print("data pointer hex", hex(tensor.data_ptr()))
        torch.cuda.synchronize()
        ok, mr_id = ep.reg(tensor.data_ptr(), tensor.numel() * 4)
        assert ok
        time.sleep(0.1)
        print("advertise data pointer hex", hex(tensor.data_ptr()))
        ok, fifo_blob = ep.advertise(mr_id, tensor.data_ptr(), tensor.numel() * 4)
        assert isinstance(fifo_blob, (bytes, bytearray)) and len(fifo_blob) == 64
        print("Buffer exposed for RDMA WRITE")

        fifo_meta_q.send(bytes(fifo_blob))
        time.sleep(1)

    srv = multiprocessing.Process(target=server_proc, args=(meta_parent, fifo_parent))
    cli = multiprocessing.Process(target=client_proc, args=(meta_child, fifo_child))
    srv.start()
    time.sleep(1)
    cli.start()
    srv.join()
    cli.join()
    assert srv.exitcode == 0, f"server process failed: {srv.exitcode}"
    assert cli.exitcode == 0, f"client process failed: {cli.exitcode}"
    print("Local RDMA-WRITE test passed\n")


def connect_pair(client, server):
    """Return the conn_ids of client.connect() and of server.accept()."""
    ip, port, gpu = parse_endpoint_meta(bytes(server.get_metadata()))
    accepted = []
    thread = threading.Thread(target=lambda: accepted.append(server.accept()))
    thread.start()
    ok, conn_id = client.connect(ip, gpu, remote_port=port)
    thread.join(30)
    assert ok and accepted and accepted[0][0], "connect/accept failed"
    return conn_id, accepted[0][3]


def write_on_accepted_conns():
    """mid has one outgoing and one accepted connection; sink only accepts."""
    sink, mid, source = (p2p.Endpoint(local_gpu_idx=0) for _ in range(3))
    _, sink_accepted = connect_pair(mid, sink)
    _, mid_accepted = connect_pair(source, mid)

    tensor = torch.ones(1024, dtype=torch.float32, device="cuda:0")
    torch.cuda.synchronize()
    ptr, size = tensor.data_ptr(), tensor.numel() * 4
    mr = {}
    for ep in (sink, mid, source):
        ok, mr[ep] = ep.reg(ptr, size)
        assert ok
    ok, meta = source.advertise(mr[source], ptr, size)
    assert ok

    # An accepted connection is receive-only. It must not borrow the QPs of
    # mid's outgoing connection, and having none must not raise either.
    assert not mid.write(mid_accepted, mr[mid], ptr, size, meta)
    assert not sink.write(sink_accepted, mr[sink], ptr, size, meta)
    print("✓ Writes on accepted connections are refused")


def test_accepted_conn_is_receive_only():
    proc = multiprocessing.Process(target=write_on_accepted_conns)
    proc.start()
    proc.join(120)
    if proc.is_alive():
        proc.kill()
        proc.join()
    assert proc.exitcode == 0, f"accepted-connection check failed: {proc.exitcode}"


if __name__ == "__main__":
    try:
        test_local()
        test_accepted_conn_is_receive_only()
    except KeyboardInterrupt:
        print("\nInterrupted, terminating…")
        sys.exit(1)

#!/usr/bin/env python3
"""Mock pools / gateway for OpalRig end-to-end tests.

    python3 tests/mock_pools.py <hns|ergo|quantus|pearl> --port N [--shares 3] [--timeout 120]

Serves jobs, independently re-validates every submitted share where the
hash can be computed with the Python standard library (HNS, Ergo), checks
message structure for the others (Quantus, Pearl), rotates jobs, and exits 0
once `--shares` valid shares were received and no invalid share was seen.
"""
import argparse
import base64
import hashlib
import json
import os
import socket
import struct
import sys
import threading
import time


def b2b(data, n=32):
    return hashlib.blake2b(data, digest_size=n).digest()


class Session:
    def __init__(self, conn, args):
        self.conn, self.args = conn, args
        self.buf = b""
        self.lock = threading.Lock()
        self.valid = 0
        self.invalid = 0

    def send(self, obj):
        with self.lock:
            self.conn.sendall((json.dumps(obj) + "\n").encode())

    def lines(self):
        while True:
            while b"\n" not in self.buf:
                chunk = self.conn.recv(1 << 20)
                if not chunk:
                    return
                self.buf += chunk
            line, self.buf = self.buf.split(b"\n", 1)
            if line.strip():
                yield json.loads(line)

    def result(self, req, ok, why=""):
        if ok:
            self.valid += 1
            print(f"[mock] share #{self.valid} valid", flush=True)
            self.send({"id": req["id"], "result": True, "error": None})
        else:
            self.invalid += 1
            print(f"[mock] INVALID share: {why}", flush=True)
            self.send({"id": req["id"], "result": None, "error": [23, why, None]})

    def done(self):
        return self.valid >= self.args.shares or self.invalid > 0


# ------------------------------------------------------------------- HNS
class Hns(Session):
    DIFF = 0.0002

    def run(self):
        self.en1 = os.urandom(4)
        self.jobs = {}
        for req in self.lines():
            m = req.get("method")
            if m == "mining.subscribe":
                self.send({"id": req["id"], "result": [[["mining.notify", "1"]], self.en1.hex(), 4], "error": None})
            elif m == "mining.authorize":
                self.send({"id": req["id"], "result": True, "error": None})
                self.send({"id": None, "method": "mining.set_difficulty", "params": [self.DIFF]})
                self.notify()
            elif m == "mining.submit":
                ok, why = self.check(req["params"])
                self.result(req, ok, why)
                if self.valid % 2 == 0:
                    self.notify()
            if self.done():
                return

    def notify(self):
        j = {k: os.urandom(32) for k in ("prev", "merkle", "witness", "tree")}
        j["reserved"] = bytes(32)
        j["version"], j["bits"], j["time"] = 0, 0x1C00FFFF, int(time.time())
        jid = os.urandom(4).hex()
        self.jobs[jid] = j
        self.send({"id": None, "method": "mining.notify",
                   "params": [jid, j["prev"].hex(), j["merkle"].hex(), j["witness"].hex(), j["tree"].hex(),
                              j["reserved"].hex(), "%08x" % j["version"], "%08x" % j["bits"], "%08x" % j["time"], True]})

    def check(self, p):
        _, jid, en2, ntime, nonce, mask = p
        j = self.jobs.get(jid)
        if not j:
            return False, "unknown job"
        mask = bytes.fromhex(mask)
        en = (self.en1 + bytes.fromhex(en2)).ljust(24, b"\0")[:24]
        sub = en + j["reserved"] + j["witness"] + j["merkle"] + struct.pack("<II", j["version"], j["bits"])
        commit = b2b(b2b(sub) + b2b(j["prev"] + mask))
        pad = bytes(j["prev"][i % 32] ^ j["tree"][i % 32] for i in range(32))
        head = struct.pack("<IQ", int(nonce, 16), int(ntime, 16)) + pad[:20] + j["prev"] + j["tree"] + commit
        left = b2b(head, 64)
        right = hashlib.sha3_256(head + pad[:8]).digest()
        h = bytes(a ^ b for a, b in zip(b2b(left + pad + right), mask))
        target = (0xFFFF << 208) // 1 * 10000 // int(self.DIFF * 10000)
        val = int.from_bytes(h, "big")
        return (val <= target, f"hash {h.hex()} above target")


# ------------------------------------------------------------------ ERGO
M = b"".join(struct.pack(">Q", i) for i in range(1024))


def ergo_elem(j, h):
    return int.from_bytes(b2b(struct.pack(">II", j, h) + M)[1:], "big")


def ergo_hit(msg, nonce, h, n):
    i = int.from_bytes(b2b(msg + nonce)[24:32], "big") % n
    seed = ergo_elem(i, h).to_bytes(31, "big") + msg + nonce
    H = b2b(seed)
    ext = H + H[:3]
    f = sum(ergo_elem(int.from_bytes(ext[k:k + 4], "big") % n, h) for k in range(32))
    return int.from_bytes(b2b(f.to_bytes(32, "big")), "big")


class Ergo(Session):
    N = 1 << 14
    B = (1 << 256) // 2000

    def run(self):
        self.en1 = os.urandom(2)
        self.jobs = {}
        for req in self.lines():
            m = req.get("method")
            if m == "mining.subscribe":
                self.send({"id": req["id"], "result": [None, self.en1.hex(), 6], "error": None})
            elif m == "mining.authorize":
                self.send({"id": req["id"], "result": True, "error": None})
                self.send({"id": None, "method": "mining.set_difficulty", "params": [1]})
                self.notify()
            elif m == "mining.submit":
                ok, why = self.check(req["params"])
                self.result(req, ok, why)
                if self.valid % 2 == 0:
                    self.notify()
            if self.done():
                return

    def notify(self):
        jid, msg, h = os.urandom(3).hex(), os.urandom(32), 1_000_000 + len(self.jobs)
        self.jobs[jid] = (msg, h)
        self.send({"id": None, "method": "mining.notify",
                   "params": [jid, h, msg.hex(), "", "", 2, str(self.B), "", True]})

    def check(self, p):
        _, jid, en2, _, nonce = p
        if jid not in self.jobs:
            return False, "unknown job"
        nonce = bytes.fromhex(nonce)
        if len(nonce) != 8 or nonce[:2] != self.en1 or nonce[2:] != bytes.fromhex(en2):
            return False, "nonce is not extranonce1 || extranonce2"
        msg, h = self.jobs[jid]
        hit = ergo_hit(msg, nonce, h, self.N)
        return hit < self.B, f"hit {hit:x} >= b"


# --------------------------------------------------------------- QUANTUS
class Quantus(Session):
    DIFF = 3000

    def run(self):
        self.jobs = {}
        self.en = os.urandom(4)
        for req in self.lines():
            m = req.get("method")
            if m == "login":
                self.send({"jsonrpc": "2.0", "id": req["id"], "error": None,
                           "result": {"id": "sess1", "status": "OK", "job": self.job()}})
            elif m == "submit":
                p = req["params"]
                n = bytes.fromhex(p["nonce"])
                if p["job_id"] not in self.jobs:
                    self.result(req, False, "unknown job")
                elif len(n) != 64 or n[:4] != self.en or p["id"] != "sess1":
                    self.result(req, False, "bad nonce layout")
                else:  # Poseidon2 is not in the Python stdlib: structure only
                    self.result(req, True)
                    if self.valid % 2 == 0:
                        self.send({"jsonrpc": "2.0", "method": "job", "params": self.job()})
            elif m == "keepalived":
                self.send({"jsonrpc": "2.0", "id": req["id"], "result": {"status": "KEEPALIVED"}, "error": None})
            if self.done():
                return

    def job(self):
        jid = os.urandom(4).hex()
        self.jobs[jid] = True
        target = ((1 << 512) - 1) // self.DIFF
        return {"job_id": jid, "mining_hash": os.urandom(32).hex(), "target": "%0128x" % target,
                "difficulty": self.DIFF, "extranonce": self.en.hex()}


# ----------------------------------------------------------------- PEARL
class Pearl(Session):
    # bound = target * 128 * k; with k = 2048 about 1 in 150 tiles wins
    TARGET = (1 << 256) // (150 * 128 * 2048)

    def run(self):
        self.header = self.new_header()
        for req in self.lines():
            m, rid = req.get("method"), req.get("id")
            if req.get("jsonrpc") != "2.0":
                return self.result(req, False, "not JSON-RPC 2.0")
            if m == "getMiningInfo":
                if req.get("params") != {}:
                    self.send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "params must be {}"}})
                    continue
                self.send({"jsonrpc": "2.0", "id": rid, "result": {
                    "incomplete_header_bytes": base64.b64encode(self.header).decode(),
                    "target": self.TARGET, "cert_version": 3}})
            elif m == "submitPlainProof":
                ok, why = self.check(req["params"])
                if ok:
                    self.valid += 1
                    print(f"[mock] proof #{self.valid} well formed", flush=True)
                    self.send({"jsonrpc": "2.0", "id": rid, "result": "submitted"})
                    if self.valid % 2 == 0:
                        self.header = self.new_header()
                elif why == "stale job":
                    self.send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "stale job"}})
                else:
                    self.invalid += 1
                    print(f"[mock] INVALID proof: {why}", flush=True)
                    self.send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": why}})
            if self.done():
                return

    @staticmethod
    def new_header():
        return struct.pack("<I", 1) + os.urandom(64) + struct.pack("<II", int(time.time()), 0x1D00FFFF)

    def check(self, p):
        if set(p) != {"plain_proof", "mining_job"}:
            return False, f"unexpected params {sorted(p)}"
        job = p["mining_job"]
        if set(job) != {"incomplete_header_bytes", "target", "cert_version"}:
            return False, "bad mining_job keys"
        if not isinstance(job["target"], int) or job["target"] != self.TARGET or job["cert_version"] != 3:
            return False, "mining_job target/cert_version not echoed"
        if base64.b64decode(job["incomplete_header_bytes"]) != self.header:
            return False, "stale job"
        raw = base64.b64decode(p["plain_proof"])
        o = 0

        def u64():
            nonlocal o
            v = struct.unpack_from("<Q", raw, o)[0]
            o += 8
            return v

        m, n, k, r = u64(), u64(), u64(), u64()
        for name, rows_total, want in (("a", m, 2), ("bt", n, 64)):
            nl = u64()
            for _ in range(nl):
                if u64() != 1024:
                    return False, "leaf size"
                o += 1024
            idx = [u64() for _ in range(u64())]
            if len(idx) != nl or idx != sorted(set(idx)):
                return False, "leaf indices"
            if u64() != (rows_total * k + 1023) // 1024:
                return False, "total_leaves"
            o += 32
            ns = u64()
            o += 32 * ns
            rows = [u64() for _ in range(u64())]
            if len(rows) != want:
                return False, f"{name}: {len(rows)} tile indices"
        if o != len(raw) - 1 or raw[-1] != 0:
            return False, "trailing bytes / moe tag"
        return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["hns", "ergo", "quantus", "pearl"])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--shares", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=120)
    a = ap.parse_args()
    cls = {"hns": Hns, "ergo": Ergo, "quantus": Quantus, "pearl": Pearl}[a.kind]
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port))
    srv.listen(1)
    threading.Timer(a.timeout, lambda: (print("[mock] TIMEOUT", flush=True), os._exit(2))).start()
    conn, _ = srv.accept()
    s = cls(conn, a)
    try:
        s.run()
    except (ConnectionError, OSError) as e:
        print(f"[mock] connection error: {e}", flush=True)
    ok = s.valid >= a.shares and s.invalid == 0
    print(f"[mock] {a.kind}: {s.valid} valid, {s.invalid} invalid -> {'PASS' if ok else 'FAIL'}", flush=True)
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""List (and optionally extract) the contents of a PS3 .pkg without installing it.

Supports both finalized ("retail", AES-128-CTR with the public PS3 pkg key) and
debug (SHA-1 keystream) packages. Read-only on the pkg.

  python -I scripts/ps3_pkg.py list  some.pkg
  python -I scripts/ps3_pkg.py extract some.pkg out_dir
"""
from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

PS3_PKG_AES_KEY = bytes.fromhex("2E7B71D7C9C9A14EA3221F188828B8F8")


class Pkg:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.f = open(self.path, "rb")
        h = self.f.read(0x80)
        if h[:4] != b"\x7fPKG":
            raise ValueError("not a PS3 pkg")
        (self.revision, self.ptype, self.meta_off, self.meta_count, self.meta_size,
         self.item_count, self.total_size, self.data_off, self.data_size) = struct.unpack(
            ">HHIIIIQQQ", h[4:0x30])
        self.content_id = h[0x30:0x54].rstrip(b"\0").decode("ascii", "replace")
        self.digest = h[0x60:0x70]
        self.riv = h[0x70:0x80]
        self.finalized = bool(self.revision & 0x8000)
        if not self.finalized:
            d = self.digest
            key = bytearray(0x40)
            key[0x00:0x08] = d[0:8]
            key[0x08:0x10] = d[0:8]
            key[0x10:0x18] = d[8:16]
            key[0x18:0x20] = d[8:16]
            self._dbg_key = key

    def _keystream_debug(self, block_index: int, nblocks: int) -> bytes:
        out = bytearray()
        key = bytearray(self._dbg_key)
        for i in range(block_index, block_index + nblocks):
            key[0x38:0x40] = struct.pack(">Q", i)
            out += hashlib.sha1(bytes(key)).digest()[:16]
        return bytes(out)

    def read_data(self, offset: int, size: int) -> bytes:
        """Decrypted bytes at `offset` relative to the data area."""
        first = offset // 16
        skip = offset % 16
        nblocks = (skip + size + 15) // 16
        self.f.seek(self.data_off + first * 16)
        enc = self.f.read(nblocks * 16)
        if self.finalized:
            iv_int = (int.from_bytes(self.riv, "big") + first) % (1 << 128)
            dec = Cipher(algorithms.AES(PS3_PKG_AES_KEY), modes.CTR(iv_int.to_bytes(16, "big"))).decryptor()
            plain = dec.update(enc.ljust(nblocks * 16, b"\0"))
        else:
            ks = self._keystream_debug(first, nblocks)
            plain = bytes(a ^ b for a, b in zip(enc.ljust(nblocks * 16, b"\0"), ks))
        return plain[skip:skip + size]

    def items(self):
        table = self.read_data(0, self.item_count * 0x20)
        out = []
        for i in range(self.item_count):
            name_off, name_size, d_off, d_size, flags, _pad = struct.unpack(
                ">IIQQII", table[i * 0x20:(i + 1) * 0x20])
            name = self.read_data(name_off, name_size).decode("utf-8", "replace")
            out.append({"name": name, "offset": d_off, "size": d_size, "flags": flags,
                        "is_dir": (flags & 0xFF) == 0x04, "overwrite": bool(flags & 0x80000000),
                        "type": flags & 0xFF})
        return out

    def extract(self, out_dir: str | Path, only=None):
        out_dir = Path(out_dir)
        for it in self.items():
            if only and not only(it["name"]):
                continue
            dest = out_dir / it["name"]
            if it["is_dir"]:
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            remaining, pos = it["size"], it["offset"]
            with open(dest, "wb") as w:
                while remaining > 0:
                    n = min(remaining, 1 << 22)
                    # offsets of items are 16-byte aligned, chunk is a multiple of 16 except the tail
                    w.write(self.read_data(pos, n))
                    pos += n
                    remaining -= n
            print(f"extracted {it['name']} ({it['size']} bytes)", flush=True)


def main():
    cmd, path = sys.argv[1], sys.argv[2]
    p = Pkg(path)
    print(f"content_id={p.content_id} revision=0x{p.revision:04x} finalized={p.finalized} "
          f"type=0x{p.ptype:04x} items={p.item_count} data_size={p.data_size} total={p.total_size}")
    if cmd == "list":
        for it in p.items():
            kind = "DIR " if it["is_dir"] else "FILE"
            print(f"{kind} {it['size']:>12}  flags=0x{it['flags']:08x}  {it['name']}")
    elif cmd == "extract":
        p.extract(sys.argv[3])


if __name__ == "__main__":
    main()

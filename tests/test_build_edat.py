"""The .mid.edat header check of `rb3f build` (synthetic headers; no Onyx, no pkg)."""
from __future__ import annotations

from rb3f.build import check_edat_header, edat_content_id

FOLDER = "O732981635EVILWOMANELECTRIC"


def _header(magic=b"NPD\x00", version=2, licence=3, apptype=0, cid=None) -> bytes:
    cid = edat_content_id(FOLDER) if cid is None else cid
    h = magic + version.to_bytes(4, "big") + licence.to_bytes(4, "big") + apptype.to_bytes(4, "big")
    h += cid.encode("ascii").ljust(0x30, b"\x00")
    return h + bytes(0x40)          # digest / hashes area (not checked)


def test_good_header_passes():
    assert check_edat_header(_header(), FOLDER) == []


def test_licence_zero_and_empty_content_id_fail():
    bad = check_edat_header(_header(licence=0, cid=""), FOLDER)
    assert any("licence type 0" in b for b in bad)
    assert any("content ID" in b and "empty" in b for b in bad)


def test_wrong_folder_and_magic_fail():
    assert any("content ID" in b for b in check_edat_header(_header(), "OTHERFOLDER"))
    assert any("magic" in b for b in check_edat_header(_header(magic=b"XXXX"), FOLDER))
    assert check_edat_header(b"NPD\x00", FOLDER)          # truncated

import csv
import hashlib
import json

import pytest

from src.ingestion import fetch_sources as fs
from src.ingestion import register_manual as rm

MANIFEST = [
    {"id": "who", "name": "WHO", "tier": 2, "url": "https://who.int", "access": "crawl", "license_check": True},
    {"id": "ipc_nfi", "name": "IPC", "tier": 1, "url": "https://ipc.gov.in", "access": "pdf",
     "license_check": True, "license_reviewed": True},
]


@pytest.fixture
def env(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "who").mkdir(parents=True)
    monkeypatch.setattr(fs, "RAW", raw)
    manifest = tmp_path / "s.json"
    manifest.write_text(json.dumps(MANIFEST))
    return raw, manifest


def log_of(raw, sid):
    return json.loads((raw / sid / "_fetch_log.json").read_text())


def test_registers_documents_only_and_hashes(env):
    raw, manifest = env
    (raw / "who" / "fact.pdf").write_bytes(b"%PDF-1.4 hello")
    (raw / "who" / "_scratch.pdf").write_bytes(b"ignored: starts with underscore")
    (raw / "who" / "data.zip").write_bytes(b"ignored: not a document type")
    assert rm.main(["--manifest", str(manifest), "--source", "who"]) == 0

    entries = log_of(raw, "who")
    assert [e["file"] for e in entries] == ["fact.pdf"]
    e = entries[0]
    assert e["manual"] is True and e["url"] is None
    assert e["sha256"] == hashlib.sha256(b"%PDF-1.4 hello").hexdigest()
    rows = list(csv.DictReader((raw / "who" / "_manual.csv").open()))
    assert rows == [{"file": "fact.pdf", "url": "", "title": "", "date": ""}]


def test_xml_is_a_registered_document_type(env):
    # MedlinePlus ships as XML, so .xml must be registered (it used to be ignored)
    raw, manifest = env
    (raw / "who" / "topics.xml").write_bytes(b"<x/>")
    rm.main(["--manifest", str(manifest), "--source", "who"])
    assert [e["file"] for e in log_of(raw, "who")] == ["topics.xml"]


def test_filling_the_csv_updates_entries_and_is_idempotent(env):
    raw, manifest = env
    (raw / "who" / "fact.pdf").write_bytes(b"%PDF one")
    rm.main(["--manifest", str(manifest), "--source", "who"])

    (raw / "who" / "_manual.csv").write_text(
        "file,url,title\nfact.pdf,https://who.int/fact,Diabetes fact sheet\n")
    rm.main(["--manifest", str(manifest), "--source", "who"])
    rm.main(["--manifest", str(manifest), "--source", "who"])

    entries = log_of(raw, "who")
    assert len(entries) == 1
    assert entries[0]["url"] == "https://who.int/fact"
    assert entries[0]["title"] == "Diabetes fact sheet"


def test_new_file_added_later_is_picked_up(env):
    raw, manifest = env
    (raw / "who" / "a.pdf").write_bytes(b"a")
    rm.main(["--manifest", str(manifest)])
    (raw / "who" / "b.pdf").write_bytes(b"b")
    rm.main(["--manifest", str(manifest)])
    assert sorted(e["file"] for e in log_of(raw, "who")) == ["a.pdf", "b.pdf"]


def test_fetched_entries_are_left_alone(env):
    raw, manifest = env
    (raw / "who" / "got.pdf").write_bytes(b"from fetcher")
    original = [{"url": "https://who.int/got.pdf", "file": "got.pdf", "bytes": 12, "sha256": "abc",
                 "content_type": "application/pdf", "fetched_at": "2026-10-01T00:00:00+00:00"}]
    (raw / "who" / "_fetch_log.json").write_text(json.dumps(original))
    rm.main(["--manifest", str(manifest), "--source", "who"])
    assert log_of(raw, "who") == original


def test_stale_manual_entries_are_dropped(env):
    raw, manifest = env
    f = raw / "who" / "gone.pdf"
    f.write_bytes(b"x")
    rm.main(["--manifest", str(manifest), "--source", "who"])
    f.unlink()
    rm.main(["--manifest", str(manifest), "--source", "who"])
    assert log_of(raw, "who") == []


def test_warns_about_folder_that_is_not_a_manifest_id(env, capsys):
    raw, manifest = env
    (raw / "ipc").mkdir()
    (raw / "ipc" / "report.pdf").write_bytes(b"x")
    rm.main(["--manifest", str(manifest)])
    out = capsys.readouterr().out
    assert "data/raw/ipc/ is not a manifest id" in out
    assert "ipc_nfi" in out
    assert not (raw / "ipc" / "_fetch_log.json").exists()


def test_notes_when_license_not_reviewed(env, capsys):
    raw, manifest = env
    (raw / "who" / "a.pdf").write_bytes(b"a")
    rm.main(["--manifest", str(manifest), "--source", "who"])
    assert "license not marked reviewed" in capsys.readouterr().out


def test_missing_folder_is_reported_not_created(env, capsys):
    raw, manifest = env
    rm.main(["--manifest", str(manifest), "--source", "ipc_nfi"])
    assert "[ipc_nfi] no folder yet" in capsys.readouterr().out
    assert not (raw / "ipc_nfi").exists()


def test_reports_bulk_files_that_are_not_registered(env, capsys):
    raw, manifest = env
    (raw / "who" / "extra.zip").write_bytes(b"PK")
    (raw / "who" / "bundle.zip").write_bytes(b"PK")
    (raw / "who" / "_hidden.zip").write_bytes(b"PK")
    rm.main(["--manifest", str(manifest), "--source", "who"])
    out = capsys.readouterr().out
    assert "[who] 0 file(s) recorded" in out
    assert "bundle.zip, extra.zip" in out
    assert "_hidden.zip" not in out
    assert log_of(raw, "who") == []
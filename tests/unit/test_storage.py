from pathlib import Path

from vtt.storage import atomic_write_text, safe_stem, unique_path


def test_safe_stem_strips_unsafe_chars():
    assert safe_stem("my<file>?.mp3") == "my_file__"
    assert safe_stem("../../etc/passwd.mp3") == "passwd"
    assert safe_stem("ok file.wav") == "ok file"


def test_safe_stem_keeps_unicode():
    assert safe_stem("பேச்சு.mp3") == "பேச்சு"


def test_unique_path_appends_suffix(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("x")
    assert unique_path(p).name == "a_1.txt"


def test_atomic_write(tmp_path):
    target = tmp_path / "out" / "f.txt"
    atomic_write_text(target, "hello\n")
    assert target.read_text(encoding="utf-8") == "hello\n"
    assert not (target.parent / "f.txt.tmp").exists()

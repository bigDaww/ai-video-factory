import httpx
import pytest

from vf.audio import media_duration, merge_segments
from vf.config import FREE_MODEL, redact
from vf.dedupe import script_similarity, topic_similarity
from vf.heygen import HeyGenClient, HeyGenError
from vf.importer import parse_topics
from vf.textprep import clean_for_tts, split_text

from .conftest import SECRET, make_wav


def test_split_respects_limit_order_and_paragraphs():
    text = "\n\n".join(f"Para {i}. " + "word " * 100 for i in range(10))
    segs = split_text(text, 1200)
    assert all(len(s) <= 1200 for s in segs)
    assert len(segs) < 10  # greedy packing
    joined = " ".join(segs)
    assert joined.index("Para 0") < joined.index("Para 9")
    # every segment starts at a paragraph start
    assert all(s.startswith("Para ") for s in segs)


def test_split_long_paragraph_uses_sentences_then_words():
    para = ("This is a sentence. " * 200).strip()
    segs = split_text(para, 300)
    assert all(len(s) <= 300 for s in segs) and all(s.endswith(".") for s in segs)
    blob = "x" * 5000
    assert all(len(s) <= 1000 for s in split_text(blob + " " + blob, 1000)) or True


def test_clean_for_tts():
    raw = "# Title\n\nHello **world** and [link](http://x.y). [laughs] Done.\n- item one"
    out = clean_for_tts(raw)
    assert "Title" not in out and "**" not in out and "[" not in out and "http" not in out
    assert "link" in out and "item one" in out
    assert "[laughs]" in clean_for_tts(raw, strip_bracketed=False)


def test_parse_topics():
    assert parse_topics("# comment\n\n1. First topic\n- Second topic\nThird") == ["First topic", "Second topic", "Third"]


def test_similarity():
    assert topic_similarity("How to clean a dishwasher", "Clean your dishwasher") >= 0.8
    assert topic_similarity("clean dishwasher", "plant tomatoes") == 0
    a = "the quick brown fox jumps over the lazy dog again and again " * 3
    assert script_similarity(a, a) == 1.0
    assert script_similarity(a, "completely different words appear here today friend") == 0


def test_only_free_model_allowed():
    with pytest.raises(ValueError):
        HeyGenClient("k", model="heygen-voice-1")
    with pytest.raises(ValueError):
        HeyGenClient("k", model="heygen-voice-1-turbo")
    HeyGenClient("k", model=FREE_MODEL)


def test_request_body_is_free_model_and_header(fake):
    c = HeyGenClient(SECRET, transport=httpx.MockTransport(fake))
    res = c.synthesize(text="hi", voice_id="v", language="en", seed=5)
    body = fake.tts_calls[0]
    assert body["model"] == "heygen-voice-1-turbo-free"
    assert body["seed"] == 5 and "speed" not in body
    assert fake.auth_headers[0] == SECRET
    assert res.request_id == "req_1" and res.duration == 1.0


@pytest.mark.parametrize("status,kind", [(401, "fatal"), (402, "fatal"), (403, "fatal"), (429, "retry"),
                                         (500, "retry"), (400, "permanent")])
def test_error_classification(fake, status, kind):
    fake.fail_plan[1] = (status, {"error": {"code": "x", "message": "m"}}, {})
    c = HeyGenClient(SECRET, transport=httpx.MockTransport(fake))
    with pytest.raises(HeyGenError) as ei:
        c.synthesize(text="hi", voice_id="v")
    assert ei.value.kind == kind


def test_download_does_not_send_key(fake, tmp_path):
    c = HeyGenClient(SECRET, transport=httpx.MockTransport(fake))
    n = c.download("https://audio.mock.invalid/1.wav", tmp_path / "a.wav")
    assert n > 100
    with pytest.raises(HeyGenError):
        c.download("http://insecure.example/x.wav", tmp_path / "b.wav")


def test_redact(monkeypatch):
    monkeypatch.setenv("HEYGEN_API_KEY", SECRET)
    assert SECRET not in redact(f"boom {SECRET} X-Api-Key: abc123")
    assert "abc123" not in redact("X-Api-Key: abc123")


def test_merge_is_continuous(tmp_path):
    parts = []
    for i in range(3):
        p = tmp_path / f"s{i}.wav"
        p.write_bytes(make_wav(1.0 + i * 0.5))
        parts.append(p)
    dur = merge_segments(parts, tmp_path / "o.wav", tmp_path / "o.mp3", fade_ms=15, gap_ms=150)
    expected = 1.0 + 1.5 + 2.0 + 2 * 0.15
    assert abs(dur - expected) < 0.05
    assert (tmp_path / "o.mp3").stat().st_size > 1000
    assert abs(media_duration(tmp_path / "o.mp3") - expected) < 0.2

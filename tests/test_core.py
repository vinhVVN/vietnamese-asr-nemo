import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from vietnamese_asr.audio.augmentation import Condition
from vietnamese_asr.audio.noise import inject, snr_db
from vietnamese_asr.audio.processing import load_audio
from vietnamese_asr.config import config
from vietnamese_asr.data.dataset import augment_training, prepare, validate
from vietnamese_asr.data.manifest import read_manifest, write_manifest
from vietnamese_asr.data.preprocessing import Normalizer
from vietnamese_asr.data.splitting import assert_disjoint, split_rows
from vietnamese_asr.evaluation.error_analysis import diagnostics
from vietnamese_asr.evaluation.metrics import aggregate, align, bootstrap, counts
from vietnamese_asr.evaluation.robustness import evaluate
from vietnamese_asr.models.base import Prediction


def test_normalization():
    assert Normalizer()("  ĐA\u0301NH,  máy! ") == "đánh máy"
    assert Normalizer(lowercase=False, punctuation="keep")("Hà Nội!") == "Hà Nội!"
    with pytest.raises(ValueError):
        Normalizer(punctuation="drop")


def test_metrics_and_diagnostics():
    substitution = counts(align("hà nội".split(), "ha nội ơi".split()))
    deletion = counts(align(["chào"], []))
    total = aggregate([substitution, deletion])
    assert total == dict(substitution=1, insertion=1, deletion=1, errors=3, reference=3, rate=1)
    assert aggregate([])["rate"] is None
    errors = diagnostics("hà nội 42", "ha nội 43", ["Hà Nội"], Normalizer())
    assert errors["cer"]["errors"] == 2
    assert errors["tone_only_substitutions"] == 1
    assert errors["entity_misses"] == 1
    assert errors["numeric_edits"]["substitution"] == 1


def test_bootstrap_is_seeded():
    rows = [dict(id=str(i), speaker="a" if i % 2 else "b",
                 wer={"errors": i, "reference": 5}) for i in range(8)]
    assert bootstrap(rows, 50, 41, "wer") == bootstrap(rows, 50, 41, "wer")
    assert bootstrap(rows[:1], 50, 41, "wer") is None


def test_speaker_split_and_hash_leakage():
    rows = [{"id": str(i), "speaker": str(i // 2)} for i in range(20)]
    fractions = dict(train=.6, validation=.2, test=.2)
    splits = split_rows(rows, fractions, 41)
    reordered = split_rows(rows[::-1], fractions, 41)
    for name, group in splits.items():
        assert {row["id"] for row in group} == {row["id"] for row in reordered[name]}
    assert sum(map(len, splits.values())) == len(rows)
    assert_disjoint(*splits.values())
    with pytest.raises(ValueError, match="audio_sha256"):
        assert_disjoint([{"audio_sha256": "equal"}], [{"audio_sha256": "equal"}])


def test_manifest_roundtrip(tmp_path):
    manifest = tmp_path / "rows.jsonl"
    write_manifest(manifest, [{"audio_filepath": "clip.wav", "duration": 1, "text": "Chào", "id": "x"}])
    assert read_manifest(manifest)[0]["audio_filepath"] == str(tmp_path / "clip.wav")
    assert read_manifest(manifest)[0]["text"] == "Chào"
    manifest.write_text('{"audio_filepath":"x","duration":0,"text":"x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duration"):
        read_manifest(manifest)


def test_config_validation(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text('{"wrong":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="missing.*unexpected"):
        config(path, {"expected"})
    with pytest.raises(ValueError):
        Condition("snr", snr=100)


def test_noise_and_seed():
    t = np.arange(1600)
    speech = np.sin(t / 55).astype(np.float32)
    noise = np.cos(t / 17).astype(np.float32)
    mixed = inject(speech, noise, 10)
    assert snr_db(speech, mixed - speech) == pytest.approx(10, abs=1e-5)
    condition = Condition("noise", snr=5)
    assert np.array_equal(condition.apply(speech, 9), condition.apply(speech, 9))
    assert snr_db(speech, condition.apply(speech, 9) - speech) == pytest.approx(5, abs=1e-5)


def test_audio(tmp_path):
    path = tmp_path / "clip.wav"
    wavfile.write(path, 8000, np.tile(np.array([[1000, 2000]], dtype=np.int16), (800, 1)))
    audio = load_audio(path)
    assert audio.shape == (1600,)
    assert audio[800] == pytest.approx(1500 / 32768, rel=1e-3)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Cannot decode"):
        load_audio(path)
    wavfile.write(path, 16000, np.array([np.nan], dtype=np.float32))
    with pytest.raises(ValueError, match="nonfinite|Nonfinite"):
        load_audio(path)


def test_prepare_and_evaluate(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    metadata = tmp_path / "clips.csv"
    metadata.write_text("audio_filepath,text,speaker\n" + "".join(
        f"{i}.wav,Xin chào!,speaker{i}\n" for i in range(4)
    ), encoding="utf-8")
    for i in range(3):
        wavfile.write(raw / f"{i}.wav", 16000, np.full(8000, 1000 + i, dtype=np.int16))
    (raw / "3.wav").write_bytes(b"broken")
    settings = tmp_path / "dataset.json"
    output = tmp_path / "prepared"
    settings.write_text(json.dumps({
        "format": "local", "metadata": str(metadata), "audio_root": str(raw), "output": str(output),
        "seed": 41, "fractions": dict(train=.8, validation=.1, test=.1),
        "provenance": dict(source="unit test", release="test", license="test"),
    }), encoding="utf-8")
    prepare(str(settings))
    manifest = output / "test.jsonl"
    assert validate(str(manifest))["utterances"] == 1
    assert len(json.loads((output / "quality.json").read_text(encoding="utf-8"))["rejected"]) == 1
    assert_disjoint(*(read_manifest(output / f"{name}.jsonl") for name in ("train", "validation", "test")))
    augmentation = tmp_path / "augmentation.json"
    augmentation.write_text(json.dumps({
        **{name: str(output / f"{name}.jsonl") for name in ("train", "validation", "test")},
        "output": str(tmp_path / "augmented"), "seed": 41,
        "conditions": [{"name": "noise", "snr": 10}],
    }), encoding="utf-8")
    train_manifest = augment_training(str(augmentation))
    assert validate(str(train_manifest))["utterances"] == 2
    assert_disjoint(read_manifest(train_manifest), read_manifest(manifest))

    class FakeAdapter:
        device = SimpleNamespace(type="cpu")
        torch = None
        settings = {"checkpoint": "fake"}

        def load(self):
            pass

        def synchronize(self):
            pass

        def size(self):
            return {"parameters": 0}

        def predict(self, samples):
            return Prediction(["xin chào"] * len(samples))

    monkeypatch.setattr("vietnamese_asr.evaluation.robustness.load_adapter", lambda path: FakeAdapter())
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text('{"seed":41,"conditions":[{"name":"clean"},{"name":"noise","snr":10}]}', encoding="utf-8")
    results = tmp_path / "results"
    evaluate("unused", str(evaluation), str(manifest), str(results))
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    assert summary["conditions"]["noise"]["quality"]["all"]["wer"]["rate"] == 0
    assert summary["conditions"]["clean"]["timing"]["model_only"] is None


def test_project_presets_reference_existing_configuration():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "configs/experiments").glob("*.json"):
        experiment = config(path, {"evaluations"}, {"training", "augmentation"})
        for key in ("training", "augmentation"):
            if experiment.get(key):
                assert (root / experiment[key]).is_file()
        for run in experiment["evaluations"]:
            for key in ("model", "settings"):
                assert (root / run[key]).is_file()

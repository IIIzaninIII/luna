import numpy as np

from prepare import mix, speech_rms
from score import edits, score_clip


def test_edits():
    assert edits("a b c".split(), "a b c".split()) == 0
    assert edits("a b c".split(), "a x c".split()) == 1
    assert edits("a b c".split(), "a c".split()) == 1
    assert edits([], "a b".split()) == 2


def test_score_takes_the_fairest_reference():
    clip = score_clip("desliga a luz do {é} do quarto", "Desliga a luz do quarto.")
    assert (clip["edits"], clip["words"], clip["exact"]) == (0, 5, True)
    assert score_clip("liga a luz", "liga a cruz")["edits"] == 1
    assert score_clip("está bom", "esta bom") | {"edits_no_accent": 0, "edits": 1} == score_clip("está bom", "esta bom")


def test_score_of_no_speech():
    assert score_clip("", "Obrigado.")["hyp_words"] == 1
    assert score_clip("", " . ")["hyp_words"] == 0


def test_mix_reaches_the_snr():
    gen = np.random.default_rng(0)
    speech = (0.05 * np.sin(np.arange(32000) * 0.1)).astype(np.float32)
    noise = gen.normal(0, 0.3, 32000).astype(np.float32)
    added = mix(speech, noise, 5) - speech
    assert abs(20 * np.log10(speech_rms(speech) / np.sqrt((added**2).mean())) - 5) < 0.1

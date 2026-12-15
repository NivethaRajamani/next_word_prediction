import numpy as np

from nwp.data_loader import clean_text
from nwp.preprocessing import build_sequences, pad_pre, split_sentences
from nwp.tokenizer import WordTokenizer


def test_tokenize_matches_keras_rules():
    assert WordTokenizer.tokenize("Hello, World! Don't stop-now.") == ["hello", "world", "don't", "stop", "now"]


def test_index_order_and_oov():
    tok = WordTokenizer(num_words=100).fit(["the cat sat", "the cat ran", "the end"])
    assert tok.word_index["<OOV>"] == 1
    assert tok.word_index["the"] == 2 and tok.word_index["cat"] == 3  # frequency ranked
    assert tok.encode("the zebra") == [2, 1]
    assert tok.vocab_size == len(tok.word_index) + 1


def test_min_count_maps_rare_words_to_oov():
    tok = WordTokenizer(num_words=100, min_count=2).fit(["a a b", "a c"])
    assert "b" not in tok.word_index and tok.encode("b") == [1]


def test_num_words_cap():
    tok = WordTokenizer(num_words=4).fit(["a a a b b c d e"])
    assert tok.vocab_size == 4
    assert tok.encode("e") == [1]  # beyond the cap -> OOV
    assert tok.id_to_word(3) == "b" and tok.id_to_word(9) == "<OOV>"


def test_save_load_roundtrip(tmp_path):
    tok = WordTokenizer(50, 1).fit(["one two two three"])
    tok.save(tmp_path / "t.json")
    again = WordTokenizer.load(tmp_path / "t.json")
    assert again.word_index == tok.word_index and again.encode("two nine") == tok.encode("two nine")


def test_pad_pre():
    assert pad_pre([5, 6], 4) == [0, 0, 5, 6]
    assert pad_pre([1, 2, 3, 4, 5], 3) == [3, 4, 5]


def test_build_sequences():
    tok = WordTokenizer(50).fit(["a b c d"])
    X, y = build_sequences(["a b c d"], tok, 3)
    assert X.shape == (3, 3) and y.tolist() == [tok.word_to_id(w) for w in "bcd"]
    assert X[0].tolist() == [0, 0, tok.word_to_id("a")]
    assert X[2].tolist() == [tok.word_to_id(w) for w in "abc"]


def test_clean_text():
    assert clean_text("<p>Hi&nbsp;there</p>\xa0 you") == "Hi&nbsp;there you"
    assert clean_text("strong>TOKYO: stocks rose") == "TOKYO: stocks rose"


def test_split_sentences_drops_one_word_fragments():
    out = split_sentences(["The market rose today. Yes. Stocks fell sharply."])
    assert "Yes." not in out and len(out) == 2

from curiosity.data.decontam import Decontaminator, ngrams, words


def test_words_and_ngrams():
    assert words("Hello, World! 42 apples") == ["hello", "world", "42", "apples"]
    assert len(ngrams("a b c d", n=2)) == 3
    assert ngrams("a b", n=13) == set()


def test_flags_overlap_regardless_of_case_and_punctuation():
    bench = ("Natalia sold clips to 48 of her friends in April, and then she sold half "
             "as many clips in May.")
    d = Decontaminator({"gsm8k_test": [bench]})
    pool_hit = ("Q: natalia SOLD clips to 48 of her friends in april and then she sold half "
                "as many clips in may? Let's see.")
    assert d.contaminated(pool_hit, "src")
    assert not d.contaminated("Natalia sold clips to 48 of her friends.", "src")
    rep = d.report()
    assert rep["flagged_by_benchmark"] == {"gsm8k_test": 1}
    assert rep["flagged_by_pool_source"] == {"src": 1}

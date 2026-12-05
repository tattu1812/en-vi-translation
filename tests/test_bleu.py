
from src.evaluation.bleu import (
    calculate_bleu,
    calculate_bleu_by_length,
    evaluate,
)


def test_perfect_translation():
    references = [
        "Tôi thích học ngôn ngữ và dịch máy.",
        "Hôm nay chúng tôi đang xây dựng một mô hình.",
        "Đây là một bản dịch hoàn toàn chính xác.",
    ]

    result = calculate_bleu(
        references,
        references
    )

    assert abs(result["bleu"] - 100.0) < 1e-6
    assert result["num_sentences"] == 3
    assert "tok:13a" in result["signature"]

    print("PASS: Perfect translation BLEU = 100")


def test_length_groups():
    sources = [
        " ".join(["word"] * 10),
        " ".join(["word"] * 11),
        " ".join(["word"] * 20),
        " ".join(["word"] * 21),
        " ".join(["word"] * 30),
        " ".join(["word"] * 31),
    ]

    references = [
        "Đây là một câu dịch mẫu có đủ từ."
        for _ in sources
    ]

    predictions = references.copy()

    result = calculate_bleu_by_length(
        sources,
        predictions,
        references
    )

    assert result["le_10"]["num_sentences"] == 1
    assert result["11_20"]["num_sentences"] == 2
    assert result["21_30"]["num_sentences"] == 2
    assert result["gt_30"]["num_sentences"] == 1

    print("PASS: Source length grouping")


def test_mismatched_counts():
    try:
        evaluate(
            ["Hello", "Good morning"],
            ["Xin chào"],
            ["Xin chào", "Chào buổi sáng"]
        )
    except ValueError:
        print("PASS: Mismatched counts rejected")
    else:
        raise AssertionError(
            "Expected ValueError"
        )



def test_incorrect_translation():
    result = calculate_bleu(
        ["abcdef ghijkl mnop"],
        ["Tôi đang học dịch máy."]
    )
    assert result["bleu"] == 0.0
    print("PASS: Incorrect translation")


def test_empty_prediction():
    result = calculate_bleu(
        [""],
        ["Tôi đang học dịch máy."]
    )
    assert result["bleu"] == 0.0
    assert result["num_sentences"] == 1
    print("PASS: Empty prediction")


def test_empty_groups():
    result = evaluate(
        ["I love machine translation"],
        ["Tôi yêu thích dịch máy."],
        ["Tôi yêu thích dịch máy."]
    )

    assert result["by_length"]["le_10"]["num_sentences"] == 1

    for group in ("11_20", "21_30", "gt_30"):
        assert result["by_length"][group]["bleu"] is None
        assert result["by_length"][group]["num_sentences"] == 0

    print("PASS: Empty length groups")


def test_invalid_inputs():
    cases = [
        ([], [], []),
        ([""], ["Xin chào"], ["Xin chào"]),
        (["Hello"], ["Xin chào"], [""]),
        (["Hello"], [], ["Xin chào"]),
    ]

    for sources, predictions, references in cases:
        try:
            evaluate(sources, predictions, references)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError")

    print("PASS: Invalid inputs")


def test_group_coverage():
    sources = [
        " ".join(["word"] * n)
        for n in (1, 10, 11, 20, 21, 30, 31, 50)
    ]

    references = [
        "Đây là một câu dịch mẫu."
    ] * len(sources)

    result = evaluate(sources, references, references)

    total = sum(
        g["num_sentences"]
        for g in result["by_length"].values()
    )

    assert total == result["overall"]["num_sentences"]
    print("PASS: Full length group coverage")


if __name__ == "__main__":
    test_perfect_translation()
    test_length_groups()
    test_mismatched_counts()
    test_incorrect_translation()
    test_empty_prediction()
    test_empty_groups()
    test_invalid_inputs()
    test_group_coverage()

    print("\nALL BLEU TESTS PASSED")

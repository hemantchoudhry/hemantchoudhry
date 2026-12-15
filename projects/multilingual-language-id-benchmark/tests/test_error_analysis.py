import csv

from src.error_analysis import analyze_predictions, length_bucket


def test_length_bucket_boundaries():
    assert length_bucket(20) == "1-20"
    assert length_bucket(21) == "21-50"
    assert length_bucket(50) == "21-50"
    assert length_bucket(51) == "51-100"
    assert length_bucket(100) == "51-100"
    assert length_bucket(101) == "101+"


def test_error_analysis_reports_length_accuracy_and_confusions(tmp_path):
    prediction_file = (
        tmp_path / "seed-42" / "classical" / "naive_bayes_test_predictions.csv"
    )
    prediction_file.parent.mkdir(parents=True)
    with prediction_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "true_label", "predicted_label", "confidence", "correct"])
        writer.writerow(["short", "en", "en", 0.9, True])
        writer.writerow(["a" * 30, "fr", "en", 0.8, False])
        writer.writerow(["b" * 70, "de", "de", 0.7, True])

    result = analyze_predictions(tmp_path)
    run = result["seed-42/naive_bayes"]
    assert run["rows"] == 3
    assert run["accuracy"] == 2 / 3
    assert run["by_text_length"]["1-20"]["accuracy"] == 1.0
    assert run["by_text_length"]["21-50"]["accuracy"] == 0.0
    assert run["top_confusions"] == [
        {"true_label": "fr", "predicted_label": "en", "count": 1}
    ]

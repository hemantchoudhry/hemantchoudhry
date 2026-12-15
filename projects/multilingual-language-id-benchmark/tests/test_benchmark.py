"""Small offline tests for the benchmark pipeline; no dataset download required."""

from sklearn.metrics import f1_score

from src.benchmark import build_models


def test_models_fit_and_predict_on_small_multilingual_sample():
    texts = [
        "hello how are you", "good morning friend", "thank you very much",
        "hola como estas", "buenos dias amigo", "muchas gracias",
        "bonjour comment allez vous", "merci beaucoup mon ami",
        "guten morgen wie geht es dir", "vielen dank mein freund",
    ]
    labels = ["en", "en", "en", "es", "es", "es", "fr", "fr", "de", "de"]

    for model in build_models(random_state=7).values():
        model.fit(texts, labels)
        predictions = model.predict(texts)
        assert len(predictions) == len(labels)
        assert set(predictions).issubset(set(labels))
        assert f1_score(labels, predictions, average="macro") > 0.5


def test_model_factory_returns_two_distinct_baselines():
    models = build_models(random_state=42)
    assert set(models) == {"naive_bayes", "logistic_regression"}
    assert models["naive_bayes"] is not models["logistic_regression"]

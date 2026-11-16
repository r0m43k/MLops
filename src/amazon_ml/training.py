import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, balanced_accuracy_score)
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from .common import write_json


def metrics(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred))}


def default_parameters(version):
    return {"seed": 42, "ngram_range": [1, 1] if version == "blue" else [1, 2],
            "max_features": 10000 if version == "blue" else 20000,
            "C": 1.0 if version == "blue" else 4.0, "class_weight": "balanced", "max_iter": 500,
            "lowercase": True, "strip_accents": "unicode", "min_df": 2,
            "stop_words": None, "sublinear_tf": True}


def train(prepared_path, version, output, params=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.read_csv(Path(prepared_path) / (name + ".csv"), keep_default_na=False)
              for name in ("train", "validation", "test")}
    params = dict(params or default_parameters(version))
    vectorizer = TfidfVectorizer(ngram_range=tuple(params["ngram_range"]), max_features=params["max_features"],
                                 lowercase=params["lowercase"], strip_accents=params["strip_accents"], min_df=params["min_df"],
                                 sublinear_tf=params["sublinear_tf"], stop_words=params["stop_words"], dtype=np.float32)
    features = vectorizer.fit_transform(frames["train"].text)
    model = LogisticRegression(C=params["C"], class_weight=params["class_weight"], random_state=params["seed"], max_iter=params["max_iter"])
    model.fit(features, frames["train"].label)
    joblib.dump(vectorizer, output / "vectorizer.joblib")
    joblib.dump(model, output / "classifier.joblib")
    onnx_model = convert_sklearn(model, initial_types=[("features", FloatTensorType([None, features.shape[1]]))],
                                 options={id(model): {"zipmap": False}}, target_opset=15)
    # Triton 22.08 uses an older ORT; keep portable ONNX IR8, compatible opset15.
    onnx_model.ir_version = 8
    (output / "model.onnx").write_bytes(onnx_model.SerializeToString())
    session = ort.InferenceSession(str(output / "model.onnx"), providers=["CPUExecutionProvider"])
    results = {}
    for name in ("validation", "test"):
        frame = frames[name]
        x = vectorizer.transform(frame.text)
        probabilities = model.predict_proba(x)[:, 1]
        pred = (probabilities >= .5).astype(int)
        results[name] = metrics(frame.label, pred)
        results[name]["majority_macro_f1"] = float(f1_score(frame.label, np.ones(len(frame)), average="macro"))
        result = pd.DataFrame({"review_id": frame.review_id, "text": frame.text, "label": frame.label,
                               "prediction": pred, "probability_positive": probabilities})
        result.to_csv(output / (name + "_predictions.csv"), index=False)
        results[name]["confusion_matrix"] = confusion_matrix(frame.label, pred, labels=[0, 1]).tolist()
        results[name]["classification_report"] = classification_report(frame.label, pred, output_dict=True)
    sample = vectorizer.transform(frames["test"].text.iloc[:32]).toarray().astype(np.float32)
    remote_equivalent = session.run(["probabilities"], {"features": sample})[0][:, 1]
    delta = float(np.max(np.abs(model.predict_proba(sample)[:, 1] - remote_equivalent)))
    assert delta < 1e-5, f"ONNX conversion changes predictions: {delta}"
    manifest = json.loads((Path(prepared_path) / "manifest.json").read_text())
    metadata = {"version": version, "feature_count": int(features.shape[1]), "input_name": "features",
                "output_name": "probabilities", "test_sha256": manifest["test_sha256"],
                "preprocessing": "TfidfVectorizer.transform(reviewText); vectorizer fitted on train only; preserve negations",
                "onnx_max_probability_delta": delta, "parameters": params,
                "train_rows": len(frames["train"]), "test_rows": len(frames["test"])}
    write_json(output / "metadata.json", metadata)
    write_json(output / "metrics.json", results)
    return metadata, results

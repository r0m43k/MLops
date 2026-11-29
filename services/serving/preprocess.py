"""ClearML Serving pre/postprocessor; the classifier itself runs only in Triton.

ClearML supplies the registered model bundle to load(). No model is fitted here.
The serialized fitted vectorizer is shared by local evaluation and serving.
"""
import json
from pathlib import Path

import joblib
import numpy as np


class Preprocess:
    def load(self, local_file_name):
        bundle = Path(local_file_name)
        if not bundle.is_dir():
            raise ValueError("Expected a ClearML model package directory with model.onnx and vectorizer.joblib")
        self.vectorizer = joblib.load(bundle / "vectorizer.joblib")
        self.metadata = json.loads((bundle / "metadata.json").read_text())
        return self

    def preprocess(self, body, state, collect_custom_statistics_fn=None):
        if not isinstance(body, dict):
            raise ValueError("Expected JSON object with 'text' or 'texts'")
        texts = body.get("texts")
        if texts is None:
            texts = [body.get("text")]
        if not isinstance(texts, list) or not 1 <= len(texts) <= 32:
            raise ValueError("Provide between 1 and 32 texts")
        if any(not isinstance(text, str) or not text.strip() or len(text) > 10000 for text in texts):
            raise ValueError("Each text must be a nonempty string of at most 10000 characters")
        # All text normalization, tokenization and TF-IDF are in this fitted object.
        # float32 matches the ONNX classifier input exactly.
        return self.vectorizer.transform(texts).toarray().astype(np.float32)

    def postprocess(self, data, state, collect_custom_statistics_fn=None):
        probabilities = np.asarray(data, dtype=np.float32).reshape(-1, 2)
        predictions = []
        for row in probabilities:
            label = int(row.argmax())
            predictions.append({
                "prediction": label,
                "sentiment": "positive" if label == 1 else "negative",
                "probability_positive": float(row[1]),
                "confidence": float(row[label]),
            })
        version = self.metadata["version"]
        model_id = getattr(self.model_endpoint, "model_id", None)
        return {
            "model_version": version,
            "model_id": model_id,
            "training_task_id": self.metadata.get("training_task_id"),
            "prepared_dataset_id": self.metadata.get("prepared_dataset_id"),
            "raw_dataset_id": self.metadata.get("raw_dataset_id"),
            "test_sha256": self.metadata.get("test_sha256"),
            "engine": "triton-onnxruntime-cpu",
            "predictions": predictions,
            **(predictions[0] if len(predictions) == 1 else {}),
        }

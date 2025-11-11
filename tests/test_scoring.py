import pandas as pd
import joblib
import numpy as np
from pathlib import Path

def test_scoring():
    model_path = Path("models/linear_regression_pipeline.joblib")
    pipeline = joblib.load(model_path)

    df = pd.DataFrame({"eruptions": [1.5, 2.0, 3.0]})
    preds = pipeline.predict(df[["eruptions"]])

    # a) The number of predicted values must match input values
    assert len(preds) == len(df), "Number of predictions does not match input values."

    # b) All predicted values must be finite (not NaN or inf)
    assert np.all(np.isfinite(preds)), "Some predicted values are not finite."

    # c) All predicted values must be positive (> 0)
    assert np.all(preds > 0), "Some predicted values are not positive."

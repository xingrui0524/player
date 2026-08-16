"""Load the saved best model and predict one example player's market value."""

import joblib
import numpy as np
import pandas as pd

from config import ALL_FEATURES, RESULTS_DIR


def main():
    model_path = f"{RESULTS_DIR}/best_model.pkl"
    model = joblib.load(model_path)

    # The input columns must exactly match the training feature columns.
    example_player = pd.DataFrame(
        [
            {
                "age": 24,
                "height_cm": 180,
                "weight_kg": 75,
                "overall": 82,
                "potential": 86,
                "wage_eur": 65000,
                "pace": 84,
                "shooting": 78,
                "passing": 80,
                "dribbling": 85,
                "defending": 45,
                "physic": 72,
                "main_position": "ST",
                "preferred_foot": "Right",
                "work_rate": "High/Medium",
            }
        ],
        columns=ALL_FEATURES,
    )

    predicted_log_value = model.predict(example_player)[0]
    predicted_value = np.expm1(predicted_log_value)
    predicted_value = max(predicted_value, 0)

    print(f"Predicted market value: EUR {predicted_value:,.2f}")


if __name__ == "__main__":
    main()

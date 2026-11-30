import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from pathlib import Path

data = pd.read_csv(
    Path(__file__).parent / "relationship_cases.csv"
)

features = [
    "communication_frequency",
    "usual_response_time_hours",
    "conflict_withdrawal",
    "previous_return",
    "initiates_contact",
    "social_media_monitoring",
    "relationship_length_months",
    "previous_breakups",
    "days_without_contact"
]

X = data[features]
y = data["contacted_again"]

model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

model.fit(X, y)


def predict_contact(
    communication_frequency,
    usual_response_time_hours,
    conflict_withdrawal,
    previous_return,
    initiates_contact,
    social_media_monitoring,
    relationship_length_months,
    previous_breakups,
    days_without_contact
):

    input_data = pd.DataFrame([{
        "communication_frequency": communication_frequency,
        "usual_response_time_hours": usual_response_time_hours,
        "conflict_withdrawal": conflict_withdrawal,
        "previous_return": previous_return,
        "initiates_contact": initiates_contact,
        "social_media_monitoring": social_media_monitoring,
        "relationship_length_months": relationship_length_months,
        "previous_breakups": previous_breakups,
        "days_without_contact": days_without_contact
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    return {
        "prediction": int(prediction),
        "probability": float(probabilities[1])
    }

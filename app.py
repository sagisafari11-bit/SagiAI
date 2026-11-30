
from flask import Flask, render_template, request, jsonify
import requests
import json
import re

from prediction import predict_contact


app = Flask(__name__)


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2"
# Based on Young, Klosko and Weishaar (2003)
# Schema Therapy: A Practitioner's Guide

patterns = [

    # Disconnection and Rejection

    {
        "name": "Abandonment / Instability",
        "description": (
            "The expectation that significant others will leave, "
            "become unavailable, or fail to provide consistent "
            "emotional support and stability."
        )
    },
    {
        "name": "Mistrust / Abuse",
        "description": (
            "The expectation that others will intentionally hurt, "
            "deceive, manipulate, humiliate or exploit oneself."
        )
    },
    {
        "name": "Emotional Deprivation",
        "description": (
            "The belief that one's emotional needs for affection, "
            "understanding, empathy or protection will not be met."
        )
    },
    {
        "name": "Defectiveness / Shame",
        "description": (
            "The belief that one is fundamentally flawed, inferior "
            "or unworthy of love and acceptance."
        )
    },
    {
        "name": "Social Isolation / Alienation",
        "description": (
            "A persistent sense of being different from others "
            "and not belonging to a group or community."
        )
    },

    # Impaired Autonomy and Performance

    {
        "name": "Dependence / Incompetence",
        "description": (
            "The belief that one cannot manage everyday responsibilities "
            "or make decisions independently without substantial help."
        )
    },
    {
        "name": "Vulnerability to Harm or Illness",
        "description": (
            "An excessive fear of an impending catastrophe and "
            "the belief that one cannot prevent or cope with it."
        )
    },
    {
        "name": "Enmeshment / Undeveloped Self",
        "description": (
            "Excessive emotional involvement with significant others "
            "at the expense of personal identity and independence."
        )
    },
    {
        "name": "Failure",
        "description": (
            "The belief that one has failed, will inevitably fail, "
            "or is less capable than others in areas of achievement."
        )
    },

    # Impaired Limits

    {
        "name": "Entitlement / Grandiosity",
        "description": (
            "The belief that one deserves special treatment "
            "or privileges regardless of the needs and rights of others."
        )
    },
    {
        "name": "Insufficient Self-Control / Self-Discipline",
        "description": (
            "Persistent difficulty regulating impulses, tolerating "
            "frustration or maintaining effort towards long-term goals."
        )
    },

    # Other-Directedness

    {
        "name": "Subjugation",
        "description": (
            "Suppressing personal needs, feelings or preferences "
            "to avoid conflict, rejection or retaliation from others."
        )
    },
    {
        "name": "Self-Sacrifice",
        "description": (
            "Repeatedly prioritising the needs of others at the "
            "expense of one's own emotional or personal needs."
        )
    },
    {
        "name": "Approval-Seeking / Recognition-Seeking",
        "description": (
            "An excessive reliance on external approval, recognition "
            "or attention to establish one's sense of self-worth."
        )
    },

    # Overvigilance and Inhibition

    {
        "name": "Negativity / Pessimism",
        "description": (
            "A persistent focus on negative outcomes while "
            "minimising positive experiences and possibilities."
        )
    },
    {
        "name": "Emotional Inhibition",
        "description": (
            "Restricting emotional expression or spontaneous behaviour "
            "to avoid criticism, shame or loss of control."
        )
    },
    {
        "name": "Unrelenting Standards / Hypercriticalness",
        "description": (
            "The belief that one must meet excessively high standards, "
            "often accompanied by perfectionism and self-criticism."
        )
    },
    {
        "name": "Punitiveness",
        "description": (
            "The belief that mistakes deserve harsh punishment, "
            "with difficulty accepting imperfections or forgiving "
            "oneself and others."
        )
    }
]

required_features = [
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

feature_questions = {

    "communication_frequency":
        "How often did you usually talk to each other?",

    "usual_response_time_hours":
        "How long did they normally take to respond to your messages?",

    "conflict_withdrawal":
        "How did they usually react when you had an argument?",

    "previous_return":
        "Have they ever reached out again after a breakup or a period of no contact?",

    "initiates_contact":
        "After a period of no contact, who usually reached out first?",

    "social_media_monitoring":
        "Did they continue watching your stories or checking your social media after you stopped talking?",

    "relationship_length_months":
        "How long were you together?",

    "previous_breakups":
        "How many times had you broken up before the most recent breakup?",

    "days_without_contact":
        "How many days has it been since you last spoke?"
}

def normalise(text):

    if not text:
        return ""

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_json(content):

    content = content.strip()

    if content.startswith("```"):

        content = re.sub(
            r"^```(?:json)?",
            "",
            content
        )

        content = re.sub(
            r"```$",
            "",
            content
        )

        content = content.strip()

    return json.loads(content)


def ask_ollama(story):

    system_prompt = f"""
Analyse the user's story based on Jeffrey Young's theory
of early maladaptive schemas.

The schemas and their definitions are given below:

{patterns}

Look at the context of the story rather than searching
for specific words. Pay attention to the user's comments, thoughts,
feelings and recurring experiences.

Give each schema a score between 0 and 3 based on how
much evidence there is in the story:

0 = No evidence
1 = Limited evidence
2 = Moderate evidence
3 = Strong or repeated evidence

For each schema, explain what part of the story supports
your score and how it might relate to the schema.

Distinguish between what actually happened and what
you think it might mean.

Do not make assumptions about someone's intentions,
childhood or psychological condition. If there is not
enough information, say so.

The scores show the evidence in the story,
not the likelihood of someone having a particular schema.

Include all 18 schemas and return the results in JSON
using the following format:

{{
    "patterns": [
        {{
            "name": "Schema name",
            "score": 0,
            "evidence": "",
            "explanation": "",
            "possible_interpretations": []
        }}
    ],
    "overall_observations": []
}}
"""

    user_prompt = f"""
Here is the user's story:

{story}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0
            }
        },
        timeout=600
    )

    response.raise_for_status()

    data = response.json()

    return clean_json(data["message"]["content"])

def extract_features(story):

    prompt = f"""
Read the relationship story and extract the information
needed for the prediction model.

Try to understand what the user means rather than looking
for specific words or phrases. Only use information supported
by the story. If something is unclear or has not been mentioned,
return null.

The features are defined as follows:

communication_frequency:
1 if they communicated frequently, 0 if they rarely communicated.

usual_response_time_hours:
How long the other person usually took to respond, in hours.

conflict_withdrawal:
1 if the other person used to avoid communication
during arguments, 0 if they usually discussed the problem.

previous_return:
1 if the other person previously reached out after a breakup
or a period of no contact, 0 if they did not.

initiates_contact:
1 if the other person usually reached out first after periods
of no contact, 0 if the user usually reached out first.

social_media_monitoring:
1 if the other person continued checking the user's social
media, 0 if the story indicates that they did not.

relationship_length_months:
How many months the relationship lasted.

previous_breakups:
The number of breakups before the most recent one.
Do not include the current breakup.

days_without_contact:
The number of days since they last talked.

Make sure you distinguish between the user's actions and
the other person's actions. Convert any durations into
the units specified above.

Return the results as JSON in the following format:

{{
    "communication_frequency": null,
    "usual_response_time_hours": null,
    "conflict_withdrawal": null,
    "previous_return": null,
    "initiates_contact": null,
    "social_media_monitoring": null,
    "relationship_length_months": null,
    "previous_breakups": null,
    "days_without_contact": null
}}

Here is the user's story:

{story}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0
            }
        },
        timeout=600
    )

    response.raise_for_status()

    data = response.json()

    return clean_json(
        data["message"]["content"]
    )
def get_missing_features(features):

    missing = []

    for feature in required_features:
        if features.get(feature) is None:
            missing.append(feature)

    return missing
def interpret_answers(answers):

    if not answers:
        return {}

    answer_text = ""

    for key, value in answers.items():

        answer_text += f"""
FEATURE:
{key}

USER ANSWER:
{value}

"""

    prompt = f"""
Read the user's answers and extract the values needed
for the prediction model.

Interpret each answer in context rather than looking
for specific words. If an answer does not provide enough
information to determine the value, return null.

Use the following feature definitions:

communication_frequency:
1 if they communicated frequently, 0 if they rarely communicated.

usual_response_time_hours:
How long the other person usually took to respond, in hours.

conflict_withdrawal:
1 if the other person used to avoid communication
during arguments, 0 if they usually discussed the problem.

previous_return:
1 if the other person previously reached out after a breakup
or a period of no contact, 0 if they did not.

initiates_contact:
1 if the other person usually reached out first after periods
of no contact, 0 if the user usually reached out first.

social_media_monitoring:
1 if the other person continued checking the user's social
media, 0 if the story indicates that they did not.

relationship_length_months:
How many months the relationship lasted.

previous_breakups:
The number of breakups before the most recent one.
Do not include the current breakup.

days_without_contact:
The number of days since they last talked.

Only extract values for the features the user answered.

The user's answers are:

{answer_text}

Return the results as JSON using the following format:

{{
    "communication_frequency": null,
    "usual_response_time_hours": null,
    "conflict_withdrawal": null,
    "previous_return": null,
    "initiates_contact": null,
    "social_media_monitoring": null,
    "relationship_length_months": null,
    "previous_breakups": null,
    "days_without_contact": null
}}
"""
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0
            }
        },
        timeout=600
    )

    response.raise_for_status()

    data = response.json()

    return clean_json(
        data["message"]["content"]
    )

def run_prediction(features):

    prediction_result = predict_contact(**features)

    probability = prediction_result["probability"]

    prediction_result["probability_percent"] = round(
        probability * 100, 1
    )

    if probability > 0.5:
        prediction_result["result"] = "More likely to contact again"

    elif probability < 0.5:
        prediction_result["result"] = "Less likely to contact again"

    else:
        prediction_result["result"] = "Equally likely"

    return prediction_result


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/advice", methods=["POST"])
def advice():

    data = request.get_json(silent=True) or {}

    story = normalise(
        data.get("story", "")
    )

    if not story:

        return jsonify({
            "error": "Please tell me what happened."
        }), 400

    try:


        schema_analysis = ask_ollama(
            story
        )


        features = extract_features(
            story
        )

      

        missing = get_missing_features(
            features
        )


        if missing:

            questions = []

            for feature in missing:

                questions.append({

                    "feature": feature,

                    "question":
                       feature_questions[feature]

                })

            return jsonify({

                "status": "questions",

                "schema_analysis":
                    schema_analysis,

                "features":
                    features,

                "questions":
                    questions

            })
        prediction = run_prediction(
            features
        )

        return jsonify({

            "status": "complete",

            "schema_analysis":
                schema_analysis,

            "features":
                features,

            "prediction":
                prediction,

            "questions": []

        })

    except requests.exceptions.ConnectionError:

        return jsonify({

            "error":
                "SagiAI could not connect to Ollama. "
                "Make sure Ollama is running."

        }), 503

    except requests.exceptions.Timeout:

        return jsonify({

            "error":
                "Ollama took too long to respond. "
                "Please try again."

        }), 504

    except Exception as e:

        print(
            "ERROR IN /advice:",
            repr(e)
        )

        return jsonify({

            "error":
                str(e)

        }), 500



@app.route("/answer", methods=["POST"])
def answer():

    data = request.get_json(silent=True) or {}

    story = normalise(
        data.get("story", "")
    )

    if not story:

        return jsonify({
            "error": "The story is missing."
        }), 400

    answers = data.get(
        "answers",
        {}
    )

    try:


        story_features = extract_features(
            story
        )

       

        answer_features = interpret_answers(
            answers
        )

        combined_features = dict(
            story_features
        )

        previous_features = data.get("features", {})
        for key in required_features:
            if previous_features.get(key) is not None:
                combined_features[key] = previous_features[key]

        for key, value in answer_features.items():

            if key in required_features and value is not None:

                combined_features[key] = value

       

        missing = get_missing_features(
            combined_features
        )

    

        if missing:

            questions = []

            for feature in missing:

                questions.append({

                    "feature": feature,

                    "question":
                        feature_questions[feature]

                })

            return jsonify({

                "status": "questions",

                "features":
                    combined_features,

                "questions":
                    questions

            })


        schema_analysis = ask_ollama(
            story
        )


        prediction = run_prediction(
            combined_features
        )

        return jsonify({

            "status": "complete",

            "schema_analysis":
                schema_analysis,

            "features":
                combined_features,

            "prediction":
                prediction,

            "questions": []

        })

    except requests.exceptions.ConnectionError:

        return jsonify({

            "error":
                "SagiAI could not connect to Ollama. "
                "Make sure Ollama is running."

        }), 503

    except requests.exceptions.Timeout:

        return jsonify({

            "error":
                "Ollama took too long to respond."

        }), 504

    except Exception as e:

        print(
            "ERROR IN /answer:",
            repr(e)
        )

        return jsonify({

            "error":
                str(e)

        }), 500


if __name__ == "__main__":

    print()
    print("======================================")
    print("          SagiAI STARTING")
    print("======================================")
    print()
    print("Ollama model:", MODEL)
    print()
    print("Website:")
    print("http://127.0.0.1:5000")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )


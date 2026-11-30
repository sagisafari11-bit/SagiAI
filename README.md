# 💗 SagiAI — Exploring Relationship Patterns with AI

I've always been interested in understanding why people behave the way they do in relationships, why certain patterns keep repeating, and how our experiences influence the way we think and respond to others.

At some point, I thought it would be interesting to combine this curiosity with my interest in machine learning and see whether I could build something out of it. That's how SagiAI came about.

SagiAI is an experimental web application that combines a large language model with a decision tree to analyse relationship experiences, explore psychological patterns and generate predictions based on behavioural information. The interesting part is that it was inspired by real experiences, both my own and those of my friends.

## How It Works

The idea was to let users describe their experiences in their own words rather than asking them to fill out a long questionnaire.

The application then processes the story in two different ways.

### Psychological Analysis

I based this part of the application on Jeffrey Young's Schema Therapy framework, which identifies 18 early maladaptive schemas.

Using Llama 3.2, the application analyses the user's story and looks for evidence that may relate to each schema.

For each schema, the application provides:

- An evidence score between 0 and 3.
- Relevant information from the user's story.
- An explanation of how it might relate to the schema.
- Possible interpretations of the behaviour.

Rather than simply generating a response, I wanted the application to explain the reasoning behind its analysis.

### Feature Extraction and Follow-up Questions

Since a decision tree requires structured numerical inputs, I used Llama to extract nine behavioural features from the user's story, including communication frequency, response times, previous breakups and periods of no contact.

If the story does not provide enough information, the application automatically asks follow-up questions based on the missing features.

The user's answers are then interpreted and converted into numerical values for the prediction model.

### Decision Tree Prediction

I implemented a decision tree classifier using Scikit-learn to explore whether behavioural information could be used to predict future contact following a period of separation.

The model is trained on a small dataset of 25 relationship cases, combining real experiences with synthetic cases to introduce more variation in behavioural patterns and outcomes. It uses nine input features and returns a predicted outcome alongside the model's estimated probability of future contact.

I wanted to explore how a large language model could handle unstructured human experiences while a separate machine learning model performed the numerical prediction.

## Application Architecture

| Component     | Purpose                                                            |
| ------------- | ------------------------------------------------------------------ |
| Llama 3.2     | Psychological analysis and feature extraction                      |
| Ollama        | Running the language model locally                                 |
| Decision Tree | Classification and probability estimation                          |
| Flask         | Connecting the language model, prediction model and user interface |
| Pandas        | Processing and structuring data                                    |

## Running the Application

The application runs locally using Ollama and Llama 3.2. No external AI API or API key is required.

Install the Python dependencies:

`pip install flask requests pandas scikit-learn`

Install Ollama and download the model:

`ollama pull llama3.2`

With Ollama running, start the application:

`python app.py`

Open `http://127.0.0.1:5000` in your browser.

Processing time depends on the available hardware, particularly when running the language model entirely on a CPU.

## About the Project

SagiAI was a personal experiment in combining psychology, natural language processing and traditional machine learning.

The focus of this project was building the connection between these different components rather than developing a clinically validated psychological assessment or a reliable predictor of human behaviour.

The results are experimental and should be interpreted accordingly.

The psychological framework is based on:

Young, J.E., Klosko, J.S. and Weishaar, M.E. (2003). *Schema Therapy: A Practitioner's Guide*. Guilford Press.

# Text classification and evaluation

TF-IDF assigns weights to words across the training documents. Logistic regression maps these features to classes and class probabilities. Use the synthetic demo, train the model, inspect the held-out confusion matrix, and try a new sentence. Compare seeds but do not treat repeated splits as independent studies.

## Architecture

The Streamlit app delegates CSV validation to src/csv_input.py and training to src/classifier.py. The estimator and vectorizer form one scikit-learn pipeline, so vocabulary is learned only from training text. Plotly displays results and a separate PCA projection.

## Exercise

Change one setting, predict what may change, rerun the demonstration, and record your observations. Do not infer real-world performance from synthetic data.

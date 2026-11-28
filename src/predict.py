"""Generate a probability for one or more customers in a CSV file.

Example:
    python src/predict.py --model models/logistic_regression.joblib \
        --input data/new_customers.csv
"""

import argparse

import joblib
import pandas as pd

# loads a trained model and a CSV of new customers, predicts the probability of default for each customer, 
# and saves the results to a new CSV file. The output CSV will contain all original columns plus a new column 
# "default_probability" with the predicted probabilities.
# csv file name = "new_customer_predictions.csv" 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    model = joblib.load(args.model)
    customers = pd.read_csv(args.input)
    probabilities = model.predict_proba(customers)[:, 1]

    output = customers.copy()
    output["default_probability"] = probabilities
    output.to_csv("results/new_customer_predictions.csv", index=False)
    print(output[["default_probability"]].to_string(index=False))


if __name__ == "__main__":
    main()
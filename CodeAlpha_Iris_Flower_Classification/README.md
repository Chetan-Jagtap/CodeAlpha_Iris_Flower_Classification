# Iris Flower Classification | CodeAlpha Data Science Internship

**Student:** Jagtap Chetan Santosh  
**Student ID:** CA/DF1/560880  
**Domain:** Data Science  
**Batch:** 15 December 2026 to 15 January 2027  
**Task:** 1 - Iris Flower Classification

## Project overview
This project builds a supervised machine learning classifier that predicts Iris flower species (setosa, versicolor, virginica) using four measurements: sepal length, sepal width, petal length, and petal width (in centimeters).

## Required dataset
**Assigned original dataset:** https://www.kaggle.com/datasets/saurabh00007/iriscsv

The program downloads the Kaggle dataset via the exact `kagglehub.dataset_download('saurabh00007/iriscsv')` identifier provided in the assignment. The original `Iris.csv` is saved unchanged in `data/`. No alternative scikit-learn dataset or synthetic records are supplied. The first run requires an internet connection or a manually downloaded copy of `Iris.csv` in `data/`.

## Requirements
Python, Internet (first automatic download), Kagglehub, Pandas, scikit-learn, Matplotlib, Joblib.

## Installation and execution
1. Extract this ZIP into a directory.
2. Open the extracted project folder in VS Code.
3. Open **Terminal > New Terminal**.
4. Run:

```bash
python -m pip install -r requirements.txt
python iris_classification.py
```

On Windows, replace `python` with `py` if needed.

## Complete methodology
1. **Acquire:** Download the specified Kaggle dataset and locate `Iris.csv`.
2. **Inspect:** Display sample records, dimensions, missing values, and species counts.
3. **Preprocess:** Convert measurement columns to numeric values, remove incomplete or duplicate measurement records, and retain the original CSV without changes.
4. **Select features:** Use the four measurements as the input variables (`X`) and `Species` as the target (`y`). Exclude the `Id` identifier from training.
5. **Split:** Use a stratified 80% training / 20% testing split with random state 42.
6. **Train:** Fit a `StandardScaler` and `LogisticRegression` classifier in a Pipeline.
7. **Evaluate:** Calculate held-out test accuracy, precision, recall, F1-score, and confusion matrix.
8. **Visualize:** Plot petal length versus petal width, grouped by species, and generate a test confusion matrix.
9. **Predict:** Classify one new input from its four measurements.

## Files produced when you run the script
- `data/Iris.csv`: Original Kaggle CSV.
- `outputs/evaluation.txt`: Actual test metrics, calculated at runtime.
- `outputs/iris_scatter.png`: Species visualization.
- `outputs/confusion_matrix.png`: Classification results.
- `outputs/iris_model.joblib`: Saved trained model (only open if trusted).

Note: The actual accuracy cannot be reported until the Kaggle dataset has been downloaded and the script has run successfully. A single train/test split is a basic evaluation, not a guarantee of performance on new data.

## Submission requirements
- Upload complete source code to a GitHub repository called `CodeAlpha_Iris_Flower_Classification`.
- Share internship status on LinkedIn and tag `@CodeAlpha`.
- Publish a project explanation video on LinkedIn with the GitHub repository URL.
- Complete at least two tasks (or three if required by your assignment instructions).
- Submit projects only via the official WhatsApp-group submission form.
- Confirm the deadline: the supplied message says 15 January 2026, which contradicts the batch ending 15 January 2027.

See `SUBMISSION_GUIDE.md` for upload commands, LinkedIn text, and a presentation script.

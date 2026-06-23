# Industrial Equipment Sub-health Recognition

This project is the runnable code for the DataFountain industrial equipment sub-health recognition course design.

## Project structure

```text
industrial_health_ml_project/
├─ data/
│  ├─ train.csv              # put the training set here
│  ├─ test.csv               # put the test set here
│  └─ submit_sample.csv      # put the submission sample here
├─ outputs/                  # generated submissions and diagnostics
├─ src/
│  └─ train_predict.py       # main runnable script
├─ requirements.txt
├─ .gitignore
└─ README.md
```

## Environment

Python 3.8+ is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to run

Put the three CSV files into the `data/` folder:

- `train.csv`
- `test.csv`
- `submit_sample.csv`

Then run:

```bash
python src/train_predict.py
```

The script will train the ensemble model and generate:

- `outputs/submission.csv`
- `outputs/prediction_diagnostics.csv`

You can also specify custom paths:

```bash
python src/train_predict.py --train path/to/train.csv --test path/to/test.csv --sample path/to/submit_sample.csv --output-dir outputs
```

## Method summary

The training file stores four long time-series columns, corresponding to labels `0`, `1`, `2`, and `3`. The test file stores one 512-point signal segment per row. Therefore, the training series are split into sliding windows of length 512 and stride 64.

For each signal window, the code extracts:

- statistical features
- quantile features
- first-difference features
- autocorrelation features
- FFT frequency-domain features
- downsampled raw and differential waveform features

The final model is an average-probability ensemble of:

- ExtraTreesClassifier
- RandomForestClassifier
- LogisticRegression

## Notes for GitHub submission

Do not upload large data files or generated outputs unless required by the teacher. The `.gitignore` file already excludes `data/*.csv` and `outputs/*.csv`.

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WINDOW_SIZE = 512
STRIDE = 64
RANDOM_STATE = 488


def make_windows(values: np.ndarray, window_size: int = WINDOW_SIZE, stride: int = STRIDE) -> np.ndarray:
    """Split one long signal into fixed-length sliding windows."""
    if len(values) < window_size:
        raise ValueError(f"Signal length {len(values)} is shorter than window size {window_size}.")
    starts = np.arange(0, len(values) - window_size + 1, stride)
    return np.stack([values[start : start + window_size] for start in starts]).astype(np.float32)


def extract_features(windows: np.ndarray) -> np.ndarray:
    """Extract statistical, temporal and frequency-domain features from signal windows."""
    x = windows.astype(np.float64)
    diff = np.diff(x, axis=1)
    abs_x = np.abs(x)
    centered = x - x.mean(axis=1, keepdims=True)

    fft = np.abs(np.fft.rfft(centered, axis=1))[:, 1:129]
    fft_sum = fft.sum(axis=1, keepdims=True) + 1e-12
    fft_norm = fft / fft_sum
    freq = np.arange(1, 129, dtype=np.float64)

    bands = []
    for start, end in [(0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128)]:
        bands.append(fft[:, start:end].sum(axis=1) / (fft[:, :128].sum(axis=1) + 1e-12))

    autocorrs = []
    denom = (centered * centered).sum(axis=1) + 1e-12
    for lag in [1, 2, 4, 8, 16, 32, 64, 128]:
        autocorrs.append((centered[:, :-lag] * centered[:, lag:]).sum(axis=1) / denom)

    quantiles = np.quantile(
        x,
        [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
        axis=1,
    ).T
    zero_cross_rate = np.mean(np.signbit(x[:, 1:]) != np.signbit(x[:, :-1]), axis=1)
    peak_rate = np.mean((x[:, 1:-1] > x[:, :-2]) & (x[:, 1:-1] > x[:, 2:]), axis=1)

    stat_features = [
        x.mean(axis=1),
        x.std(axis=1),
        x.min(axis=1),
        x.max(axis=1),
        np.ptp(x, axis=1),
        np.sqrt(np.mean(x * x, axis=1)),
        np.mean(abs_x, axis=1),
        np.median(abs_x, axis=1),
        skew(x, axis=1, bias=False),
        kurtosis(x, axis=1, bias=False),
        diff.mean(axis=1),
        diff.std(axis=1),
        np.mean(np.abs(diff), axis=1),
        np.max(np.abs(diff), axis=1),
        zero_cross_rate,
        peak_rate,
        (fft_norm * freq).sum(axis=1),
        -(fft_norm * np.log(fft_norm + 1e-12)).sum(axis=1),
        fft.max(axis=1) / (fft.mean(axis=1) + 1e-12),
    ]

    raw_downsample = x.reshape(len(x), 64, 8).mean(axis=2)
    diff_downsample = diff[:, :448].reshape(len(x), 64, 7).mean(axis=2)

    feature_matrix = np.column_stack(
        stat_features
        + [quantiles]
        + bands
        + autocorrs
        + [fft[:, :64], raw_downsample, diff_downsample]
    )
    return np.nan_to_num(feature_matrix, copy=False).astype(np.float32)


def build_training_set(train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build labeled 512-point windows from the four class columns in train.csv."""
    x_parts = []
    y_parts = []

    for label in sorted(train_df.columns, key=int):
        values = train_df[label].dropna().to_numpy(np.float32)
        windows = make_windows(values)
        x_parts.append(windows)
        y_parts.append(np.full(len(windows), int(label), dtype=np.int32))
        print(f"class {label}: signal_length={len(values)}, windows={len(windows)}")

    return np.vstack(x_parts), np.concatenate(y_parts)


def balanced_assignment(probabilities: np.ndarray, per_class: int) -> np.ndarray:
    """Optional post-processing: force each class to have the same number of predictions."""
    slots = np.repeat(np.arange(probabilities.shape[1]), per_class)
    if len(slots) != len(probabilities):
        raise ValueError("Balanced assignment requires sample count to be divisible by class count.")
    cost = -np.log(np.clip(probabilities[:, slots], 1e-9, 1.0))
    rows, cols = linear_sum_assignment(cost)
    labels = np.empty(len(probabilities), dtype=int)
    labels[rows] = slots[cols]
    return labels


def train_and_predict(
    train_path: Path,
    test_path: Path,
    sample_path: Path,
    output_dir: Path,
    use_balanced_assignment: bool = False,
) -> None:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sample_df = pd.read_csv(sample_path)

    print("Loaded data:")
    print(f"  train:  {train_df.shape}")
    print(f"  test:   {test_df.shape}")
    print(f"  sample: {sample_df.shape}")

    train_windows, y = build_training_set(train_df)
    x_train = extract_features(train_windows)
    x_test = extract_features(test_df.drop(columns=["id"]).to_numpy(np.float32))

    print(f"Feature matrix: train={x_train.shape}, test={x_test.shape}")

    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train,
        y,
        test_size=0.22,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = [
        ExtraTreesClassifier(
            n_estimators=700,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE + 1,
        ),
        make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.5,
                max_iter=3000,
                class_weight="balanced",
                multi_class="auto",
                n_jobs=-1,
                random_state=RANDOM_STATE + 2,
            ),
        ),
    ]

    val_probs = []
    test_probs = []
    for index, model in enumerate(models, start=1):
        print(f"Training model {index}/{len(models)}: {model.__class__.__name__}")
        model.fit(x_fit, y_fit)
        current_val_prob = model.predict_proba(x_val)
        val_probs.append(current_val_prob)
        print("  holdout accuracy:", round(accuracy_score(y_val, current_val_prob.argmax(axis=1)), 5))

        model.fit(x_train, y)
        test_probs.append(model.predict_proba(x_test))

    val_prob = np.mean(val_probs, axis=0)
    val_pred = val_prob.argmax(axis=1)
    print("\nEnsemble holdout accuracy:", round(accuracy_score(y_val, val_pred), 5))
    print(classification_report(y_val, val_pred, digits=4))

    test_prob = np.mean(test_probs, axis=0)
    unconstrained_labels = test_prob.argmax(axis=1)

    if use_balanced_assignment:
        class_count = sample_df["label"].nunique()
        final_labels = balanced_assignment(test_prob, per_class=len(test_df) // class_count)
    else:
        final_labels = unconstrained_labels

    output_dir.mkdir(parents=True, exist_ok=True)

    submission = sample_df.copy()
    submission["label"] = final_labels.astype(int)
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    diagnostics = pd.DataFrame(
        {
            "id": test_df["id"].to_numpy(),
            "label": final_labels.astype(int),
            "unconstrained_label": unconstrained_labels.astype(int),
            "confidence": test_prob.max(axis=1),
        }
    )
    for class_index in range(test_prob.shape[1]):
        diagnostics[f"prob_{class_index}"] = test_prob[:, class_index]
    diagnostics_path = output_dir / "prediction_diagnostics.csv"
    diagnostics.to_csv(diagnostics_path, index=False)

    print("\nPrediction counts:")
    print(submission["label"].value_counts().sort_index().to_dict())
    print("Saved submission:", submission_path)
    print("Saved diagnostics:", diagnostics_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Industrial equipment sub-health recognition model")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"), help="Path to train.csv")
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"), help="Path to test.csv")
    parser.add_argument("--sample", type=Path, default=Path("data/submit_sample.csv"), help="Path to submit_sample.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for generated files")
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Force the final prediction to have the same count for each class. The winning run did not use this option.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_and_predict(
        train_path=args.train,
        test_path=args.test,
        sample_path=args.sample,
        output_dir=args.output_dir,
        use_balanced_assignment=args.balanced,
    )


if __name__ == "__main__":
    main()

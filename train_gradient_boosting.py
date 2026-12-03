"""Train only the Kirlika Histogram Gradient Boosting chord-prediction model."""
import argparse
from kirlika_dataset import train_and_export


def parse_args(default_output, model_title):
    parser = argparse.ArgumentParser(description=f"Train Kirlika {model_title} chord predictor on POP909.")
    parser.add_argument("--dataset_zip", required=True, help="Path to POP909.zip (the archive containing POP909/###/###.mid).")
    parser.add_argument("--output_model", default=default_output, help="Output .joblib model path.")
    parser.add_argument("--max_songs", type=int, default=None, help="Small subset for pipeline testing only.")
    parser.add_argument("--window_seconds", type=float, default=4.0)
    parser.add_argument("--stride_seconds", type=float, default=1.0)
    parser.add_argument("--min_chord_fraction", type=float, default=0.65)
    parser.add_argument("--random_state", type=int, default=42)
    return parser.parse_args()
from sklearn.ensemble import HistGradientBoostingClassifier


def main():
    args = parse_args("kirlika_gradient_boosting.joblib", "Histogram Gradient Boosting")
    model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=False, random_state=42,
        )
    train_and_export(
        model=model,
        model_name="hist_gradient_boosting",
        dataset_zip=args.dataset_zip,
        output_model=args.output_model,
        max_songs=args.max_songs,
        window_seconds=args.window_seconds,
        stride_seconds=args.stride_seconds,
        min_chord_fraction=args.min_chord_fraction,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()

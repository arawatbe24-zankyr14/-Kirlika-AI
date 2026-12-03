"""Train only the Kirlika Random Forest chord-prediction model."""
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
from sklearn.ensemble import RandomForestClassifier


def main():
    args = parse_args("kirlika_random_forest.joblib", "Random Forest")
    model = RandomForestClassifier(
            n_estimators=160, max_depth=18, min_samples_leaf=3, max_leaf_nodes=800,
            max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1,
            random_state=42,
        )
    train_and_export(
        model=model,
        model_name="random_forest",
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

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from scipy.stats import kendalltau, spearmanr
from xgboost import XGBRanker
try:
    from lightgbm import LGBMRanker
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM unavailable. Using XGBoost for LambdaRank.")

def calculate_kendall_tau(y_true, y_pred):
    tau, _ = kendalltau(y_true, y_pred)
    return tau

def calculate_spearman_correlation(y_true, y_pred):
    corr, _ = spearmanr(y_true, y_pred)
    return corr

def load_data(file_path):
    """Read one CSV file."""
    df = pd.read_csv(file_path)
    X = df[['option_probability', 'workload_probability']].values
    y = df['trigger_number'].values if 'trigger_number' in df.columns else None
    y_label = df['label'].values if 'label' in df.columns else None
    filenames = df['filename'].values if 'filename' in df.columns else None
    return X, y, y_label, filenames

def load_all_data_from_folder(folder_path):
    """Combine labeled CSV files into training data."""
    X_all, y_all, y_label_all, filenames_all = [], [], [], []
    csv_files = [f for f in os.listdir(folder_path) if f.endswith("_with_labels.csv")]

    if not csv_files:
        return np.empty((0, 2)), np.array([]), np.array([]), np.array([])

    for file_name in csv_files:
        file_path = os.path.join(folder_path, file_name)
        try:
            X, y, y_label, filenames = load_data(file_path)
            X_all.append(X)
            if y is not None:
                y_all.append(y)
            if y_label is not None:
                y_label_all.append(y_label)
            if filenames is not None:
                filenames_all.append(filenames)
        except Exception as e:
            print(f"Could not load {file_name}: {e}")

    if not X_all:
        return np.empty((0, 2)), np.array([]), np.array([]), np.array([])

    X_all = np.vstack(X_all)
    y_all = np.concatenate(y_all) if y_all else np.array([])
    y_label_all = np.concatenate(y_label_all) if y_label_all else np.array([])
    filenames_all = np.concatenate(filenames_all) if filenames_all else np.array([])

    return X_all, y_all, y_label_all, filenames_all

def get_sorted_filenames(y_pred, filenames):
    """Rank filenames by descending prediction."""
    order = np.argsort(y_pred)[::-1]
    sorted_filenames = filenames[order]
    return sorted_filenames

def train_and_save_models_for_subfolder(subfolder_path, test_size=0.2, random_state=42):
    """
    Train and save models in one directory.
    Use seed 42 and nine random seeds.
    """
    subfolder_name = os.path.basename(subfolder_path)
    print(f"\n{'='*80}")
    print(f"Processing {subfolder_name}")
    print(f"{'='*80}")

    csv_files = [f for f in os.listdir(subfolder_path) if f.endswith("_with_labels.csv")]

    if not csv_files:
        print(f"Skipping directory without labeled CSV files.")
        return False

    print(f"Found {len(csv_files)} CSV files")

    X, y, y_label, filenames = load_all_data_from_folder(subfolder_path)

    if len(X) == 0 or len(y) == 0:
        print(f"Skipping missing data or target variable.")
        return False

    print(f"Dataset statistics")
    print(f"Samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Target range: [{y.min():.2f}, {y.max():.2f}]")

    model_dir = os.path.join(subfolder_path, "trained_models")
    os.makedirs(model_dir, exist_ok=True)

    # -------------------------------------------------------------
    # -------------------------------------------------------------
    fixed_seed = 42
    np.random.seed(None)
    additional_seeds = np.random.randint(0, 100000, size=9).tolist()
    experiment_seeds = [fixed_seed] + additional_seeds

    seeds_df = pd.DataFrame({
        'Index': range(len(experiment_seeds)),
        'Seed_Value': experiment_seeds,
        'Type': ['Default' if s == 42 else 'Random' for s in experiment_seeds]
    })
    seeds_path = os.path.join(model_dir, "seeds_info.csv")
    seeds_df.to_csv(seeds_path, index=False)
    print(f"Saved experiment seeds to {seeds_path}")
    # -------------------------------------------------------------

    results = []

    for i, current_seed in enumerate(experiment_seeds):
        print(f"Run {i}, seed {current_seed}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=current_seed
        )

        if LIGHTGBM_AVAILABLE:
            y_train_ranks = np.argsort(np.argsort(-y_train))
            y_test_ranks = np.argsort(np.argsort(-y_test))
        else:
            y_train_ranks = y_train
            y_test_ranks = y_test

        current_models = {
            f"LinearRegression_{i}": LinearRegression(),
            f"XGBoostRanker_{i}": XGBRanker(
                objective="rank:ndcg",
                learning_rate=0.1,
                n_estimators=100,
                max_depth=6,
                ndcg_exp_gain=False,
                random_state=current_seed
            )
        }

        if LIGHTGBM_AVAILABLE:
            current_models[f"LambdaRank_{i}"] = LGBMRanker(
                objective="lambdarank",
                learning_rate=0.1,
                n_estimators=100,
                max_depth=6,
                num_leaves=31,
                random_state=current_seed
            )
        else:
            current_models[f"LambdaRank_{i}"] = XGBRanker(
                objective="rank:pairwise",
                learning_rate=0.1,
                n_estimators=100,
                max_depth=6,
                random_state=current_seed
            )

        for model_name, model in current_models.items():
            try:
                base_type = model_name.split('_')[0]

                if base_type in ["XGBoostRanker", "LambdaRank"]:
                    group_train = [len(y_train)]
                    if LIGHTGBM_AVAILABLE and base_type == "LambdaRank":
                        model.fit(X_train, y_train_ranks, group=group_train)
                    else:
                        model.fit(X_train, y_train, group=group_train)
                else:
                    model.fit(X_train, y_train)

                y_pred = model.predict(X_test)

                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                kendall = calculate_kendall_tau(y_test, y_pred)
                spearman = calculate_spearman_correlation(y_test, y_pred)



                model_path = os.path.join(model_dir, f"{model_name}.pkl")
                joblib.dump(model, model_path)

                results.append({
                    'Model': model_name,
                    'Seed_Index': i,
                    'Seed_Value': current_seed,
                    'MSE': mse,
                    'MAE': mae,
                    'R2_Score': r2,
                    'Kendall_Tau': kendall,
                    'Spearman_Corr': spearman
                })

            except Exception as e:
                print(f"{model_name} failed: {e}")

    if results:
        results_df = pd.DataFrame(results)
        results_path = os.path.join(model_dir, "model_evaluation.csv")
        results_df.to_csv(results_path, index=False)
        print(f"Saved evaluations to {results_path}")

    dataset_info = {
        'subfolder': subfolder_name,
        'total_samples': len(X),
        'num_seeds': len(experiment_seeds),
        'seeds': experiment_seeds,
        'num_csv_files': len(csv_files),
        'features': ['option_probability', 'workload_probability'],
        'target': 'trigger_number'
    }

    info_path = os.path.join(model_dir, "dataset_info.txt")
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write(f"Dataset information - {subfolder_name}\n")
        f.write("="*50 + "\n")
        for key, value in dataset_info.items():
            f.write(f"{key}: {value}\n")

    print(f"Finished training {subfolder_name}")
    return True

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def predict_with_models_for_subfolder(subfolder_path, random_repeats=10):
    """
    Predict each CSV file with models trained using multiple seeds.
    """
    subfolder_name = os.path.basename(subfolder_path)
    print(f"\n{'='*80}")
    print(f"Predicting {subfolder_name}")
    print(f"{'='*80}")

    model_dir = os.path.join(subfolder_path, "trained_models")
    if not os.path.exists(model_dir):
        print(f"Missing model directory: {model_dir}")
        return False

    # -------------------------------------------------------------
    # -------------------------------------------------------------
    seeds_path = os.path.join(model_dir, "seeds_info.csv")
    experiment_seeds = []

    if os.path.exists(seeds_path):
        seeds_df = pd.read_csv(seeds_path)
        experiment_seeds = seeds_df['Seed_Value'].tolist()
        print(f"Loaded {len(experiment_seeds)} seeds")
    else:
        print(f"Missing seeds_info.csv. Using seed 42, which may differ from training.")
        experiment_seeds = [42]
    # -------------------------------------------------------------

    model_files = [f for f in os.listdir(model_dir) if f.endswith(".pkl")]
    if not model_files:
        print(f"No model files found")
        return False

    models = {}
    print(f"Loading models")
    for model_file in model_files:
        model_name = model_file.replace(".pkl", "")
        model_path = os.path.join(model_dir, model_file)
        try:
            models[model_name] = joblib.load(model_path)
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")

    print(f"Loaded {len(models)} models")

    csv_files = [f for f in os.listdir(subfolder_path) if f.endswith("_with_labels.csv")]
    if not csv_files:
        print(f"No labeled CSV files found")
        return False

    output_dir = os.path.join(subfolder_path, "filename_rankings")
    os.makedirs(output_dir, exist_ok=True)

    success_count = 0

    for csv_file in csv_files:

        print(f"Processing {csv_file}")
        file_path = os.path.join(subfolder_path, csv_file)

        try:
            X, y_true, y_label, filenames = load_data(file_path)
            if len(X) == 0: continue

            ranking_results = {}

            for model_name, model in models.items():
                try:
                    y_pred = model.predict(X)
                    sorted_fns = get_sorted_filenames(y_pred, filenames)
                    ranking_results[model_name] = sorted_fns
                except Exception as e:
                    print(f"Prediction failed for {model_name}: {e}")

            for i, seed in enumerate(experiment_seeds):
                np.random.seed(seed)
                y_pred_random = np.random.rand(len(filenames))
                sorted_fns_random = get_sorted_filenames(y_pred_random, filenames)
                ranking_results[f"RandomSelection_{i}"] = sorted_fns_random

            np.random.seed(None)

            if ranking_results:
                csv_name = csv_file.replace(".csv", "")
                output_subdir = os.path.join(output_dir, csv_name)
                os.makedirs(output_subdir, exist_ok=True)

                output_df = pd.DataFrame(ranking_results)

                cols = output_df.columns.tolist()
                cols.sort(key=lambda x: (x.split('_')[-1], x))
                output_df = output_df[cols]

                output_df.index = range(1, len(output_df) + 1)
                output_df.index.name = 'Rank'

                output_path = os.path.join(output_subdir, "filename_rankings.csv")
                output_df.to_csv(output_path, index=False)

                if os.path.exists(seeds_path):
                    import shutil
                    shutil.copy(seeds_path, os.path.join(output_subdir, "seeds_info.csv"))

                print(f"Saved results to {output_path}")
                success_count += 1

        except Exception as e:
            print(f"Processing failed: {e}")
            import traceback
            traceback.print_exc()

    print(f"Predicted {success_count}/{len(csv_files)} files")
    return True

def train_all_subfolders(root_dir, test_size=0.2, random_state=42):
    """
    Train models for each subdirectory.
    """
    print(f"\n{'#'*80}")
    print(f"Batch training")
    print(f"{'#'*80}")
    print(f"Root: {root_dir}")

    subfolders = [f for f in os.listdir(root_dir)
                  if os.path.isdir(os.path.join(root_dir, f)) and not f.startswith('.')]

    if not subfolders:
        print("No subdirectories found")
        return

    print(f"Found {len(subfolders)} directories: {subfolders}")

    success_count = 0

    for subfolder in subfolders:
        subfolder_path = os.path.join(root_dir, subfolder)
        if train_and_save_models_for_subfolder(subfolder_path, test_size, random_state):
            success_count += 1

    print(f"\n{'#'*80}")
    print(f"Training complete")
    print(f"{'#'*80}")
    print(f"Trained {success_count}/{len(subfolders)} directories")

def predict_all_subfolders(root_dir, random_repeats=10):
    """
    Predict each subdirectory.
    """
    print(f"\n{'#'*80}")
    print(f"Batch prediction")
    print(f"{'#'*80}")
    print(f"Root: {root_dir}")

    subfolders = [f for f in os.listdir(root_dir)
                  if os.path.isdir(os.path.join(root_dir, f)) and not f.startswith('.')]

    if not subfolders:
        print("No subdirectories found")
        return

    print(f"Found {len(subfolders)} directories: {subfolders}")

    success_count = 0

    for subfolder in subfolders:
        subfolder_path = os.path.join(root_dir, subfolder)
        if predict_with_models_for_subfolder(subfolder_path, random_repeats):
            success_count += 1

    print(f"\n{'#'*80}")
    print(f"Prediction complete")
    print(f"{'#'*80}")
    print(f"Predicted {success_count}/{len(subfolders)} directories")

def main():
    """Train or rank workloads with LambdaRank, linear regression, and XGBoost Ranker."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Train LTR models on *_with_labels.csv and write filename rankings."
    )
    parser.add_argument(
        "--root-dir",
        required=True,
        help="Directory of version folders, each containing *_with_labels.csv",
    )
    parser.add_argument(
        "--mode",
        choices=("train", "predict", "both"),
        default="both",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-repeats", type=int, default=10)
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        train_all_subfolders(args.root_dir, test_size=args.test_size, random_state=args.seed)
    if args.mode in ("predict", "both"):
        predict_all_subfolders(args.root_dir, random_repeats=args.random_repeats)

if __name__ == "__main__":
    main()

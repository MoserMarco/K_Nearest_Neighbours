from sklearn.model_selection import train_test_split
from Strategies.DataPreprocessorStrategies.BaseDataPreprocessorStrategy import BaseDataPreprocessorStrategy

class SingleSplitPreprocessorStrategy(BaseDataPreprocessorStrategy):
    """
    Concrete Strategy: takes a dictionary of datasets and creates a single Train/Test split
    for each dataset based on specified sample limits and test size.
    """

    def __init__(self, test_size: float = 0.2, sample_limit: int = None):
        self.test_size = test_size
        self.sample_limit = sample_limit

    def prepocess_data(self, datasets: dict) -> dict:
        """
        Processes each dataset in the dictionary by applying an optional sample limit
        and performing a single train/test split.

        Args:
            datasets (dict): Dictionary formatted as {"dataset_name": {"predictors": X, "targets": y}}.

        Returns:
            dict: Flat structured dictionary containing train and test predictors/targets
                  keyed by '{dataset_name}_size_{limit}_test_{test_size}'.
        """
        train_dict = {}
        test_dict = {}

        for dataset_name, data in datasets.items():
            X = data["predictors"]
            y = data["targets"]

            # Apply sample limit if provided
            if self.sample_limit:
                X = X[:self.sample_limit]
                y = y[:self.sample_limit]

            # Perform train/test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=self.test_size,
                random_state=42
            )

            key_name = f"{dataset_name}_size_{self.sample_limit or 'full'}_test_{self.test_size}"

            train_dict[key_name] = {"predictors": X_train, "targets": y_train}
            test_dict[key_name] = {"predictors": X_test, "targets": y_test}

        return {
            "train": train_dict,
            "test": test_dict,
        }

class MultiSplitPreprocessorStrategy(BaseDataPreprocessorStrategy):
    """
    Concrete Strategy: takes a dictionary of datasets and creates multiple Train/Test splits
    for each dataset across different sample limits and test sizes.
    """

    def __init__(self, sample_limits: list = None, test_sizes: list = None):
        self.sample_limits = (
            sample_limits if isinstance(sample_limits, list) else [sample_limits]
        )
        self.test_sizes = (
            test_sizes if isinstance(test_sizes, list) else [test_sizes]
        )

    def prepocess_data(self, datasets: dict) -> dict:
        """
        Processes each dataset by iterating through multiple sample limits
        and test sizes, generating a flat dictionary of splits.

        Args:
            datasets (dict): Dictionary formatted as {"dataset_name": {"predictors": X, "targets": y}}.

        Returns:
            dict: Flat dictionaries containing multi-split train and test configurations
                  keyed by '{dataset_name}_size_{limit}_test_{test_size}'.
        """
        train_dict = {}
        test_dict = {}

        for dataset_name, data in datasets.items():
            X_full = data["predictors"]
            y_full = data["targets"]

            for limit in self.sample_limits:
                # Handle subset extraction based on current sample limit
                if limit:
                    X_sub = X_full[:limit]
                    y_sub = y_full[:limit]
                    label_limit = f"size_{limit}"
                else:
                    X_sub = X_full
                    y_sub = y_full
                    label_limit = "size_full"

                for test_size in self.test_sizes:
                    key_name = f"{dataset_name}_{label_limit}_test_{test_size}"

                    # Perform train/test split for each combination
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_sub, y_sub,
                        test_size=test_size,
                        random_state=42
                    )

                    train_dict[key_name] = {"predictors": X_train, "targets": y_train}
                    test_dict[key_name] = {"predictors": X_test, "targets": y_test}

        return {
            "train": train_dict,
            "test": test_dict,
        }
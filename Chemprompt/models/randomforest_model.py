from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.multioutput import MultiOutputClassifier

from Chemprompt.models.sklearn_model import ScikitLearnModel

# python summarize_5_1_results.py \
#   --result-root "../5.1 Incorporating Descriptors Enhances Prompt Representation/result/full_descriptors_split_models_no_duplication" \
#   --output-dir "../5.1 Incorporating Descriptors Enhances Prompt Representation/result/full_descriptors_split_models_no_duplication/summary"

class RandomForestModel(ScikitLearnModel):
    def __init__(
        self,
        model_type="classification",
        fold=5,
        metric_names=None,
        save_dir=None,
        n_estimators=500,
        max_depth=None,
        n_jobs=-1,
        split_method="kfold",
        random_seed=2025,
        **kwargs,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.n_jobs = n_jobs
        self.kwargs = kwargs
        super().__init__(
            model_type=model_type,
            fold=fold,
            metric_names=metric_names,
            save_dir=save_dir,
            split_method=split_method,
            random_seed=random_seed,
        )

    def _default_model(self, model_type):
        common = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "n_jobs": self.n_jobs,
            "random_state": self.random_seed if hasattr(self, "random_seed") else 2025,
            **self.kwargs,
        }
        if model_type == "classification":
            return RandomForestClassifier(**common)
        if model_type == "multilabel":
            return MultiOutputClassifier(RandomForestClassifier(**common))
        if model_type == "regression":
            return RandomForestRegressor(**common)
        raise ValueError(f"Unsupported model type: {model_type}")

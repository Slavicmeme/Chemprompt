from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor

from Chemprompt.models.sklearn_model import ScikitLearnModel


class XGBoostModel(ScikitLearnModel):
    def __init__(
        self,
        model_type="classification",
        fold=5,
        metric_names=None,
        save_dir=None,
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        n_jobs=-1,
        split_method="kfold",
        random_seed=2025,
        **kwargs,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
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
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "XGBoostModel requires the xgboost package. Install it with `pip install xgboost`."
            ) from exc

        common = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "n_jobs": self.n_jobs,
            "random_state": self.random_seed if hasattr(self, "random_seed") else 2025,
            **self.kwargs,
        }
        if model_type == "classification":
            return XGBClassifier(eval_metric="logloss", **common)
        if model_type == "multilabel":
            return MultiOutputClassifier(XGBClassifier(eval_metric="logloss", **common))
        if model_type == "regression":
            return XGBRegressor(objective="reg:squarederror", **common)
        if model_type == "multiregression":
            return MultiOutputRegressor(XGBRegressor(objective="reg:squarederror", **common))
        raise ValueError(f"Unsupported model type: {model_type}")

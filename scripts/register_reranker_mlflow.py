import mlflow
import pandas as pd
from mlflow import artifacts
from mlflow.pyfunc import PythonModel
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pathlib import Path
from sentence_transformers import CrossEncoder


TRACKING_URI = "http://localhost:5000"
RUN_ID = "d40343986f8649cf893923cb409f43b8"
REGISTERED_MODEL_NAME = "MaintiDoc-Reranker"

ROOT_DIR = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = ROOT_DIR / "models" / "mlflow_registry_source"


class MaintiDocReranker(PythonModel):

    def load_context(self, context):
        self.model = CrossEncoder(
            context.artifacts["reranker"],
            device="cpu",
            max_length=512,
        )

    def predict(self, context, model_input, params=None):
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)

        required_columns = {"question", "passage"}

        if not required_columns.issubset(model_input.columns):
            raise ValueError(
                "Les colonnes 'question' et 'passage' sont obligatoires."
            )

        pairs = list(
            zip(
                model_input["question"].astype(str),
                model_input["passage"].astype(str),
            )
        )

        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        return pd.DataFrame({"score": scores})


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    run = client.get_run(RUN_ID)

    if run.info.status != "FINISHED":
        raise RuntimeError("Le run source n'est pas terminé.")

    existing = client.search_registered_models(
        filter_string=f"name = '{REGISTERED_MODEL_NAME}'"
    )

    if existing:
        raise RuntimeError(
            f"Le modèle {REGISTERED_MODEL_NAME} existe déjà."
        )

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    print("Téléchargement des artefacts du run existant...")

    model_path = artifacts.download_artifacts(
        run_id=RUN_ID,
        artifact_path="reranker",
        dst_path=str(DOWNLOAD_DIR),
        tracking_uri=TRACKING_URI,
    )

    model_path = Path(model_path)

    if not (model_path / "config.json").exists():
        raise FileNotFoundError("config.json absent des artefacts.")

    if not (model_path / "model.safetensors").exists():
        raise FileNotFoundError("model.safetensors absent des artefacts.")

    print("Artefacts vérifiés :", model_path)

    input_example = pd.DataFrame({
        "question": [
            "Quelle est la procédure de maintenance ?",
        ],
        "passage": [
            "Consulter le manuel de maintenance avant toute intervention.",
        ],
    })

    model = MaintiDocReranker()
    model.load_context(
        type(
            "Context",
            (),
            {"artifacts": {"reranker": str(model_path)}},
        )()
    )

    prediction = model.predict(None, input_example)

    signature = infer_signature(input_example, prediction)

    print("Prédiction de contrôle :", prediction.to_dict(orient="records"))

    with mlflow.start_run(run_name="reranker-registry-registration") as registration_run:
        model_info = mlflow.pyfunc.log_model(
            name="maintidoc_reranker",
            python_model=MaintiDocReranker(),
            artifacts={"reranker": str(model_path)},
            signature=signature,
            input_example=input_example,
            pip_requirements=[
                f"mlflow=={mlflow.__version__}",
                f"sentence-transformers==6.3.0",
                f"torch=={__import__('torch').__version__.split('+')[0]}",
                f"pandas=={pd.__version__}",
            ],
            registered_model_name=REGISTERED_MODEL_NAME,
            tags={
                "project": "MaintiDoc",
                "task": "reranker",
                "source_run_id": RUN_ID,
                "source_model": "BAAI/bge-reranker-v2-m3",
            },
            await_registration_for=300,
        )

        print("Run d'enregistrement :", registration_run.info.run_id)

    print("\n========== REGISTRY ==========")
    print("Modèle :", model_info.registered_model_name)
    print("Model URI :", model_info.model_uri)

    versions = client.search_model_versions(
        filter_string=f"name = '{REGISTERED_MODEL_NAME}'"
    )

    for version in versions:
        print("Version :", version.version)
        print("Statut :", version.status)
        print("Run source :", version.run_id)

    print("\nEnregistrement terminé.")


if __name__ == "__main__":
    main()

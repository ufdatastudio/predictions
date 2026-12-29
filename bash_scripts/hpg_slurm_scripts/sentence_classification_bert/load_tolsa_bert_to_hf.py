from pathlib import Path
from huggingface_hub import HfApi

api = HfApi(token="")

REPO_ID = "djbrinkley97/tolsa-bert"

BASE_DIR = Path(
    "../../../data/classification_results/tolsa/"
    "tolsa_naacl_2026_2027_main_columns_v1_2026-12-28"
)

api.create_repo(
    repo_id=REPO_ID,
    repo_type="model",
    private=True,
    exist_ok=True,
)

for seed in [3, 7, 33]:
    model_dir = (
        BASE_DIR
        / f"seed{seed}"
        / "in_domain"
        / "bert-large-cased"
        / "tolsa-bert"
    )

    print(f"Uploading seed {seed}...")

    api.upload_folder(
        folder_path=str(model_dir),
        path_in_repo=f"seed{seed}",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message=f"Upload TOLSA-BERT seed {seed}",
    )

print("All three TOLSA-BERT models uploaded successfully.")

from azure.ai.ml import MLClient, command, Input
from azure.identity import DefaultAzureCredential
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Job
import os

# -----------------------------
# 1️⃣ Connect to your workspace
# -----------------------------
ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id="eba44da4-5560-4f41-afef-e615f700844b",  # 🔑 replace 
    resource_group_name="rg-dp100",
    workspace_name="mlws-dp100"
)

# -----------------------------
# 2️⃣ Define the training job
# -----------------------------
job = command(
    code="./",                                  # your code folder (current directory)
    command="python heart_hyperparam.py --heart_data ${{inputs.heart_data}} --n_estimators ${{inputs.n_estimators}}",    # command to run inside the environment
    inputs={
        "heart_data": Input(type=AssetTypes.URI_FILE, path="azureml:heart_data:1"),  "n_estimators": 100
    },
    environment="azureml:heart-env:1",          # existing environment
    compute="aml-cluster",                      # existing compute target
    display_name="heart-classification-RandomForest",
    description="Hyperparameter tunning heart disease classification model using Azure ML SDK v2",
    experiment_name="heart_experiment-ensemblelearning-RandomForest",
    tags={"model_type": "RandomForest", "author": "aysha_talat"},  # 🔑 replace with your name
)

# -----------------------------
# 3️⃣ Submit the job
# -----------------------------
returned_job = ml_client.jobs.create_or_update(job)

# -----------------------------
# 4️⃣ Print job info
# -----------------------------
print(f"Job submitted successfully! Job name: {returned_job.name}")
aml_url = returned_job.studio_url
print("Monitor your job at", aml_url)
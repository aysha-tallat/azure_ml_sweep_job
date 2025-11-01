from azure.ai.ml import MLClient, command, Input
from azure.ai.ml.sweep import Choice
from azure.identity import DefaultAzureCredential

# 🔹 Connect to your workspace
ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id="eba44da4-5560-4f41-afef-e615f700844b",
    resource_group_name="rg-dp100",
    workspace_name="mlws-dp100",
)

# 🔹 Reuse the same job definition from submit_customlog.py
base_job = command(
    code="./",
    command="python heart_hyperparam.py --heart_data ${{inputs.heart_data}} --n_estimators ${{inputs.n_estimators}}",
    environment="azureml:heart-env:1",
    compute="aml-cluster",
    display_name="heart-classification-RandomForest",
    inputs={
        "heart_data": Input(type="uri_file", path="azureml:heart_data:1"),
        "n_estimators": Choice(values=[50, 100, 150, 200]),
    }
)

# 🔹 Turn it into a sweep job
sweep_job = base_job.sweep(
    sampling_algorithm="grid",
    primary_metric="training_accuracy_score",
    goal="Maximize",
)

sweep_job.experiment_name = "sweep-heart-experiment"
sweep_job.set_limits(max_total_trials=4, max_concurrent_trials=2, timeout=7200)

# 🔹 Submit sweep
returned_sweep_job = ml_client.jobs.create_or_update(sweep_job)
print("✅ Sweep job submitted successfully!")
print("Monitor here:", returned_sweep_job.studio_url)
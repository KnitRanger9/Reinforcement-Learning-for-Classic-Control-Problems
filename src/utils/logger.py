import wandb
import time

class Logger:
    def __init__(self, project_name, run_name, config):
        # Append timestamp to the run name to ensure uniqueness
        unique_run_name = f"{run_name}_{int(time.time())}"
        wandb.init(project=project_name, name=unique_run_name, config=config)

    def log(self, metrics, step):
        wandb.log(metrics, step=step)

    def finish(self):
        wandb.finish()


import json
from pathlib import Path


class MarineModelEvaluation:

    def __init__(self, backup_path=None):

        if backup_path is None:
            project_root = Path(__file__).resolve().parents[1]
            backup_path = (
                project_root / "evaluation" / "evaluation_results.json"
            )

        self.backup_path = Path(backup_path)

        with open(self.backup_path, "r") as f:
            self.results = json.load(f)

    def get_scores(self):
        return self.results

    def get_best_model(self):
        return max(self.results, key=self.results.get)

    def get_summary(self):
        return {
            "model_count": len(self.results),
            "scores": self.results,
            "highest_recorded_score": self.get_best_model()
        }

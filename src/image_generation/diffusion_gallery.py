
import os
import re
from pathlib import Path
from PIL import Image


class DiffusionGallery:

    def __init__(self, samples_dir=None):

        if samples_dir is None:
            project_root = Path(__file__).resolve().parents[2]
            samples_dir = project_root / "assets" / "diffusion_samples"

        self.samples_dir = Path(samples_dir)

        if not self.samples_dir.exists():
            raise FileNotFoundError(
                f"Diffusion samples directory not found: {self.samples_dir}"
            )

        self.samples = self._load_metadata()

    def _load_metadata(self):

        samples = []

        for path in sorted(self.samples_dir.glob("*.png")):

            match = re.fullmatch(
                r"p(\d+)_g([\d.]+)_s(\d+)",
                path.stem
            )

            if not match:
                continue

            prompt_id, guidance, steps = match.groups()

            samples.append({
                "filename": path.name,
                "path": str(path),
                "prompt_id": int(prompt_id),
                "guidance_scale": float(guidance),
                "sampling_steps": int(steps)
            })

        return samples

    def list_samples(self):

        return self.samples

    def load_sample(self, filename):

        path = self.samples_dir / filename

        if not path.exists() or path.suffix.lower() != ".png":
            raise FileNotFoundError(f"Sample not found: {filename}")

        return Image.open(path).convert("RGB")

    def filter_samples(
        self,
        prompt_id=None,
        guidance_scale=None,
        sampling_steps=None
    ):

        results = self.samples

        if prompt_id is not None:
            results = [
                x for x in results
                if x["prompt_id"] == prompt_id
            ]

        if guidance_scale is not None:
            results = [
                x for x in results
                if x["guidance_scale"] == guidance_scale
            ]

        if sampling_steps is not None:
            results = [
                x for x in results
                if x["sampling_steps"] == sampling_steps
            ]

        return results

    def get_settings_summary(self):

        return {
            "total_samples": len(self.samples),
            "prompt_ids": sorted(set(
                x["prompt_id"] for x in self.samples
            )),
            "guidance_scales": sorted(set(
                x["guidance_scale"] for x in self.samples
            )),
            "sampling_steps": sorted(set(
                x["sampling_steps"] for x in self.samples
            ))
        }

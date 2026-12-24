"""Project-local experiment/run management and structured metric logging."""
from __future__ import annotations

import json
import math
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


class ExperimentError(ValueError):
    """Raised when an experiment operation violates the run contract."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _slug(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExperimentError(f"{field} must be a non-empty string.")
    value = value.strip().lower()
    if "/" in value or "\\" in value or value in {".", ".."}:
        raise ExperimentError(f"{field} must be a single safe name, not a path.")
    value = re.sub(r"[^a-z0-9_-]+", "-", value).strip("-_")
    if not value:
        raise ExperimentError(f"{field} must contain letters or numbers.")
    return value[:64]


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ExperimentError("Non-finite floats cannot be written to JSON.")
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ExperimentError("JSON object keys must be strings.")
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    raise ExperimentError(f"Unsupported metadata value: {type(value).__name__}")


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


class ExperimentRun:
    """A single isolated experiment run stored beneath the project root."""

    def __init__(self, project_root: Path, run_dir: Path):
        self.project_root = project_root.resolve()
        self.run_dir = run_dir.resolve()
        self._metadata_path = self.run_dir / "run_metadata.json"
        self._metrics_path = self.run_dir / "logs" / "metrics.jsonl"
        self._events_path = self.run_dir / "logs" / "events.jsonl"

    @classmethod
    def create(
        cls,
        project_root: str | Path,
        experiment_name: str,
        config: Mapping[str, Any],
        *,
        run_name: str | None = None,
        reproducibility_manifest: Mapping[str, Any] | None = None,
    ) -> "ExperimentRun":
        root = Path(project_root).resolve()
        if not root.is_dir():
            raise ExperimentError(f"Project root does not exist: {root}")
        if not isinstance(config, Mapping):
            raise ExperimentError("config must be a mapping.")
        exp_slug = _slug(experiment_name, "experiment_name")
        safe_config = _json_safe(config)
        safe_repro = _json_safe(reproducibility_manifest) if reproducibility_manifest is not None else None

        experiment_dir = root / "outputs" / "experiments" / exp_slug
        experiment_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        run_id = f"{timestamp}_{uuid.uuid4().hex[:8]}"
        run_dir = experiment_dir / run_id
        try:
            run_dir.mkdir(parents=False, exist_ok=False)
            for folder in ("logs", "checkpoints", "artifacts", "evaluation"):
                (run_dir / folder).mkdir()
            metadata = {
                "schema_version": 1,
                "run_id": run_id,
                "experiment_name": exp_slug,
                "run_name": run_name,
                "status": "running",
                "created_at": _utc_now(),
                "updated_at": _utc_now(),
                "project_root_name": root.name,
                "config_file": "config_snapshot.json",
                "reproducibility_manifest_included": safe_repro is not None,
            }
            _atomic_json_write(run_dir / "config_snapshot.json", safe_config)
            if safe_repro is not None:
                _atomic_json_write(run_dir / "reproducibility_snapshot.json", safe_repro)
            _atomic_json_write(run_dir / "run_metadata.json", metadata)
        except Exception:
            if run_dir.exists():
                shutil.rmtree(run_dir, ignore_errors=True)
            raise
        instance = cls(root, run_dir)
        instance.log_event("run_created", {"experiment_name": exp_slug})
        return instance

    @classmethod
    def resume(
        cls,
        project_root: str | Path,
        experiment_name: str,
        run_id: str,
        *,
        config: Mapping[str, Any] | None = None,
    ) -> "ExperimentRun":
        """Reopen an interrupted run after validating its identity and config."""
        root = Path(project_root).resolve()

        if not root.is_dir():
            raise ExperimentError(f"Project root does not exist: {root}")

        exp_slug = _slug(experiment_name, "experiment_name")

        if (
            not isinstance(run_id, str)
            or not run_id.strip()
            or Path(run_id).name != run_id
            or run_id in {".", ".."}
        ):
            raise ExperimentError("run_id must be a safe directory name.")

        experiment_dir = (root / "outputs" / "experiments" / exp_slug).resolve()
        run_dir = (experiment_dir / run_id).resolve()

        try:
            run_dir.relative_to(experiment_dir)
        except ValueError as exc:
            raise ExperimentError("Run directory is outside the experiment directory.") from exc

        if not run_dir.is_dir():
            raise ExperimentError(f"Experiment run does not exist: {run_dir}")

        instance = cls(root, run_dir)

        if not instance._metadata_path.is_file():
            raise ExperimentError("Run metadata is missing.")

        try:
            metadata = json.loads(
                instance._metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ExperimentError("Run metadata is invalid or unreadable.") from exc

        if not isinstance(metadata, dict):
            raise ExperimentError("Run metadata must contain a JSON object.")

        if metadata.get("run_id") != run_id:
            raise ExperimentError("Run ID does not match its metadata.")

        if metadata.get("experiment_name") != exp_slug:
            raise ExperimentError("Experiment name does not match its metadata.")

        if metadata.get("project_root_name") != root.name:
            raise ExperimentError("Project root does not match the original run.")

        if metadata.get("status") != "interrupted":
            raise ExperimentError(
                "Only interrupted runs can be resumed. "
                "Running, completed, and failed runs cannot be reopened."
            )

        required_paths = (
            instance.run_dir / "config_snapshot.json",
            instance.run_dir / "logs",
            instance.run_dir / "checkpoints",
            instance.run_dir / "artifacts",
            instance.run_dir / "evaluation",
        )

        if not all(path.exists() for path in required_paths):
            raise ExperimentError("The experiment run structure is incomplete.")

        if config is not None:
            if not isinstance(config, Mapping):
                raise ExperimentError("config must be a mapping.")

            try:
                saved_config = json.loads(
                    (instance.run_dir / "config_snapshot.json").read_text(
                        encoding="utf-8"
                    )
                )
                requested_config = _json_safe(config)
            except (OSError, json.JSONDecodeError) as exc:
                raise ExperimentError("Could not validate the saved configuration.") from exc

            if saved_config != requested_config:
                raise ExperimentError(
                    "Resume configuration does not match the original run."
                )

        metadata["status"] = "running"
        metadata["updated_at"] = _utc_now()
        metadata["resume_count"] = metadata.get("resume_count", 0) + 1
        metadata.pop("summary", None)

        _atomic_json_write(instance._metadata_path, metadata)

        instance.log_event(
            "run_resumed",
            {"resume_count": metadata["resume_count"]},
        )

        return instance


    def recover_after_crash(
        self,
        *,
        confirm_process_stopped: bool = False,
        reason: str,
    ) -> None:
        """Explicitly mark a stale running run as interrupted after a crash.

        The caller must independently verify that the original training
        process has stopped. This method deliberately does not infer staleness
        from timestamps or attempt unsafe process-liveness guesses.
        """
        if confirm_process_stopped is not True:
            raise ExperimentError(
                "Recovery requires confirm_process_stopped=True after verifying "
                "that the original training process has stopped."
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ExperimentError("reason must be a non-empty string.")

        if not self._metadata_path.is_file():
            raise ExperimentError("Run metadata is missing.")
        try:
            metadata = json.loads(
                self._metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ExperimentError("Run metadata is invalid or unreadable.") from exc

        if not isinstance(metadata, dict):
            raise ExperimentError("Run metadata must contain a JSON object.")
        if metadata.get("status") != "running":
            raise ExperimentError(
                "Only a run currently marked running can be recovered."
            )

        metadata["status"] = "interrupted"
        metadata["updated_at"] = _utc_now()
        metadata["recovery"] = {
            "method": "explicit_operator_confirmation",
            "reason": reason.strip(),
            "confirmed_process_stopped": True,
            "recovered_at": _utc_now(),
        }
        _atomic_json_write(self._metadata_path, metadata)

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    @property
    def path(self) -> Path:
        return self.run_dir

    @property
    def relative_path(self) -> str:
        return self.run_dir.relative_to(self.project_root).as_posix()

    def _ensure_running(self) -> dict[str, Any]:
        if not self._metadata_path.is_file():
            raise ExperimentError("Run metadata is missing.")
        metadata = json.loads(self._metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "running":
            raise ExperimentError("This run has already been finalized.")
        return metadata

    def log_metrics(self, metrics: Mapping[str, int | float], *, step: int | None = None) -> None:
        """Append one JSONL record; metric values must be finite numbers."""
        self._ensure_running()
        if not isinstance(metrics, Mapping) or not metrics:
            raise ExperimentError("metrics must be a non-empty mapping.")
        if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 0):
            raise ExperimentError("step must be a non-negative integer or None.")
        clean = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or not key.strip():
                raise ExperimentError("Metric names must be non-empty strings.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ExperimentError(f"Metric '{key}' must be an integer or float.")
            if not math.isfinite(float(value)):
                raise ExperimentError(f"Metric '{key}' must be finite.")
            clean[key] = value
        record = {"timestamp": _utc_now(), "step": step, "metrics": clean}
        with self._metrics_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    def log_event(self, event: str, details: Mapping[str, Any] | None = None) -> None:
        """Append a structured lifecycle/event record."""
        self._ensure_running()
        if not isinstance(event, str) or not event.strip():
            raise ExperimentError("event must be a non-empty string.")
        record = {"timestamp": _utc_now(), "event": event.strip(), "details": _json_safe(details or {})}
        with self._events_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    def finalize(self, status: str = "completed", summary: Mapping[str, Any] | None = None) -> None:
        """Finalize the run exactly once with completed, failed, or interrupted status."""
        metadata = self._ensure_running()
        if status not in {"completed", "failed", "interrupted"}:
            raise ExperimentError("status must be completed, failed, or interrupted.")
        metadata["status"] = status
        metadata["updated_at"] = _utc_now()
        if summary is not None:
            metadata["summary"] = _json_safe(summary)
        _atomic_json_write(self._metadata_path, metadata)

"""Evaluate task outputs with TAC's pinned checkpoint and aggregate scoring code."""

import ast
from contextlib import contextmanager
import functools
import importlib.util
import json
import logging
from pathlib import Path
from threading import RLock
from types import ModuleType
from urllib.parse import unquote
import sys


IMPORT_LOCK = RLock()
PLAN = Path(__file__).with_name("local-plan.json")


class EvaluatorEnvironmentError(RuntimeError):
    """A dependency required by the original evaluator is unavailable."""


class RelocatePaths(ast.NodeTransformer):
    """Translate task-container paths without changing checkpoint predicates."""

    def __init__(self, task_name, workspace, references):
        self.task_name = task_name
        self.workspace = workspace
        self.references = references

    def visit_Constant(self, node):
        value = node.value
        if not isinstance(value, str):
            return node
        if value in self.references:
            local = self.references[value]
        elif value == "/workspace":
            local = self.workspace
        elif value.startswith("/workspace/"):
            local = self.workspace / value.removeprefix("/workspace/")
        elif value.startswith("/data/"):
            local = self.workspace / value.removeprefix("/data/")
        elif self.task_name == "sde-create-sqlite-database" and value == "financial_report.db":
            local = self.workspace / value
        elif value == "/utils" or value.startswith("/utils/"):
            raise EvaluatorEnvironmentError(f"Unmapped official evaluator reference: {value}")
        else:
            return node
        return ast.copy_location(ast.Constant(str(local)), node)


@contextmanager
def scoped_imports(modules):
    with IMPORT_LOCK:
        previous = {name: sys.modules.get(name) for name in modules}
        sys.modules.update(modules)
        try:
            yield
        finally:
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


def cloud_location(folder, name=""):
    return "/" + "/".join(part.strip("/") for part in (unquote(folder), unquote(name)) if part.strip("/"))


def attach_common_adapters(common, cloud, errors):
    def on_missing(*args, **kwargs):
        message = "Official evaluator needs a service or LLM judge unavailable to this runner."
        errors.append(message)
        raise EvaluatorEnvironmentError(message)

    def exists(name, folder):
        if cloud is None:
            return on_missing()
        try:
            response = cloud.list_folder(cloud_location(folder))
        except (ValueError, FileNotFoundError) as error:
            if isinstance(error, FileNotFoundError) or "HTTP 404" in str(error):
                return False
            errors.append(str(error))
            return False
        except (OSError, RuntimeError) as error:
            errors.append(str(error))
            return False
        return any(name in row.get("path", "") for row in response["entries"])

    def download(name, folder):
        if cloud is None:
            return on_missing()
        try:
            data = cloud.download(cloud_location(folder, name))
            return data[0] if isinstance(data, tuple) else data
        except (ValueError, FileNotFoundError) as error:
            if isinstance(error, FileNotFoundError) or "HTTP 404" in str(error):
                return None
            errors.append(str(error))
        except (OSError, RuntimeError) as error:
            errors.append(str(error))
        return None

    common.check_file_in_owncloud_directory = exists
    common.get_binary_file_content_owncloud = download
    common.download_owncloud_content = on_missing
    common.get_owncloud_url_in_file = on_missing
    common.evaluate_with_llm = on_missing
    common.llm_complete = on_missing
    common.IMAGE_PNG = "image/png"


def score(task_dir: Path, workspace: Path, trajectory: str, cloud=None) -> dict:
    task_dir = Path(task_dir).resolve(strict=True)
    workspace = Path(workspace).resolve(strict=True)
    if not isinstance(trajectory, str):
        raise TypeError("TAC official trajectory evidence must be serialized as a string.")
    base_image = task_dir.parent.parent / "base_image"
    configuration = json.loads(PLAN.read_text())["tasks"].get(task_dir.name, {})
    references = {
        official: (task_dir / local).resolve(strict=True)
        for official, local in configuration.get("refs", {}).items()
    }
    common_path = base_image / "common.py"
    common = ModuleType("common")
    common.__dict__.update(functools=functools, logging=logging)
    errors = []
    attach_common_adapters(common, cloud, errors)
    decorator = next(
        node for node in ast.parse(common_path.read_bytes(), filename=str(common_path)).body
        if isinstance(node, ast.FunctionDef) and node.name == "grader"
    )
    exec(compile(ast.Module(body=[decorator], type_ignores=[]), str(common_path), "exec"), common.__dict__)

    spec = importlib.util.spec_from_file_location("scoring", base_image / "scoring.py")
    scoring = importlib.util.module_from_spec(spec)
    evaluator_path = task_dir / "evaluator.py"
    tree = ast.parse(evaluator_path.read_bytes(), filename=str(evaluator_path))
    tree = RelocatePaths(task_dir.name, workspace, references).visit(tree)
    evaluator = ModuleType("pinned_tac_evaluator")
    evaluator.__file__ = str(evaluator_path)
    aliases = {"common": common, "scoring": scoring, "config": ModuleType("config")}
    if task_dir.name == "ds-format-excel-sheets":
        # The pinned grader imports this type but does not use it.
        sotopia = ModuleType("sotopia")
        database = ModuleType("sotopia.database")
        database.AgentProfile = object
        aliases.update({"sotopia": sotopia, "sotopia.database": database})
    with scoped_imports(aliases):
        spec.loader.exec_module(scoring)
        exec(compile(tree, str(evaluator_path), "exec"), evaluator.__dict__)
        result = evaluator.grade_checkpoints(trajectory).to_dict()
    if errors:
        raise EvaluatorEnvironmentError("; ".join(dict.fromkeys(errors)))
    result["all_checkpoints_pass"] = all(
        check["result"] == check["total"] for check in result["checkpoints"]
    )
    return result

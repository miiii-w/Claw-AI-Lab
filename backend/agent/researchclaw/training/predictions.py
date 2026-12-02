"""Reload saved test-set predictions and reject missing, non-finite or collapsed output.

A model that diverged or collapsed still produces a finite metric (e.g. F1 with
zero_division=1 on an all-background prediction), so the metric alone cannot show
that the model output is meaningful. This check reads prediction artifacts directly. Untraceable constant outputs
and blank array masks remain rejected. Identity-mapped binary VLM records with
matching raw outputs retain constant predictions as explicit scientific warnings;
real training is independently enforced by the execution observer.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ARRAY_SUFFIXES = {".npy", ".npz", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
TABLE_SUFFIXES = {".json", ".csv", ".jsonl"}
MAX_FILES_PER_GROUP = 500


def _is_prediction(relative: Path) -> bool:
    return any("pred" in part.lower() for part in relative.parts[:-1]) or "pred" in relative.stem.lower()


def _load_array(path: Path):
    import numpy as np

    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as bundle:
            preferred = ("pred_masks", "packed_masks", "mask_logits", "masks", "predictions")
            keys = [key for key in preferred if key in bundle.files]
            keys += [key for key in bundle.files if key not in keys]
            for key in keys:
                values = bundle[key]
                if values.dtype.kind in "biufc" and values.size:
                    return values
        raise ValueError("NPZ has no nonempty numeric prediction array")
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image)


def _binary_raw_matches(row):
    namespace=row.get('cache_namespace')
    if not isinstance(namespace,str) or len(namespace)!=64 or any(c not in '0123456789abcdef' for c in namespace):
        return False
    calls=row.get('calls')
    if isinstance(calls,list) and calls:
        if not all(isinstance(call,dict) and _binary_raw_matches(call) and call.get('cache_namespace')==namespace for call in calls):
            return False
        return row.get('pred')==[call['pred'][0] if call.get('pred') is not None and len(call['pred'])==1 else None for call in calls]
    if not isinstance(row.get('raw'),str) or not row['raw'].strip() or not row.get('generation_call_id'):
        return False
    # A genuine model parsing failure is retained and scored, never replaced.
    if row.get('pred') is None:return True
    text=row['raw'].strip()
    if text.startswith('```') and text.endswith('```'):
        text=text.split('\n',1)[-1].rsplit('```',1)[0].strip()
    try:value=json.loads(text)
    except ValueError:return False
    return isinstance(value,list) and all(type(v) is int and v in (0,1) for v in value) and value==row['pred']


def _table_payload(path: Path):
    if path.suffix.lower()=='.csv':
        with path.open(newline='',encoding='utf-8') as handle:rows=list(csv.DictReader(handle))
        columns=[name for name in (rows[0] if rows else {}) if name and 'pred' in name.lower()]
        return ([row[columns[0]] for row in rows],None) if columns else (None,None)
    if path.suffix.lower()=='.jsonl':
        rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    else:
        rows=json.loads(path.read_text(encoding='utf-8'))
        if isinstance(rows,dict):
            columns=[key for key in rows if 'pred' in str(key).lower()]
            rows=rows[columns[0]] if columns else None
    if not isinstance(rows,list):return None,None
    if not rows:return [],None
    if all(isinstance(row,dict) for row in rows):
        candidates=('pred','prediction','predictions','y_pred','pred_label','pred_labels','query_pred')
        column=next((name for name in candidates if all(name in row for row in rows)),None)
        # Cache envelopes and metadata are not prediction tables.
        if column is None:return None,None
        values=[json.dumps(row[column],sort_keys=True,allow_nan=False) for row in rows]
        ids=[row.get('key',row.get('sample_id')) for row in rows]
        trace=(all(isinstance(value,str) and value for value in ids) and len(set(ids))==len(ids)
               and all(_binary_raw_matches(row) for row in rows))
        return values,{'kind':'identity-mapped raw binary VLM outputs','rows':len(rows)} if trace else None
    return [json.dumps(row,sort_keys=True,allow_nan=False) for row in rows],None


def _table_values(path: Path) -> list | None:
    """Prediction column of a JSON, JSONL or CSV table; ignore cache envelopes."""
    return _table_payload(path)[0]


def check_predictions(outputs_dir: Path, since: float = 0.0) -> dict:
    """Summarise prediction files under outputs/ written at or after ``since`` and flag degenerate ones."""
    import numpy as np

    groups: dict[tuple[Path, str], list[Path]] = {}
    if outputs_dir.is_dir():
        for path in sorted(outputs_dir.rglob("*")):
            suffix = path.suffix.lower()
            if (path.is_file() and not path.is_symlink() and suffix in ARRAY_SUFFIXES | TABLE_SUFFIXES
                    and not (suffix == ".npz" and path.stem.lower() == "ap_per_threshold")
                    and _is_prediction(path.relative_to(outputs_dir)) and path.stat().st_mtime >= since):
                groups.setdefault((path.parent, suffix), []).append(path)

    report = {"groups": [], "degenerate": [], "unreadable": [], "warnings": []}
    for (folder, suffix), paths in sorted(groups.items()):
        relative = (folder.relative_to(outputs_dir.parent) / f"*{suffix}").as_posix()
        entry = {"path": relative, "files": len(paths)}
        if suffix in TABLE_SUFFIXES:
            for path in paths:
                try:
                    values, provenance = _table_payload(path)
                except (OSError, ValueError, UnicodeDecodeError) as exc:
                    report["unreadable"].append({"path": path.as_posix(), "error": str(exc)[:200]})
                    continue
                if values is None:
                    continue
                item = {"path": path.relative_to(outputs_dir.parent).as_posix(), "predictions": len(values),
                        "distinct": len(set(values))}
                item["degenerate"] = len(values) == 0 or (len(values) > 1 and item["distinct"] == 1)
                report["groups"].append(item)
                if provenance is not None:item['model_output_provenance']=provenance
                if item["degenerate"]:
                    if provenance is None:
                        report["degenerate"].append(item["path"])
                    else:
                        report['warnings'].append({'path':item['path'],
                          'reason':'Constant classification outputs backed by raw model records: retain as a scientific negative/collapse warning, not fabricated execution.'})
            continue
        digests, constant, checked = set(), 0, 0
        for path in paths[:MAX_FILES_PER_GROUP]:
            try:
                values = _load_array(path)
            except Exception as exc:  # corrupt image / pickled npy
                report["unreadable"].append({"path": path.as_posix(), "error": str(exc)[:200]})
                continue
            if values.dtype.kind == "f" and not np.isfinite(values).all():
                report["unreadable"].append({"path": path.as_posix(), "error": "non-finite prediction values"})
                continue
            checked += 1
            digests.add(hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest())
            constant += int(values.size == 0 or values.min() == values.max())
        entry.update(checked=checked, distinct=len(digests), constant=constant)
        entry["degenerate"] = checked > 0 and (constant == checked or (checked > 1 and len(digests) == 1))
        report["groups"].append(entry)
        if entry["degenerate"]:
            report["degenerate"].append(relative)
    report["checked"] = sum(group.get("checked", group.get("predictions", 0)) for group in report["groups"])
    return report

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy import stats

from .config import Config
from .metrics import analytic_probabilities
from .randomness import derived_seed
from .simulation import Simulation


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def source_digest():
    digest = hashlib.sha256()
    root = Path(__file__).parent
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def provenance():
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                  text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        revision = None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("simpy", "numpy", "scipy", "matplotlib")},
        "git_revision": revision, "source_sha256": source_digest(),
    }


def scenario_id(config):
    payload = json.dumps(config.to_dict(), sort_keys=True)
    return "s_" + hashlib.sha256(payload.encode()).hexdigest()[:12]


def scenario_grid(suite, base=None):
    base = base or Config()
    entries = {}

    def add(config, group):
        key = scenario_id(config)
        if key not in entries:
            entries[key] = {"id": key, "config": config.to_dict(), "groups": []}
        if group not in entries[key]["groups"]:
            entries[key]["groups"].append(group)

    if suite in ("pilot", "all"):
        for cfg in (base, base.with_payment_failure(.15), replace(base, arrival_rate=50),
                    replace(base, arrival_rate=60)):
            add(cfg, "pilot")
    if suite in ("main", "all"):
        for rate in (10, 20, 30, 40, 50, 60):
            add(replace(base, arrival_rate=rate), "load")
        for probability in (.01, .05, .10, .15, .20):
            add(base.with_payment_failure(probability), "payment")
        for retries in range(6):
            add(replace(base, retries=retries), "retries")
        for rate in (20, 60):
            for probability in (.05, .20):
                for retries in (0, 2, 5):
                    add(replace(base.with_payment_failure(probability), arrival_rate=rate,
                                retries=retries), "interaction")
    if suite == "isolation":
        for isolation in ("none", "semantic"):
            for keys in (1, 5, 20):
                for rate in (10, 40):
                    for retries in (0, 2):
                        add(replace(base.with_payment_failure(.20), isolation=isolation,
                                    inventory_keys=keys, arrival_rate=rate, retries=retries),
                            "isolation")
    if not entries:
        raise ValueError(f"Unknown experiment suite: {suite}")
    return list(entries.values())


def flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten(item, name))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            result[name] = item
    return result


def confidence(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    half = (float(stats.t.ppf(.975, len(values) - 1) * stats.sem(values))
            if len(values) > 1 else None)
    return {"mean": mean, "ci95_low": mean - half if half is not None else None,
            "ci95_high": mean + half if half is not None else None, "n_replicas": len(values),
            "method": "Student t across independent replicas"}


def aggregate(records):
    maps = [flatten(record["result"]) for record in records]
    keys = sorted(set().union(*(m.keys() for m in maps)))
    result = {key: confidence([m[key] for m in maps if key in m]) for key in keys}
    n = sum(record["result"]["n"] for record in records)
    failures = sum(record["result"]["counts"]["FAILED"] for record in records)
    # A diagnostic bound, distinct from the across-replica t interval.
    result["rare_failure_diagnostic"] = {
        "total_orders": n, "total_failures": failures,
        "enough_for_rough_relative_precision": failures >= 20,
        "zero_event_upper95": (1 - .05 ** (1 / n)) if n and failures == 0 else None,
        "note": "For zero failures only: binomial one-sided bound, assuming independent outcomes; "
                "ACTIVE orders remain censored. A zero t interval does not prove zero risk.",
    }
    return result


def _worker(job):
    start = time.monotonic()
    model = Simulation(Config(**job["config"]), seed=job["seed"])
    result = model.run()
    return {**job, "wall_seconds": time.monotonic() - start, "result": result}


def run_suite(output, suite="all", replicas=10, workers=4, seed=20261130, base=None,
              resume=True, progress=None):
    if replicas < 2 or workers < 1:
        raise ValueError("Require at least 2 replicas and 1 worker")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scenarios = scenario_grid(suite, base)
    meta = provenance()
    manifest = {"schema_version": 1, "suite": suite, "replicas": replicas, "base_seed": seed,
                "provenance": meta, "scenarios": scenarios}
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        # Reuse only records produced with the exact same code and environment.
        if old != manifest and resume:
            raise ValueError("Output manifest differs; choose a new output directory or --no-resume")
    save_json(manifest_path, manifest)
    jobs, records = [], {}
    for scenario in scenarios:
        for replica in range(replicas):
            job = {"scenario_id": scenario["id"], "replica": replica,
                   "seed": derived_seed(seed, f"{scenario['id']}:{replica}"),
                   "config": scenario["config"], "source_sha256": meta["source_sha256"]}
            key = (scenario["id"], replica)
            path = output / "replicas" / f"{scenario['id']}_r{replica:03}.json"
            if path.exists() and resume:
                record = json.loads(path.read_text())
                if any(record.get(k) != v for k, v in job.items()):
                    raise ValueError(f"Incompatible cached record: {path}")
                records[key] = record
            else:
                jobs.append(job)
    print(f"Scenarios: {len(scenarios)}; replicas: {replicas}; cached: {len(records)}; pending: {len(jobs)}",
          flush=True)
    if progress:
        progress(len(records), len(scenarios) * replicas)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, job): job for job in jobs}
        for future in as_completed(futures):
            record = future.result()
            key = (record["scenario_id"], record["replica"])
            records[key] = record
            save_json(output / "replicas" / f"{key[0]}_r{key[1]:03}.json", record)
            if progress:
                progress(len(records), len(scenarios) * replicas)
            print(f"[{len(records)}/{len(scenarios) * replicas}] {key[0]} r{key[1]} "
                  f"{record['wall_seconds']:.1f}s; FAILED={record['result']['counts']['FAILED']}", flush=True)
    summary = []
    for scenario in scenarios:
        items = [records[scenario["id"], replica] for replica in range(replicas)]
        summary.append({**scenario, "analytic": (analytic_probabilities(Config(**scenario["config"]))
                                                 if scenario["config"]["isolation"] == "isolated" else None),
                        "metrics": aggregate(items)})
    save_json(output / "summary.json", summary)
    return manifest, summary


def run_validation(output, replicas=5, orders=20000, seed=97113):
    """Drained-cohort probability validation, separate from performance experiments."""
    if replicas < 2 or orders < 1:
        raise ValueError("Require replicas >= 2 and orders >= 1")
    cfg = replace(Config(), horizon=100, warmup=0, timeout=None, broker_mean=0,
                  compensation_failure=.25, retries=0)
    analytic = analytic_probabilities(cfg)
    results = []
    for replica in range(replicas):
        replica_seed = derived_seed(seed, f"validation:{replica}")
        model = Simulation(cfg, seed=replica_seed)
        times = (i * cfg.horizon / orders for i in range(orders))
        result = model.run(times, drain=True, drain_limit=3600)
        if not result["drain_complete"]:
            raise RuntimeError("Validation cohort did not drain")
        results.append({"replica": replica, "seed": replica_seed, "result": result})
    metrics = aggregate(results)
    comparisons = {}
    for status, expected in analytic.items():
        observed = metrics[f"proportions.{status}"]
        # Fixed, conservative engineering tolerance of five binomial standard errors
        # plus 1/N, using the known independent Bernoulli model of a completed cohort.
        n = replicas * orders
        tolerance = 5 * (expected * (1 - expected) / n) ** .5 + 1 / n
        comparisons[status] = {"expected": expected, "observed": observed["mean"],
                               "ci95_low": observed["ci95_low"], "ci95_high": observed["ci95_high"],
                               "tolerance": tolerance,
                               "passed": abs(observed["mean"] - expected) <= tolerance}
    payload = {"config": cfg.to_dict(), "provenance": provenance(), "base_seed": seed,
               "replicas": results, "comparisons": comparisons,
               "passed": all(item["passed"] for item in comparisons.values())}
    save_json(Path(output) / "validation.json", payload)
    return payload

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .config import Config
from .experiments import provenance, run_suite, run_validation, save_json
from .randomness import ScriptedRandomness
from .simulation import Simulation


def main(argv=None):
    parser = argparse.ArgumentParser(description="Saga discrete-event simulation")
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("simulate", help="Run a single scenario")
    single.add_argument("--config", type=Path)
    single.add_argument("--seed", type=int, default=20261130)
    single.add_argument("--output", type=Path, default=Path("output/single"))
    single.add_argument("--trace", action="store_true")
    single.add_argument("--horizon", type=float)
    single.add_argument("--warmup", type=float)
    single.add_argument("--drain", action="store_true")
    suite = commands.add_parser("experiments", help="Run replicated scenarios")
    suite.add_argument("--suite", choices=("pilot", "main", "all", "isolation"), default="all")
    suite.add_argument("--output", type=Path, default=Path("output/experiments"))
    suite.add_argument("--replicas", type=int, default=10)
    suite.add_argument("--workers", type=int, default=4)
    suite.add_argument("--seed", type=int, default=20261130)
    suite.add_argument("--no-resume", action="store_true")
    suite.add_argument("--horizon", type=float, default=3600)
    suite.add_argument("--warmup", type=float, default=300)
    validate = commands.add_parser("validate", help="Compare a drained cohort with analytic probabilities")
    validate.add_argument("--output", type=Path, default=Path("output/validation"))
    validate.add_argument("--replicas", type=int, default=5)
    validate.add_argument("--orders", type=int, default=20000)
    reports = commands.add_parser("report", help="Regenerate CSV, plots, and report")
    reports.add_argument("output", type=Path)
    demo = commands.add_parser("demo", help="Trace a scripted payment failure and compensation retry")
    demo.add_argument("--output", type=Path, default=Path("output/demo"))
    args = parser.parse_args(argv)

    if args.command == "simulate":
        cfg = Config(**json.loads(args.config.read_text())) if args.config else Config()
        changes = {key: getattr(args, key) for key in ("horizon", "warmup")
                   if getattr(args, key) is not None}
        cfg = replace(cfg, **changes)
        model = Simulation(cfg, seed=args.seed, trace=args.trace)
        result = model.run(drain=args.drain)
        save_json(args.output / "result.json", {"config": cfg.to_dict(), "seed": args.seed,
                                               "provenance": provenance(), "result": result})
        if args.trace:
            write_trace(args.output, model)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "experiments":
        run_suite(args.output, args.suite, args.replicas, args.workers, args.seed,
                  replace(Config(), horizon=args.horizon, warmup=args.warmup), not args.no_resume)
        from .reporting import generate
        if args.suite == "isolation":
            from .isolation_reporting import generate as generate_isolation
            generate_isolation(args.output)
        else:
            generate(args.output)
        print(f"Report: {args.output / 'report.md'}")
    elif args.command == "validate":
        payload = run_validation(args.output, args.replicas, args.orders)
        print(json.dumps(payload["comparisons"], indent=2))
        if not payload["passed"]:
            raise SystemExit(1)
    elif args.command == "report":
        manifest_path = args.output / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()).get("suite") == "isolation":
            from .isolation_reporting import generate
        else:
            from .reporting import generate
        generate(args.output)
    elif args.command == "demo":
        cfg = replace(Config(), horizon=2, warmup=0, broker_mean=0)
        script = {(1, "T3", 1): (.12, False), (1, "C2", 1): (.02, False),
                  (1, "C2", 2): (.02, True), (1, "C1", 1): (.015, True)}
        model = Simulation(cfg, randomness=ScriptedRandomness(cfg, script), trace=True)
        result = model.run([0])
        save_json(args.output / "result.json", {"config": cfg.to_dict(), "script": [
            {"saga_id": key[0], "operation": key[1], "attempt": key[2], "duration": val[0],
             "success": val[1]} for key, val in script.items()],
            "default_duration": .01, "provenance": provenance(), "result": result})
        write_trace(args.output, model)
        print(f"Demo: {args.output / 'trace.jsonl'}")


def write_trace(output, model):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "trace.jsonl").open("w", encoding="utf-8") as stream:
        for event in model.events:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

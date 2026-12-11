"""Work with fed-batch precipitation records and model predictions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
from zipfile import BadZipFile

from . import __version__

ASSETS = Path(__file__).with_name("_assets")


def output_directory(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def save(path, record):
    from .assessment import json_ready

    with path.open("x", encoding="utf-8") as file:
        json.dump(json_ready(record), file, indent=2, allow_nan=False)
        file.write("\n")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version", action="version", version=__version__)
    commands = cli.add_subparsers(dest="command", required=True)

    def options(name, description, *arguments):
        action = commands.add_parser(name, help=description, description=description)
        for label in arguments:
            action.add_argument(label, type=Path)

        return action

    demo = options("demo", "Run the published and synthetic examples.", "output")
    demo.add_argument("--skip-native", action="store_true", help="Run without the compiled model.")
    options("templates", "Copy the blank and synthetic intake workbooks and example export.", "output")
    options("intake", "Translate an ordinary-unit workbook and assess data readiness.", "workbook", "output")
    clock = commands.add_parser("clock", help="Encode an exact elapsed time in seconds.")
    clock.add_argument("seconds")
    options("check", "Check a canonical CSV directory or workbook.", "input")
    simulation = options("simulate", "Simulate one canonical fed-batch run.", "input", "output")
    simulation.add_argument("--run", required=True, help="Run identifier from the canonical runs table.")
    simulation.add_argument("--parameters", type=Path, help="JSON file with six named kinetic coordinates.")
    simulation.add_argument("--distribution", action="store_true", help="Include particle-size distribution atoms.")
    options("method-checks", "Run small analytical checks for sensitivities, design and inference.", "output")
    args = cli.parse_args(argv)
    try:
        if args.command == "clock":
            from .data.schema import number

            seconds = number(args.seconds)
            if seconds < 0:
                raise ValueError("Elapsed time must be nonnegative")

            print((seconds + 0.).hex())

        elif args.command == "templates":
            out = output_directory(args.output)
            for path in (ASSETS / "examples").iterdir():
                if path.is_file():
                    shutil.copyfile(path, out / path.name)

        elif args.command == "demo":
            from .demonstration import run

            run(output_directory(args.output), skip_native=args.skip_native)

        elif args.command == "method-checks":
            from .design.example import main as design
            from .diagnostics.example import analytic
            from .inference import chain_diagnostics
            from .inference.analytic import run
            from .inference.sampler import metropolis

            out = output_directory(args.output)
            analytic(out)
            design(out)
            result, predictive = run(out, metropolis, chain_diagnostics)
            save(out / "gaussian_inference.json", result)
            save(out / "predictive.json", predictive)
            if predictive is None:
                return 2

        elif args.command == "intake":
            from .assessment import assessor, emit, stage
            from .data.io import write_csv
            from .workbook import translate

            out = output_directory(args.output)
            try:
                data, notes = translate(args.workbook, out / "custody")

            except (OSError, ValueError, BadZipFile) as exc:
                result = dict(mode="data-only", forward_calls=0, elapsed_s=0., journal=[])
                stage(result, "intake", "invalid_workbook", str(exc))
                emit(result, "intake", out)
                print(str(exc), file=sys.stderr)
                return 2

            write_csv(data, out / "canonical")
            result = assessor(data, mode="data-only", notes=notes)
            emit(result, "intake", out)
            if result["journal"][0]["status"] != "descriptive":
                return 2

        else:
            from .data.io import read_csv, read_xlsx

            read = read_xlsx if args.input.suffix.lower() == ".xlsx" else read_csv
            data = read(args.input)
            if args.command == "check":
                from .data.quality import readiness

                result = readiness(data)
                print(json.dumps(result, indent=2))
                return 2 if any(i["severity"] == "error" for i in result["issues"]) else 0

            from .data.native import Native, UNITS
            from .diagnostics.native import Override

            model = Native()
            if args.parameters:
                parameters = json.loads(args.parameters.read_text(encoding="utf-8"))
                if not isinstance(parameters, dict):
                    raise ValueError("Parameters must be a JSON object with named numerical values")

                if any(type(value) not in (float, int) for value in parameters.values()):
                    raise ValueError("Parameter values must be JSON numbers")

                model = Override(model, parameters)

            result = model.evaluate(data, args.run, distribution=args.distribution)
            save(args.output, asdict(result) | {"units": UNITS})
            if result.status != "ok":
                print(f"{result.status}: {result.reason}", file=sys.stderr)
                return 2

    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        cli.exit(2, f"{exc}\n")

    return 0

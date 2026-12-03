"""Save experiment results (final numbers and per-step losses) as JSON next to the script that made them."""
import json
import pathlib

def save_results(script_file: str, data: dict, name: str=None) -> pathlib.Path:
    """Write data to <script folder>/<script name>_results.json (or `name`) and return the path."""
    script = pathlib.Path(script_file)
    path = script.parent / (name or f'{script.stem}_results.json')
    path.write_text(json.dumps(data, indent=1))
    print('saved', path)
    return path

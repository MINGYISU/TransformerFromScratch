"""Save experiment results (final numbers and per-step losses) as JSON next to the script that made them."""
import json
import pathlib

def round_floats(value, digits: int=4):
    """Keep `digits` significant digits of every float (0.123456789 -> 0.1235): a loss curve does not need 17, and the files stay small."""
    if isinstance(value, float):
        return float(f'{value:.{digits}g}')
    if isinstance(value, list):
        return [round_floats(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k, v in value.items()}
    return value

def save_results(script_file: str, data: dict, name: str=None) -> pathlib.Path:
    """Write data to <script folder>/<script name>_results.json (or `name`) and return the path.
    Compact JSON, floats rounded to 4 significant digits."""
    script = pathlib.Path(script_file)
    path = script.parent / (name or f'{script.stem}_results.json')
    path.write_text(json.dumps(round_floats(data), separators=(',', ':')))
    print('saved', path)
    return path

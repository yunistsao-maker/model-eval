"""The same evaluation through the framework: one taskspec, any endpoint, gates and reports included.

    python examples/with_aief.py                       # offline mock endpoint
    python examples/with_aief.py bedrock-haiku         # an endpoint from config/endpoints.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from aief.providers import load_endpoints  # noqa: E402
from aief.report import markdown, write_outputs  # noqa: E402
from aief.runner import execute  # noqa: E402
from aief.spec import load_taskspec  # noqa: E402

root = Path(__file__).parents[1]
spec = load_taskspec(root / "usecases/binary-escalation/taskspec.yaml")
if len(sys.argv) > 1:
    spec.sut.endpoint = sys.argv[1]

out = execute(spec, endpoints=load_endpoints(root / "config/endpoints.yaml"))
print(markdown(out.summary))
print("F1:", out.summary["aggregates"]["f1"], "| confusion (rows = gold):", out.summary["aggregates"]["confusion"])
write_outputs(out, root / "out" / spec.id)
sys.exit(out.summary["exit_code"])          # 0 pass, 1 blocked, 3 warnings only

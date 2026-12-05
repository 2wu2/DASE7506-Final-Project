"""Same scoring as v2, clearly labeled batched v3 calibration revision."""
import json
from pathlib import Path
from .coffee_report_v2 import generate
from .io import write_json


def main():
    root=Path('results/external_coffee_v3_cloud');table=generate(root)
    p=root/'tables/limitations.json';limits=json.loads(p.read_text())
    limits['comparability']='Use within-cloud v3 comparisons with the same measured batch size. v2 was stopped at the protocol gate; old v1/replay are separate evidence.'
    limits['timing']='Per-case generation seconds allocate shared batch wall time. This is throughput cost accounting, not individual request latency.'
    limits['protocol_changes']='Bare-operation JSON and bounded public dictionary iteration/filter support, calibrated on authored pilot only.'
    write_json(p,limits);print(json.dumps(table,indent=2))


if __name__=='__main__':main()

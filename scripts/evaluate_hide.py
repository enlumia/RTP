#!/usr/bin/env python3
"""Score native HiDe outputs on V* or either HR-Bench split."""
import argparse
import importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    source=ROOT/'baselines/hide/qwen3/evaluate_vstar.py'
    spec=importlib.util.spec_from_file_location('hide_native_evaluation',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    module.main(a.input,a.output)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Run the local HiDe implementation on V*, HR-Bench-4K or HR-Bench-8K."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def command_for(args):
    folder=ROOT/'baselines/hide'/args.backbone
    command=[args.python,str(folder/('paper_repro_infer.py' if args.backbone=='internvl3' else 'cycle_infer.py')),
             '--dataset',args.dataset,'--dataset-path',str(args.dataset_path),
             '--model-path',str(args.model_path),'--workspace-root',str(args.workspace_root),
             '--output',str(args.output)]
    if args.backbone=='internvl3':
        command+=['--gpus',args.gpus]
    else:
        command+=['--max-pixels','16384','--sigma','3','--threshold','0.7','--num-gpus',str(args.num_gpus)]
        if args.parallel:command.append('--parallel')
        if args.backbone=='qwen3':command+=['--strict-final-output','--skip-base-model','--final-answer-max-new-tokens','1024']
    if args.ids:command+=['--ids',*args.ids]
    return command

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',choices=['qwen25','qwen3','internvl3'],required=True)
    p.add_argument('--dataset',choices=['vstar','hr4k','hr8k'],required=True)
    p.add_argument('--model-path',type=Path,required=True)
    p.add_argument('--dataset-path',type=Path,required=True)
    p.add_argument('--workspace-root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ids',nargs='+',help='Optional sample IDs for an execution check')
    p.add_argument('--gpus',default='0',help='Visible GPU IDs for InternVL3, e.g. 0 or 0,1')
    p.add_argument('--num-gpus',type=int,default=1,help='Maximum number of idle GPUs used by the Qwen HiDe runner')
    p.add_argument('--parallel',action='store_true',help='Enable the Qwen runner\'s existing multi-process mode')
    p.add_argument('--python',default=sys.executable)
    a=p.parse_args()
    if not a.model_path.exists() or not a.dataset_path.is_file():raise FileNotFoundError('Provide a checkpoint and dataset file')
    a.model_path=a.model_path.resolve();a.dataset_path=a.dataset_path.resolve();a.workspace_root=a.workspace_root.resolve();a.output=a.output.resolve()
    if a.output.exists():raise FileExistsError('HiDe output exists; choose a new output path')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    command=command_for(a);print('Launching:',subprocess.list2cmdline(command),flush=True)
    subprocess.run(command,cwd=ROOT,check=True)
if __name__=='__main__':main()

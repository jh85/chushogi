"""Freeze whole-game assignments before generating or labeling any new positions."""
from pathlib import Path
import json
import random
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research'))
from common import manifest

FIRST, GAMES, HOLDOUT = 1394200,4096,512
SPLIT, PAIRS, BOOT = 1404200,1414200,1424200
TARGET=100
OUT=ROOT/'research/results/screened-defenses642'
RUN=ROOT/'research/runs/screened-defenses642'
CPUS=tuple(range(4,16))

def freeze():
    seeds=list(range(FIRST,FIRST+GAMES))
    random.Random(SPLIT).shuffle(seeds)
    config=dict(first_seed=FIRST,game_count=GAMES,holdout_game_seeds=seeds[:HOLDOUT],
        training_game_order=seeds[HOLDOUT:],split_seed=SPLIT,move_sampling_seed=PAIRS,bootstrap_seed=BOOT,
        stop_after_training_passes=TARGET,screen='both defenses ordinary at 256; absolute defender expected-score gap >= 0.01',
        holdout='one random eligible pair in every reserved game with two viable replies; 256 and 1024 for both regardless of gap',
        training='both moves on every passing pair at 64, 256 and 1024; same signed-16 recipe in both arms; 256-only screen',
        primary='deep-label minus shallow-label mean defender expected points from the chosen move on all reserved pairs at 1024, two child plies QDepth 2; ties split',
        secondary='agreement on ordinary >=1pp deep gaps, screen misses and precision, static choices, prior model and broad validation',
        training_seeds=[1234200,1234201,1234202],bootstrap_samples=10000,
        rules='lishogi',repetition=4,ply_cap=1000,cpus=list(CPUS),gpu='none',threads_per_engine=1)
    path=OUT/'config.json'
    if path.exists():
        if json.loads(path.read_text())!=config: raise ValueError('frozen design changed')
    else:
        manifest(OUT,config)
    return seeds

if __name__=='__main__':
    freeze()

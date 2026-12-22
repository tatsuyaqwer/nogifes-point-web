"""現行 Python 版と Cloudflare 版の全条件・代表目標を比較する。"""
import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--source", default="app.py")
args = parser.parse_args()

# Flask は計算関数の比較には不要。ルーティングのデコレーターだけ代用する。
flask = types.ModuleType("flask")
class Flask:
    def __init__(self, *args): pass
    def route(self, *args, **kwargs): return lambda fn: fn
flask.Flask = Flask
flask.render_template = None
flask.request = None
sys.modules["flask"] = flask
original = types.ModuleType("original_point_app")
sys.modules[original.__name__] = original
exec(compile(Path(args.source).read_text(encoding="utf-8-sig"), args.source, "exec"), original.__dict__)
cases = []
for pen in original.PENLIGHT_OPTIONS:
    for trophy in original.TROPHY_OPTIONS:
        _, unique, variants = original.build_unique_tracks(pen,trophy)
        targets = sorted(set([1,120,150,230,359,500,774,1000,1500,2500,5000,10000,15000,20000,
                              unique[0].point,unique[-1].point,
                              unique[0].point+unique[1].point,
                              unique[-1].point+unique[-2].point,
                              sum(t.point for t in unique[-3:]),
                              sum(t.point for t in unique[-4:])]))
        for target in targets:
            expected = original.search_solutions(unique, variants, target)
            cases.append(dict(pen=pen,trophy=trophy,target=target,expected=expected))
        # 全432パターンのポイント、順番、ランクバリアントも照合。
        expected_tracks = [{"point":t.point,"consume":t.consume,"difficulty":t.difficulty,
                            "variants":[{"score_rank":v.score_rank,"combo_rank":v.combo_rank}
                                        for v in variants[(t.point,t.consume,t.difficulty)]]} for t in unique]
        cases.append(dict(pen=pen,trophy=trophy,expected_tracks=expected_tracks))
script = Path(__file__).with_name("compare.mjs")
run = subprocess.run(["node",str(script)],input=json.dumps(cases,ensure_ascii=False),text=True,check=True)

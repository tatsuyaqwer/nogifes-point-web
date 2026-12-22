import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import { calculate,buildTracks } from "../public/calculator.mjs";
const cases=JSON.parse(readFileSync(0,"utf-8"));
let tests=0, trackTests=0, byCount={};
for(const c of cases) {
  if(c.expected_tracks) {
    assert.deepEqual(buildTracks(c.pen,c.trophy),c.expected_tracks,`${c.pen}/${c.trophy} 全ポイント表`);
    trackTests++;
  } else {
    const actual=calculate(c.pen,c.trophy,c.target);
    assert.deepEqual(actual,c.expected,`${c.pen}/${c.trophy}/${c.target}`);
    tests++;
    for(const sol of actual)byCount[sol.count]=(byCount[sol.count]||0)+1;
  }
}
console.log(JSON.stringify({allConditions:trackTests,calculationCases:tests,matchedSolutionsByTrackCount:byCount},null,2));

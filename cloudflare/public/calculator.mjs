// 既存 Flask 版の計算式、探索順序、最大20件をそのまま再現する。
const BASE_POINTS = [["EASY",120],["NORMAL",150],["HARD",190],["EXPERT",230]];
const RANKS = ["D","C","B","A","S","SS"];
const DISPLAY = [...RANKS].reverse();
export const PENLIGHT_OPTIONS = ["有り","無し"];
export const TROPHY_OPTIONS = ["金","銀","銅","緑","青","無"];
const TROPHY_RATE = {"金":1.0,"銀":0.7,"銅":0.4,"緑":0.2,"青":0.1,"無":0.0};
const CONSUMES = [1,3,5];
export function calcPoint(base,scoreRank,comboRank,penlight,trophy,consume) {
  return base*consume
    + Math.floor((base*RANKS.indexOf(scoreRank)*consume+19)/20)
    + Math.floor((base*RANKS.indexOf(comboRank)*consume+19)/20)
    + Math.ceil(base*(penlight==="有り"?0.5:0)*consume)
    + Math.ceil(base*TROPHY_RATE[trophy]*consume);
}
export function buildTracks(penlight,trophy) {
  if(!PENLIGHT_OPTIONS.includes(penlight)||!TROPHY_OPTIONS.includes(trophy)) throw new Error("条件が不正です。");
  const groups = new Map();
  for (const consume of CONSUMES) for(const [difficulty,base] of BASE_POINTS)
    for (const score_rank of DISPLAY) for(const combo_rank of DISPLAY) {
      const point = calcPoint(base,score_rank,combo_rank,penlight,trophy,consume);
      const key = JSON.stringify([point,consume,difficulty]);
      if(!groups.has(key)) groups.set(key,{point,consume,difficulty,variants:[]});
      groups.get(key).variants.push({score_rank,combo_rank});
    }
  return [...groups.values()].sort((a,b)=>a.point-b.point||a.consume-b.consume||(a.difficulty<b.difficulty?-1:a.difficulty>b.difficulty?1:0));
}
export function searchSolutions(tracks,target,maxResults=20) {
  const points=tracks.map(t=>t.point), n=points.length, solutions=[], seen=new Set();
  const add=(indices)=>{
    const ordered=[...indices].sort((a,b)=>a-b), key=ordered.join(",");
    if(!seen.has(key)){seen.add(key);solutions.push(ordered);}
    return solutions.length<maxResults;
  };
  for(let i=0;i<n;i++) if(points[i]===target&&!add([i])) break;
  if(solutions.length<maxResults) {
    loop2: for(let i=0;i<n;i++) for(let j=i+1;j<n;j++)
      if(points[i]+points[j]===target&&!add([i,j])) break loop2;
  }
  if(solutions.length<maxResults) {
    const indicesByPoint = new Map();
    points.forEach((p,i)=>{if(!indicesByPoint.has(p)) indicesByPoint.set(p,[]);indicesByPoint.get(p).push(i);});
    loop3: for(let i=0;i<n;i++) for(let j=i+1;j<n;j++) {
      // 同じポイントを持つ候補だけを走査し、Python版と同じ順番を保つ。
      const matches=indicesByPoint.get(target-points[i]-points[j])||[];
      for(const k of matches) if(k>j&&!add([i,j,k])) break loop3;
    }
  }
  if(solutions.length<maxResults) {
    const sums=new Map();
    for(let i=0;i<n;i++) for(let j=i+1;j<n;j++) {
      const s=points[i]+points[j]; if(!sums.has(s)) sums.set(s,[]); sums.get(s).push([i,j]);
    }
    loop4: for(const [s1,p1] of sums) {
      const p2=sums.get(target-s1); if(!p2)continue;
      for(const [i,j] of p1) for(const [k,l] of p2) {
        if(i===k||i===l||j===k||j===l)continue;
        if(!add([i,j,k,l])) break loop4;
      }
    }
  }
  return solutions.map((idxs,i)=>({
    no:i+1,total_points:idxs.reduce((sum,j)=>sum+points[j],0),
    count:idxs.length,tracks:idxs.map(j=>tracks[j])
  }));
}
export function calculate(penlight,trophy,target) {
  if(!Number.isSafeInteger(target)||target<1||target>20000) throw new Error("目的の合計は 1〜20000 の範囲で入力してください。");
  return searchSolutions(buildTracks(penlight,trophy),target);
}

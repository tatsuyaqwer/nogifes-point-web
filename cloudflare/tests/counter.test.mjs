import { test } from "node:test";
import assert from "node:assert/strict";
import {DatabaseSync} from "node:sqlite";
import {mkdtempSync,rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import worker,{VisitCounter,japanDate} from "../worker.mjs";
test("永続ストレージと日本時間の日付変更、200件の同時加算",async()=>{
  const folder=mkdtempSync(join(tmpdir(),"nogifes-test-"));
  const path=join(folder,"counter.sqlite");
  let db=new DatabaseSync(path);
  // 実行されるDDL/DML用アダプタのSQL execはCloudflareと同様に即時評価する。
  const ctx=(db)=>({storage:{sql:{exec(q,...args){
    const stmt=db.prepare(q);
    if(!stmt.columns().length){stmt.run(...args);return {one:()=>null,toArray:()=>[]};}
    const rows=stmt.all(...args).map(r=>({...r}));
    return {one:()=>rows[0],toArray:()=>rows};
  }}}});
  const originalNow=Date.now;
  try {
    Date.now=()=>Date.parse("2026-12-22T14:59:59Z");
    let counter=new VisitCounter(ctx(db));
    let call=async(visit)=>await (await counter.fetch(new Request("https://counter.internal/"+(visit?"visit":"read"),{method:visit?"POST":"GET"}))).json();
    assert.deepEqual(await call(false),{day:"2026-12-22",today:0,total:0});
    const hits=await Promise.all(Array.from({length:200},()=>call(true)));
    assert.equal(new Set(hits.map(h=>h.total)).size,200);
    assert.deepEqual(await call(false),{day:"2026-12-22",today:200,total:200});
    db.close();db=new DatabaseSync(path);counter=new VisitCounter(ctx(db));
    assert.deepEqual(await call(false),{day:"2026-12-22",today:200,total:200});
    Date.now=()=>Date.parse("2026-12-22T15:00:00Z");
    assert.equal(japanDate(),"2026-12-23");
    assert.deepEqual(await call(false),{day:"2026-12-23",today:0,total:200});
    assert.deepEqual(await call(true),{day:"2026-12-23",today:1,total:201});
    assert.deepEqual(await call(false),{day:"2026-12-23",today:1,total:201});
  } finally { Date.now=originalNow; db.close();rmSync(folder,{recursive:true,force:true}); }
});
test("APIルーティング：GETは参照、POSTだけ加算、別サイト拒否、静的ファイル",async()=>{
  let visits=0;
  const env={ASSETS:{fetch:()=>new Response("page")},VISIT_COUNTER:{idFromName:n=>n,get:()=>({fetch:async(url,opts)=>{
    if(url.endsWith("/visit"))visits++;
    return Response.json({today:visits,total:visits});
  }})}};
  const call=(path,opts)=>worker.fetch(new Request("https://example.test"+path,opts),env);
  assert.equal(await (await call("/")).text(),"page");
  assert.equal((await call("/api/counter/visit")).status,405);
  assert.equal((await call("/api/counter/visit",{method:"POST",headers:{Origin:"https://other.test"}})).status,403);
  assert.deepEqual(await (await call("/api/counter")).json(),{today:0,total:0});
  assert.deepEqual(await (await call("/api/counter/visit",{method:"POST",headers:{Origin:"https://example.test"}})).json(),{today:1,total:1});
  assert.deepEqual(await (await call("/api/counter")).json(),{today:1,total:1});
  assert.equal((await call("/api/nope")).status,404);
});

// SQLite-backed Durable Object：同時アクセス時も加算を1つのSQL文で処理。
export function japanDate(now=Date.now()) {
  return new Date(now+9*60*60*1000).toISOString().slice(0,10);
}
const json=(data,status=200)=>Response.json(data,{status,headers:{"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"}});
export class VisitCounter {
  constructor(ctx) {
    this.sql=ctx.storage.sql;
    this.sql.exec("CREATE TABLE IF NOT EXISTS counter (id INTEGER PRIMARY KEY CHECK(id=1), day TEXT NOT NULL, today INTEGER NOT NULL, total INTEGER NOT NULL)");
  }
  async fetch(request) {
    const day=japanDate();
    const path=new URL(request.url).pathname;
    if(path==="/visit"&&request.method==="POST"){
      const row=this.sql.exec(
        "INSERT INTO counter (id, day, today, total) VALUES (1, ?, 1, 1) "+
        "ON CONFLICT(id) DO UPDATE SET today=CASE WHEN day=excluded.day THEN today+1 ELSE 1 END, day=excluded.day, total=total+1 RETURNING day, today, total",day
      ).one();
      return json(row);
    }
    if(path==="/read"&&request.method==="GET"){
      const row=this.sql.exec("SELECT day, today, total FROM counter WHERE id=1").toArray()[0];
      return json({day,today:row?.day===day?row.today:0,total:row?.total??0});
    }
    return json({error:"Not found"},404);
  }
}
export default {
  async fetch(request,env) {
    const url=new URL(request.url);
    if(url.pathname==="/api/counter/visit"||url.pathname==="/api/counter"){
      const visit=url.pathname.endsWith("/visit");
      if(request.method!==(visit?"POST":"GET"))return json({error:"Method not allowed"},405);
      // 他サイトからカウンターへの不要なブラウザ経由更新を防ぐ。
      if(visit){
        const origin=request.headers.get("Origin");
        if(origin&&origin!==url.origin)return json({error:"Forbidden"},403);
        if(request.headers.get("Sec-Fetch-Site")==="cross-site")return json({error:"Forbidden"},403);
      }
      try{
        const obj=env.VISIT_COUNTER.get(env.VISIT_COUNTER.idFromName("nogifes-point-web-v1"));
        return await obj.fetch("https://counter.internal/"+(visit?"visit":"read"),{method:request.method});
      }catch(error){
        console.error("Counter storage unavailable",error);
        return json({error:"Counter unavailable"},503);
      }
    }
    if(url.pathname==="/api"||url.pathname.startsWith("/api/")) return json({error:"Not found"},404);
    return env.ASSETS.fetch(request);
  }
};

import { calculate } from "./calculator.mjs";
const byId=id=>document.getElementById(id);
const message=byId("message");
const results=byId("results");
const element=(tag,cls,text)=>{
  const node=document.createElement(tag);
  if(cls)node.className=cls;
  if(text!==undefined)node.textContent=String(text);
  return node;
};
function showMessage(text,type){
  message.hidden=!text;
  message.className="message "+type;
  message.textContent=text;
}
function showSolutions(solutions) {
  const frag=document.createDocumentFragment();
  if(!solutions.length)frag.append(element("p","no-result","まだ結果がありません。条件を入力して「計算」を押してください。"));
  for(const sol of solutions){
    const block=element("div","solution-block");
    const header=element("div","solution-header",`解 ${sol.no}　`);
    header.append(element("span","meta",`合計 ${sol.count}枠 / ${sol.total_points} ポイント`));
    const list=element("ul","track-list");
    for(const tr of sol.tracks){
      const item=element("li","track-item"),main=element("div","track-main"),variants=element("div","variants");
      main.append(element("span","point",tr.point),element("span","detail",`（${tr.consume}倍消費 ${tr.difficulty}）`));
      tr.variants.forEach((v,i)=>{
        if(i)variants.append(element("span","sep","/"));
        variants.append(element("span","badge",`スコア${v.score_rank} コンボ${v.combo_rank}`));
      });
      item.append(main,variants);list.append(item);
    }
    block.append(header,list);frag.append(block);
  }
  results.replaceChildren(frag);
}
byId("form").addEventListener("submit",event=>{
  event.preventDefault();
  const input=byId("target").value.trim();
  try{
    if(!input)throw new Error("残りポイント数を入力してください。");
    const n=Number(input);
    if(!Number.isInteger(n))throw new Error("目的の合計は整数で入力してください。");
    const solutions=calculate(byId("penlight").value,byId("trophy").value,n);
    showSolutions(solutions);
    showMessage(solutions.length?`${solutions.length}個の解が見つかりました。（上限20）`:"1〜4枠の範囲では一致する組み合わせは見つかりませんでした。","info");
  }catch(error){
    showSolutions([]);
    showMessage(error.message,"error");
  }
});
// 1回のページ読み込みで1回だけ。計算、CSS/JS読み込みは加算しない。
async function countVisit(){
  try {
    const response=await fetch("/api/counter/visit",{method:"POST",cache:"no-store"});
    if(!response.ok)throw new Error("counter HTTP "+response.status);
    const data=await response.json();
    if(!Number.isSafeInteger(data.today)||!Number.isSafeInteger(data.total)||data.today<0||data.total<data.today)throw new Error("invalid counter");
    byId("counter").textContent=`本日のアクセス: ${data.today.toLocaleString("ja-JP")}　／　累計: ${data.total.toLocaleString("ja-JP")}`;
  }catch(error){
    console.error("アクセス数取得失敗",error);
    byId("counter").textContent="アクセス数を取得できませんでした";
  }
}
countVisit();

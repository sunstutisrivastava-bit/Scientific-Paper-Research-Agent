const NAV=[["index.html","Home"],["research.html","Research"],["workflow.html","Workflow"],["check.html","System check"],["history.html","History"],["how-it-works.html","How it works"]];
const page=location.pathname.split("/").pop()||"index.html";
document.body.insertAdjacentHTML("afterbegin",`<header class="top"><div class="wrap bar"><a class="brand" href="index.html">Paper Agent</a><nav>${NAV.map(([h,t])=>`<a href="${h}"${h===page?' class="on" aria-current="page"':""}>${t}</a>`).join("")}</nav></div></header>`);
document.body.insertAdjacentHTML("beforeend",`<footer class="wrap foot">Answers come from open-access papers indexed by CORE. Check every citation before you rely on it.</footer>`);
const $=id=>document.getElementById(id);
const md=t=>DOMPurify.sanitize(marked.parse(t));
const store={
 get(){try{return JSON.parse(localStorage.getItem("pa_history")||"[]")}catch{return[]}},
 set(v){try{localStorage.setItem("pa_history",JSON.stringify(v.slice(0,50)))}catch{}},
 add(q,a){const v=this.get();v.unshift({id:Date.now(),q,a,t:new Date().toISOString()});this.set(v)},
 remove(id){this.set(this.get().filter(x=>x.id!==id))},
 clear(){this.set([])}
};
function saveFile(name,text){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([text],{type:"text/markdown"}));a.download=name;a.click()}

async function apiFetch(url,opts={}){
  const send=()=>fetch(url,{...opts,headers:{...(opts.headers||{}),"X-Access-Code":sessionStorage.getItem("pa_code")||""}});
  let r=await send();
  if(r.status===401){const c=prompt("Access code:");if(c===null)return r;sessionStorage.setItem("pa_code",c);r=await send()}
  return r;
}

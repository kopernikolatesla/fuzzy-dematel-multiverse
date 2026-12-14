// fuzzy DEMATEL pipeline-agreement core (no DOM)
const SCALES={
  li:{name:'Li (1999) / Wu & Lee (2007)',t:[[0,0,.25],[0,.25,.5],[.25,.5,.75],[.5,.75,1],[.75,1,1]]},
  tseng:{name:'Tseng (2011)',t:[[0,.1,.3],[.1,.3,.5],[.3,.5,.7],[.5,.7,.9],[.7,.9,1]]},
  bc:{name:'Büyüközkan & Çifçi (2012)',t:[[0,.1,.2],[.2,.3,.4],[.4,.5,.6],[.6,.7,.8],[.8,.9,1]]},
  zero:{name:'Li with crisp-zero “no influence”',t:[[0,0,0],[0,.25,.5],[.25,.5,.75],[.5,.75,1],[.75,1,1]]}
};
const mat=(n,f)=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>f(i,j)));
function inv(A){const n=A.length,M=A.map((r,i)=>[...r,...mat(n,(a,b)=>a===b?1:0)[i]]);
  for(let c=0;c<n;c++){let p=c;for(let r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[p][c]))p=r;
    [M[c],M[p]]=[M[p],M[c]];const d=M[c][c];if(Math.abs(d)<1e-12)throw new Error('singular');
    for(let k=0;k<2*n;k++)M[c][k]/=d;
    for(let r=0;r<n;r++)if(r!==c){const f=M[r][c];if(f)for(let k=0;k<2*n;k++)M[r][k]-=f*M[c][k];}}
  return M.map(r=>r.slice(n));}
const mul=(A,B)=>A.map(r=>B[0].map((_,j)=>r.reduce((s,v,k)=>s+v*B[k][j],0)));
function total(X){const n=X.length;return mul(X,inv(mat(n,(i,j)=>(i===j?1:0)-X[i][j])));}
const comp=(Z,s)=>Z.map(r=>r.map(c=>c[s]));
const maxsum=A=>{const n=A.length;let m=0;for(let i=0;i<n;i++){let r=0,c=0;for(let j=0;j<n;j++){r+=A[i][j];c+=A[j][i];}m=Math.max(m,r,c);}return m;};
const rowmax=A=>Math.max(...A.map(r=>r.reduce((a,b)=>a+b,0)));
const scale=(A,k)=>A.map(r=>r.map(v=>v/k));
function cfcsArr(L,M,U){ // arrays of equal shape (flat)
  const lo=Math.min(...L),hi=Math.max(...U),d=hi-lo>0?hi-lo:1;
  return L.map((_,i)=>{const xl=(L[i]-lo)/d,xm=(M[i]-lo)/d,xr=(U[i]-lo)/d;
    const ls=xm/(1+xm-xl),rs=xr/(1+xr-xm);return lo+d*(ls*(1-ls)+rs*rs)/(1-ls+rs);});}
function cfcsMat(T){const n=T[0].length,f=s=>T[s].flat(),c=cfcsArr(f(0),f(1),f(2));return mat(n,(i,j)=>c[i*n+j]);}
function out(C){const n=C.length,D=C.map(r=>r.reduce((a,b)=>a+b,0)),R=C[0].map((_,j)=>C.reduce((a,r)=>a+r[j],0));
  return{P:D.map((d,i)=>d+R[i]),E:D.map((d,i)=>d-R[i])};}
function pipelines(Z){ // Z: n x n x [l,m,u], zero diagonal
  const L=comp(Z,0),M=comp(Z,1),U=comp(Z,2),k=maxsum(U),res={};
  const T0=[L,M,U].map(A=>total(scale(A,k)));res.P0=out(cfcsMat(T0));
  const T1=[L,M,U].map(A=>total(scale(A,maxsum(A))));res.P1=out(cfcsMat(T1));
  const kr=rowmax(U);res.P2=out(cfcsMat([L,M,U].map(A=>total(scale(A,kr)))));
  const Zc=cfcsMat([L,M,U]);res.P3=out(total(scale(Zc,maxsum(Zc))));
  res.P4=out(mat(L.length,(i,j)=>(T0[0][i][j]+4*T0[1][i][j]+T0[2][i][j])/6));
  const n=L.length,rs=A=>A.map(r=>r.reduce((a,b)=>a+b,0)),cs=A=>A[0].map((_,j)=>A.reduce((a,r)=>a+r[j],0));
  const D=T0.map(rs),R=T0.map(cs);
  res.P5={P:cfcsArr(D[0].map((v,i)=>v+R[0][i]),D[1].map((v,i)=>v+R[1][i]),D[2].map((v,i)=>v+R[2][i])),
          E:cfcsArr(D[0].map((v,i)=>v-R[2][i]),D[1].map((v,i)=>v-R[1][i]),D[2].map((v,i)=>v-R[0][i]))};
  let bad=0;for(let i=0;i<n;i++)for(let j=0;j<n;j++)if(T1[0][i][j]>T1[1][i][j]+1e-12||T1[1][i][j]>T1[2][i][j]+1e-12)bad++;
  res.invalidP1=bad/(n*n);return res;}
function aggregate(experts,sc){ // experts: array of n x n codes 0..4 (diag ignored)
  const n=experts[0].length;
  return mat(n,(i,j)=>i===j?[0,0,0]:[0,1,2].map(s=>experts.reduce((a,E)=>a+sc[E[i][j]][s],0)/experts.length));}
function analyse(Z,experts,sc){
  const r=pipelines(Z),n=Z.length,sg=r.P0.E.map(Math.sign),maxE=Math.max(...r.P0.E.map(Math.abs));
  const pipes=['P1','P2','P3','P4','P5'],flags=sg.map((s,i)=>['P1','P3','P4','P5'].filter(p=>Math.sign(r[p].E[i])!==s));
  let loo=null;
  if(experts&&experts.length>=3){loo=Array(n).fill(0);
    experts.forEach((_,k)=>{const E=experts.filter((_,q)=>q!==k),o=pipelines(aggregate(E,sc)).P0.E;o.forEach((v,i)=>{if(Math.sign(v)!==sg[i])loo[i]++;});});}
  const rows=sg.map((s,i)=>({i,P:r.P0.P[i],E:r.P0.E[i],near:Math.abs(r.P0.E[i])<=0.05*maxE,
    groups:Object.fromEntries(['P0',...pipes].map(p=>[p,r[p].E[i]>0?'C':'E'])),flags:flags[i],loo:loo?loo[i]:null}));
  rows.forEach(x=>{x.verdict=(x.flags.length||(x.loo&&x.loo>0))?'Borderline':(x.E>0?'Stable cause':'Stable effect');});
  return{rows,invalidP1:r.invalidP1,K:experts?experts.length:null};}
if(typeof module!=='undefined')module.exports={SCALES,pipelines,aggregate,analyse};

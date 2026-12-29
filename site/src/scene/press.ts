import { BoxGeometry, ExtrudeGeometry, Group, Mesh, ShapePath } from 'three';
import { box, engravedText, inscription, pressMaterials, print } from './materials';

export type Sample = {text:string;meaning:string;ids:number[];decisions:Record<string,{probs:number[];labels:string}>;arrays:{offset:number;width:number}[]};
export type Score = {samples:Sample[];models:string[];thresholds:number[][];scores:number[];rule:number};
export type Sorts = {em:number;outlines:Record<number,[string,...number[]][]>;words:Record<string,{width:number;glyphs:number[][]}>};
export type Metals=ReturnType<typeof pressMaterials>;
export const inks=['#cf8471','#79b99f','#abaed1'];
const labels=['Negative','Positive','Neutral'];

export function castAlphabet(sorts:Sorts) {
  const cast=new Map<number,ExtrudeGeometry>();
  for(const [id,commands] of Object.entries(sorts.outlines)){
    const path=new ShapePath();
    for(const [op,...args] of commands){
      const [a,b,c,d,e,f]=args.map(v=>v/sorts.em);
      if(op==='M') path.moveTo(a,b);
      if(op==='L') path.lineTo(a,b);
      if(op==='Q') path.quadraticCurveTo(a,b,c,d);
      if(op==='C') path.bezierCurveTo(a,b,c,d,e,f);
      if(op==='Z') path.currentPath?.closePath();
    }
    const shapes=path.toShapes();
    if(shapes.length) cast.set(+id,new ExtrudeGeometry(shapes,{depth:.097,bevelEnabled:true,bevelThickness:.008,bevelSize:.006,bevelSegments:2,curveSegments:5}));
  }
  return cast;
}
function rail(group:Group, m:Metals, z:number,y:number,length:number) {
  box(group,m.bevel,0,y-.06,z,length,.12,.12);
  box(group,m.brass,0,y,z,length,.06,.11);
  box(group,m.light,0,y+.031,z+.037,length,.012,.019);
}
export function setType(sample:Sample, showDecisions:boolean, width:number,phone:boolean,sorts:Sorts,cast:ReturnType<typeof castAlphabet>,m:Metals) {
  const group=new Group();
  const words=sample.text.split(' ');
  const rowLengths=phone ? Array.from({length:Math.ceil(words.length/2)},(_,i)=>Math.min(2,words.length-i*2)) : [words.length];
  const advances=words.map(w=>sorts.words[w].width/sorts.em);
  let first=0;
  const rows=rowLengths.map(n=>{const ids=Array.from({length:n},(_,i)=>first+i);first+=n;return ids;});
  const span=(ids:number[])=>ids.reduce((n,i)=>n+advances[i],0)+.27*(ids.length-1);
  const scale=Math.min(width*(phone?.84:.91)/Math.max(...rows.map(span)),phone?1.4:3.1);
  const faces:{mesh:Mesh;index:number}[]=[];
  for (const [r,ids] of rows.entries()){
    const z=(r-(rows.length-1)/2)*scale*1.49+.56;
    let x=-span(ids)*scale/2;
    rail(group,m,z-scale*.60,scale*.104,width*2.8);
    for(const i of ids){
      const word=words[i], w=advances[i]*scale;
      if(sample.ids[i]===1){
        // Recessed impression below the open metal chase. The space inside
        // the frame stays open to the lamp and receives the frame's shadow.
        const frame=new Group();
        frame.name="Unknown word frame";
        group.add(frame);
        const d=scale*1.05, y=scale*.22, mid=z-.36*scale, edge=.048*scale;
        for(const side of [-1,1]){
          box(frame,m.brass,x+w/2,y,mid+side*d/2,w,.10*scale,edge);
          box(frame,m.light,x+(side+1)*w/2,y,mid,edge,.10*scale,d);
        }
        const ghost=inscription((ctx,W,H)=>{
          ctx.textAlign='center';ctx.textBaseline='middle';ctx.font='104px Tiro';
          ctx.fillStyle='#986e45';ctx.fillText(word,W/2,H/2,W-12);
        },Math.max(180,Math.round(advances[i]*118)),152);
        print(frame,ghost,x+w/2,mid,w,d);
      } else {
        for(const [id,dx,dy] of sorts.words[word].glyphs){
          const geometry=cast.get(id);if(!geometry)continue;
          const mesh=new Mesh(geometry,[m.ink,m.bevel]);
          mesh.scale.setScalar(scale);mesh.rotation.x=-Math.PI/2;
          mesh.position.set(x+dx*scale/sorts.em,.009,z-dy*scale/sorts.em);
          mesh.castShadow=mesh.receiveShadow=true;
          group.add(mesh);faces.push({mesh,index:i});
        }
      }
      x+=(advances[i]+.27)*scale;
    }
  }
  group.rotation.y=phone?-.035:-.078;
  if(showDecisions){
    const selected=sample.decisions.GRU.labels;
    const stamps=labels.filter(label=>selected.toLowerCase().includes(label.toLowerCase()));
    stamps.forEach((label,j)=>{
      const strip=inscription((ctx,W,H)=>{
        ctx.fillStyle=['#77372a','#295e4b','#434564'][labels.indexOf(label)];
        ctx.strokeStyle=ctx.fillStyle;ctx.lineWidth=4;ctx.strokeRect(5,5,W-10,H-10);
        ctx.font='bold 38px Manrope';ctx.textAlign='center';ctx.textBaseline='middle';
        ctx.fillText(['▲','●','■'][labels.indexOf(label)]+' '+label,W/2,H/2);
      },300,80);
      const cell=Math.min(3,width*.275);
      print(group,strip,(j-1)*cell,phone?3.04:2.55,cell*.93,cell*.27);
    });
  }
  return {group,faces};
}

function dialFace(score:Score,j:number) {
  return inscription((c,W,H)=>{
    const color=inks[j],left=48,right=W-31,top=160,bottom=H-96,range=bottom-top;
    c.fillStyle='#292421';c.fillRect(0,0,W,H);
    c.strokeStyle='#7d6851';c.lineWidth=2;c.strokeRect(10,10,W-20,H-20);
    c.textAlign='center';c.fillStyle=color;c.font='48px Newsreader';
    c.fillText(labels[j],W/2,82);
    c.strokeStyle='#9e8254';c.beginPath();c.moveTo(35,112);c.lineTo(W-35,112);c.stroke();
    const cell=(right-left)/4;
    for(let k=0;k<=10;k++){
      const y=bottom-k*range/10;
      c.strokeStyle=k%5?'#514a41':'#827360';c.beginPath();
      c.moveTo(left-(k%5?5:12),y);c.lineTo(right,y);c.stroke();
    }
    score.models.forEach((model,i)=>{
      const p=score.samples[0].decisions[model].probs[j], t=score.thresholds[i][j];
      const x=left+(i+.5)*cell;
      const y=bottom-p*range,mark=bottom-t*range;
      c.fillStyle='#161613';c.fillRect(x-cell*.24,top,cell*.48,range);
      c.fillStyle=color;c.fillRect(x-cell*.23,y,cell*.46,bottom-y);
      c.fillStyle='#ffedce';c.fillRect(x-cell*.23,y,cell*.46,3);
      c.fillStyle='#18120e';c.fillRect(x-cell*.38,mark-4,cell*.76,10);
      c.fillStyle='#f3cc89';c.fillRect(x-cell*.38,mark-3,cell*.76,4);
      c.fillStyle='#f0e4cb';c.font='26px Manrope';
      c.fillText(['R','L','Bi','G'][i],x,bottom+44);
    });
  },352,660);
}
export function gauges(score:Score,width:number,m:Metals,phone:boolean){
  const group=new Group();
  const spacing=Math.min(width*.306,4.9),w=spacing*.84,h=phone?3.45:4.55;
  for(let j=0;j<3;j++){
    const x=(j-1)*spacing;
    box(group,m.bevel,x,.10,.3,w*1.14,.20,.98);
    box(group,m.brass,x,.24,.3,w*1.02,.10,.76);
    const plate=new Group();plate.position.set(x,.25,.2);plate.rotation.x=-.29;group.add(plate);
    box(plate,m.bevel,0,h/2,0,w,h,.26);
    box(plate,m.light,0,h/2,.11,w*.965,h*.976,.08);
    const face=new Mesh(new BoxGeometry(w*.925,h*.945,.04),dialFace(score,j));
    face.position.set(0,h/2,.17);plate.add(face);
  }
  return group;
}
export function scoreRule(score:Score,width:number,m:Metals){
  const group=new Group(),span=width*.92;
  const labelWidth=span*.24;
  const base=1.2, factor=3.0/Math.max(...score.scores.map(v=>v-score.rule));
  rail(group,m,base,.06,width*2);
  score.models.forEach((name,i)=>{
    const x=(i-1.5)*span/4,z=base-(score.scores[i]-score.rule)*factor;
    box(group,m.brass,x,.06,(base+z)/2,.038,.08,base-z);
    box(group,m.ink,x,.09,z,.30,.13,.15);
    print(group,engravedText(name,labelWidth/.44),x,z-.60,labelWidth,.44);
    print(group,engravedText(score.scores[i].toFixed(3),labelWidth/.55,'#4b321b','Newsreader',68),x,z-1.06,labelWidth,.55);
  });
  const ruleWidth=Math.min(5,width*.83);
  print(group,engravedText('All labels   '+score.rule.toFixed(3),ruleWidth/.68),0,base+.67,ruleWidth,.68);
  return group;
}

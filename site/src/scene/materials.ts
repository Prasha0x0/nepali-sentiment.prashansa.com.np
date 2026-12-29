import {
  BoxGeometry, CanvasTexture, Color, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial,
  PlaneGeometry, RepeatWrapping, SRGBColorSpace, type Material
} from 'three';

export function pressMaterials() {
  // A repeatable paper fibre field, shared by the stock, ink and metal.
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  let seed = 907;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const pixels = ctx.createImageData(512,512);
  for (let i=0; i<pixels.data.length; i+=4) {
    const v = 219 + random()*36;
    pixels.data.set([v,v,v,255],i);
  }
  ctx.putImageData(pixels,0,0);
  for (let i=0; i<7800; i++) {
    const x=random()*512, y=random()*512, length=1+random()**3*19;
    const angle=random()*Math.PI*2;
    ctx.beginPath(); ctx.moveTo(x,y);
    ctx.quadraticCurveTo(x+length*.4*Math.cos(angle),y+length*.6*Math.sin(angle),x+length*Math.cos(angle+.2),y+length*Math.sin(angle+.2));
    ctx.strokeStyle=i%3?'rgba(88,71,52,.16)':'rgba(255,255,255,.8)';
    ctx.lineWidth=.25+random()*.75; ctx.stroke();
  }
  const fibre = new CanvasTexture(canvas);
  fibre.wrapS=fibre.wrapT=RepeatWrapping;
  fibre.repeat.set(44,44);
  fibre.colorSpace=SRGBColorSpace;
  fibre.anisotropy=4;
  const stock = new MeshStandardMaterial({color:'#ddbd83',map:fibre,bumpMap:fibre,bumpScale:.018,roughness:.93});
  stock.onBeforeCompile = shader => {
    shader.vertexShader='varying vec3 bedPosition;\n'+shader.vertexShader.replace('#include <worldpos_vertex>','#include <worldpos_vertex>\nbedPosition=(modelMatrix*vec4(transformed,1.)).xyz;');
    shader.fragmentShader='varying vec3 bedPosition;\n'+shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
      float pool = exp(-dot(pow(abs((bedPosition.xz-vec2(-3.,1.))*vec2(.10,.15)),vec2(2.)),vec2(1.)));
      diffuseColor.rgb *= mix(vec3(.37,.29,.23),vec3(1.13,1.02,.84),pool);`);
  };
  const brass = new MeshStandardMaterial({color:'#af7a3b',metalness:.48,roughness:.39});
  const bevel = new MeshStandardMaterial({color:'#81502b',metalness:.38,roughness:.43});
  const light = new MeshStandardMaterial({color:'#f7cd7c',metalness:.29,roughness:.33});
  const ink = new MeshStandardMaterial({color:'#302121',roughness:.72});
  const gold = new MeshStandardMaterial({color:'#e59c25',roughness:.48});
  return {stock,brass,bevel,light,ink,gold,fibre};
}
const block = new BoxGeometry(1,1,1);
export function box(parent:Group, material:Material, x:number,y:number,z:number,w:number,h:number,d:number) {
  const mesh=new Mesh(block,material);
  mesh.scale.set(w,h,d); mesh.position.set(x,y,z);
  mesh.castShadow=mesh.receiveShadow=true;parent.add(mesh);
  return mesh;
}
export function inscription(draw:(ctx:CanvasRenderingContext2D,w:number,h:number)=>void,w:number,h:number) {
  const surface=document.createElement('canvas');
  surface.width=w;surface.height=h;
  draw(surface.getContext('2d')!,w,h);
  const map=new CanvasTexture(surface);map.colorSpace=SRGBColorSpace;map.anisotropy=4;
  return new MeshBasicMaterial({map,transparent:true,depthWrite:false,toneMapped:false});
}
export function print(parent:Group,material:Material,x:number,z:number,w:number,d:number,y=.022) {
  const mesh=new Mesh(new PlaneGeometry(w,d),material);
  mesh.rotation.x=-Math.PI/2;mesh.position.set(x,y,z);parent.add(mesh);
  return mesh;
}
export function engravedText(value:string, aspect:number, color='#38271c', family='Manrope',size=48) {
  return inscription((ctx,w,h)=>{
    ctx.font=size+'px '+family;ctx.textBaseline='middle';ctx.textAlign='center';
    ctx.fillStyle=new Color(color).getStyle();ctx.fillText(value,w/2,h/2,w-10);
  },Math.round(aspect*96),96);
}

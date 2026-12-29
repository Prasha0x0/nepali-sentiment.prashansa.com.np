import { BufferGeometry, Color, DoubleSide, Float32BufferAttribute, Group, LineBasicMaterial, LineSegments, Mesh, MeshStandardMaterial } from 'three';
import type { Sample } from './press';

// Across the rail, one etched line per unit. Along it, one station per
// token. The reverse-state slice is aligned to its original token position.
export function memoryField(sample:Sample, bytes:ArrayBuffer, width:number, phone:boolean) {
  const group=new Group();
  const modelIndex=[0,1,2,2,3];
  const colors=['#e8ab56','#f3cc9b','#86b2ab','#6a9b96','#e1a76d'];
  const bands=phone?[-3.6,-1.45,.42,1.32,3.16]:[-4.65,-1.94,.17,1.36,3.75];
  const span=width*(phone?1.62:1.22), samplesPerWord=9;
  const steps=(sample.ids.length-1)*samplesPerWord;
  for (const [b,m] of modelIndex.entries()){
    const arr=sample.arrays[m];
    const states=new Float32Array(bytes,arr.offset,sample.ids.length*arr.width);
    const positions=[], indices=[], linePositions=[],lineColors=[];
    const tint=new Color(colors[b]);
    const thickness=(b===2||b===3?.87:1.94)*(phone?.85:1.12);
    for(let u=0;u<128;u++){
      const idx=u+(b===3?128:0);
      for(let k=0;k<=steps;k++){
        const phase=k/samplesPerWord;
        const j=Math.min(sample.ids.length-2,Math.floor(phase));
        const f=phase-j,s=f*f*(3-2*f);
        const a=states[j*arr.width+idx]*(1-s)+states[(j+1)*arr.width+idx]*s;
        // A zero activation lies on the middle of the sloping plate.
        const height=.96 + a*.93 + (.5-u/127)*.42;
        const x=(k/steps-.5)*span,z=bands[b]+(u/127-.5)*thickness;
        positions.push(x,height,z);
        const at=u*(steps+1)+k;
        if(u && k)indices.push(at-steps-2,at-1,at,at-steps-2,at,at-steps-1);
        if(k){
          linePositions.push(...positions.slice(-6,-3),x,height+.011,z);
          const v=.35+.63*(u%8===0?1:.38+.53*Math.abs(a));
          for(let n=0;n<2;n++)lineColors.push(tint.r*v,tint.g*v,tint.b*v);
        }
      }
    }
    const geometry=new BufferGeometry();
    geometry.setAttribute('position',new Float32BufferAttribute(positions,3));
    geometry.setIndex(indices);geometry.computeVertexNormals();
    const surface=new Mesh(geometry,new MeshStandardMaterial({color:new Color(colors[b]).multiplyScalar(.37),metalness:.27,roughness:.52,side:DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:2}));
    surface.receiveShadow=true;group.add(surface);
    const wire=new BufferGeometry();
    wire.setAttribute('position',new Float32BufferAttribute(linePositions,3));
    wire.setAttribute('color',new Float32BufferAttribute(lineColors,3));
    group.add(new LineSegments(wire,new LineBasicMaterial({vertexColors:true})));
  }
  return group;
}

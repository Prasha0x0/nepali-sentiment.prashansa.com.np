import {
  AmbientLight, DirectionalLight, Group, HemisphereLight, Mesh, OrthographicCamera,
  PCFShadowMap, PerspectiveCamera, PlaneGeometry, PointLight, Scene, Texture, WebGLRenderer,
  type Material
} from 'three';
import { timeline } from './timeline';
import { box, pressMaterials } from './materials';
import { castAlphabet, gauges, scoreRule, setType, type Sorts, type Score } from './press';
import { memoryField } from './memory';

async function asset(path:string){
  const response=await fetch(path);
  if(!response.ok) throw Error('Missing press asset');
  return response;
}
export async function loadData(){
  const [score,sorts,bytes]=await Promise.all([
    asset('/score.json').then(r=>r.json() as Promise<Score>),
    asset('/sorts.json').then(r=>r.json() as Promise<Sorts>),
    asset('/film-states.bin').then(r=>r.arrayBuffer()),
    document.fonts.load('20px Tiro','क'),document.fonts.load('20px Newsreader'),document.fonts.load('20px Manrope'),
  ]);
  return {score,sorts,bytes};
}
const smooth=(t:number)=>{const x=Math.max(0,Math.min(1,t));return x*x*(3-2*x);};
export function createScene(canvas:HTMLCanvasElement,{score,sorts,bytes}:Awaited<ReturnType<typeof loadData>>){
  const renderer=new WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'low-power'});
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=PCFShadowMap;
  renderer.setClearColor('#52402e');
  const world=new Scene(),camera=new PerspectiveCamera(31,1,.1,180);
  const materials=pressMaterials(),alphabet=castAlphabet(sorts);
  const bed=new Mesh(new PlaneGeometry(160,160),materials.stock);
  bed.rotation.x=-Math.PI/2;bed.receiveShadow=true;world.add(bed);
  const sky=new HemisphereLight('#ffead0','#49332d',1.14);
  const key=new DirectionalLight('#ffeac8',2.35);
  key.position.set(-7,9,-6);key.castShadow=true;
  const shadow=key.shadow.camera as OrthographicCamera;
  Object.assign(shadow,{left:-16,right:16,top:12,bottom:-12,near:.1,far:40});
  key.shadow.mapSize.set(2048,2048);key.shadow.normalBias=.009;key.shadow.bias=-.00022;
  const lamp=new PointLight('#ffba50',32,26,2);
  world.add(sky,key,lamp,new AmbientLight('#edccb4',.20));
  let panels=new Group();
  let meal:ReturnType<typeof setType>, meeting:ReturnType<typeof setType>;
  let closingField:Group,field:Group,dials:Group,rule:Group,aperture:Group;
  let width=0,height=0,viewWidth=1,phone=false,ratio=1,time=0;
  const counts=score.samples.map(s=>s.ids.length);
  const common=new Set<Material>([materials.stock,materials.brass,materials.bevel,materials.light,materials.ink,materials.gold]);
  const castGeometries=new Set(alphabet.values());
  function clearPanels(){
    world.remove(panels);
    panels.traverse(item=>{
      if(!('geometry' in item))return;
      const mesh=item as Mesh;
      if(!castGeometries.has(mesh.geometry as never))mesh.geometry.dispose();
      for(const mat of [mesh.material].flat()){
        if(common.has(mat))continue;
        if('map' in mat && mat.map instanceof Texture)mat.map.dispose();
        mat.dispose();
      }
    });
  }
  function compose(){
    clearPanels();panels=new Group();world.add(panels);
    meal=setType(score.samples[0],false,viewWidth,phone,sorts,alphabet,materials);
    meeting=setType(score.samples[1],true,viewWidth,phone,sorts,alphabet,materials);
    field=memoryField(score.samples[0],bytes,viewWidth,phone);
    dials=gauges(score,viewWidth,materials,phone);rule=scoreRule(score,viewWidth,materials);
    closingField=memoryField(score.samples[1],bytes,viewWidth,phone);
    panels.add(meal.group,field,dials,meeting.group,rule,closingField);
    aperture=new Group();
    const openingWidth=phone?2.6:4.2, openingHeight=2.15;
    for(const side of [-1,1]){
      box(aperture,materials.brass,side*openingWidth/2,openingHeight/2,0,.10,openingHeight,.20);
      box(aperture,materials.light,0,(side+1)*openingHeight/2,0,openingWidth,.09,.20);
    }
    field.add(aperture);
    // A narrow brass lip runs down the edge of each plate.
    for(const z of [-5.75,5.45]){
      box(field,materials.brass,0,.16,z,viewWidth*2,.23,.16);
      box(field,materials.light,0,.284,z,viewWidth*2,.018,.027);
    }
  }
  function seek(seconds:number){
    time=seconds;if(!width)return;
    const f=timeline(seconds,counts),t=f.t;
    const index=['line','memory','marks','meeting','rule'].indexOf(f.phase);
    panels.children.forEach((p,i)=>p.visible=i===index);
    let elevation=.96,yaw=.025,focusX=0,focusY=.14,focusZ=-.38,zoom=1;
    const offsets=[0,5,13,17,23,26], into=t-offsets[index], remaining=offsets[index+1]-t;
    // Travel along the rail at each cut, easing back into the next view.
    const cut= smooth(1-remaining/.55)-smooth(1-into/.55);
    focusX+=cut*viewWidth*(index===1?.23:.012);
    if(index===0){
      focusX+=(smooth(t/5)-.5)*viewWidth*.035;
      elevation=.95+smooth(t/5)*.07;
      zoom=.98+.03*smooth(t/5);
    }else if(index===1){
      elevation=(phone?.68:.49)+.075*f.progress;
      yaw=(phone?-.45:-.39)+f.progress*.18;focusY=.65;focusZ=-.45;
      focusX+=(f.progress-.5)*viewWidth*.24;
      zoom=phone?1.08:1.12;
      const unfold=smooth(into/1.55);
      field.scale.z=.035+.965*unfold;field.scale.y=.18+.82*unfold;
      aperture.visible=f.word===0;
      aperture.position.set(-viewWidth*.23,0,3.6+smooth(into/1.55)*15);
      // On entering the open first sort the camera crosses its plane.

    }else if(index===2){
      elevation=.43;yaw=-.04+.032*smooth(into/3);
      focusY=phone?1.64:2.48;focusZ=-.29;
      dials.scale.y=.06+.94*smooth(into/.85);
    }else if(index===3){
      elevation=1.15;yaw=.02;focusZ=phone?.92:.27;
      meeting.group.position.y=.25*(1-smooth(into/.7));
    }else{
      elevation=1.22;focusZ=-.75;zoom=1-.035*smooth(into/3);
    }
    // The final sentence leaves its own memory in the bed. The brass
    // baseline cuts through it as the surface is pressed back into paper.
    const flatten=smooth((t-22.3)/.52)*(1-smooth((t-23.1)/.52));
    closingField.visible=flatten>0;
    closingField.scale.y=.48*flatten;
    closingField.scale.z=.48+.25*flatten;
    closingField.position.y=-.21*(1-flatten);
    if(index===3) meeting.group.position.y-=smooth((t-22.3)/.6)*1.25;
    if(index===4) {
      const lift=smooth((t-25.1)/.9);
      rule.position.y=-lift*1.6;
      meal.group.visible=lift>0;
      meal.group.position.y=-(1-lift)*1.8;
      focusZ+=lift*.37; elevation+=(.95-elevation)*lift;
      for(const {mesh,index:i} of meal.faces)(mesh.material as Material[])[0]=i===0?materials.gold:materials.ink;
    } else {
      meal.group.position.y=0;
      rule.position.y=0;
    }
    if(index===0 || index===3){
      const active=index===3?meeting:meal;
      const word=index===0?Math.min(counts[0]-1,Math.floor(t/5*counts[0])):f.word;
      for(const {mesh,index:i} of active.faces)(mesh.material as Material[])[0]=i===word?materials.gold:materials.ink;
    }
    lamp.intensity=index===1?63:32;
    lamp.position.set(((index===1?f.progress:index===0?t/5:.45)-.5)*viewWidth,index===1?2.4:3.3,index===1?.1:-2.1);
    if (phone && height<690) {
      zoom *= index===0 || index===3 ? .78 : .85;
    }
    const distance=10.2/(2*Math.tan(31*Math.PI/360))/zoom;
    camera.position.set(focusX+distance*Math.cos(elevation)*Math.sin(yaw),focusY+distance*Math.sin(elevation),focusZ+distance*Math.cos(elevation)*Math.cos(yaw));
    camera.lookAt(focusX,focusY,focusZ);
    if(phone && height<690) camera.setViewOffset(width,height,0,height*.075,width,height);
    else camera.clearViewOffset();
    renderer.render(world,camera);
  }
  return {seek,resize(w:number,h:number){
    renderer.setPixelRatio(ratio);renderer.setSize(w,h,false);
    if(width!==w||height!==h){
      width=w;height=h;phone=w/h<.9;viewWidth=10.2*w/h;
      camera.aspect=w/h;camera.updateProjectionMatrix();compose();
    }
    seek(time);
  },setQuality(q:{pixelRatio:number;detail:number}){ratio=q.pixelRatio;},
  dispose(){
    clearPanels();bed.geometry.dispose();for(const mat of common)mat.dispose();
    for(const geometry of alphabet.values())geometry.dispose();
    materials.fibre.dispose();key.shadow.dispose();renderer.dispose();
  }};
}

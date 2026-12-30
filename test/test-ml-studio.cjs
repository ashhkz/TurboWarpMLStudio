/* Offline regression tests with a pixel-based canvas mock, not live camera or
   downloaded landmark models. Tests actual feature extraction/training/scanning. */
const vm=require('node:vm'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
let hooks,extension;
class PixelCanvas{
  constructor(w=1,h=1){this._width=w;this._height=h;this.data=new Uint8ClampedArray(w*h*4);this.calls=[];this.style={};this.ctx=this.makeContext();}
  set width(w){this._width=w|0;this.data=new Uint8ClampedArray(this._width*this._height*4);} get width(){return this._width;}
  set height(h){this._height=h|0;this.data=new Uint8ClampedArray(this._width*this._height*4);} get height(){return this._height;}
  getContext(){return this.ctx;}
  toDataURL(){return 'data:image/png;base64,AA==';}
  makeContext(){
    const canvas=this;
    return {clearRect(){canvas.data.fill(0);canvas.calls.push('clear');},getImageData(){return {data:canvas.data};},
      drawImage(src,...args){canvas.calls.push('image');let sx=0,sy=0,sw=src.width,sh=src.height,dx,dy,dw,dh;
        if(args.length===4)[dx,dy,dw,dh]=args;else [sx,sy,sw,sh,dx,dy,dw,dh]=args;
        // nearest-neighbor CPU resampling for deterministic test features
        for(let y=0;y<dh;y++)for(let x=0;x<dw;x++){
          const ix=Math.max(0,Math.min(src.width-1,Math.floor(sx+(x+.5)*sw/dw)));
          const iy=Math.max(0,Math.min(src.height-1,Math.floor(sy+(y+.5)*sh/dh)));
          const j=(iy*src.width+ix)*4,k=((y+dy)*canvas.width+(x+dx))*4;
          for(let c=0;c<4;c++)canvas.data[k+c]=src.data[j+c];
        }},
      beginPath(){},moveTo(){},lineTo(){canvas.calls.push('line');},stroke(){},arc(){canvas.calls.push('joint');},fill(){},strokeRect(){canvas.calls.push('box');},fillRect(){},fillText(){},measureText(t){return {width:String(t).length*7};}};
  }
}
const runtime={on(){},getTargetForStage(){return {extensionStorage:{}};}};
const source=fs.readFileSync(path.join(__dirname,'..','TurboWarp-ML-Studio.js'),'utf8');
const context={Scratch:{extensions:{unsandboxed:true,register(e){extension=e;}},BlockType:{COMMAND:'command',REPORTER:'reporter',BOOLEAN:'Boolean'},ArgumentType:{STRING:'string',NUMBER:'number'},vm:{runtime}},
document:{createElement(n){if(n==='canvas')return new PixelCanvas();return {};}},
window:{addEventListener(){}},performance,console,crypto:require('node:crypto').webcrypto,setTimeout,clearTimeout,URL,Blob,
test(v){hooks=v}};
const modified=source.replace("load().catch(e=>{extension.error=e.message;console.warn('ML Studio:',e);});","test({makeProject,train,compute,imageDescriptor,positiveSample,backgroundSample,detectObjects,scoreRegion,confirmObjectFrame,drawOverlay,normalizeLandmarks,cameraControls,landmarksVisible,landmarkPrefs,hasObjectGuard,validateObjectGuard,validateProject,scanBoxes,objectDist,expandObjectRows});");
assert.notEqual(modified,source);
vm.runInNewContext("let seed=152;Math.random=()=>((seed=(seed*1664525+1013904223)>>>0)/4294967296);\n"+modified,context);
const W=320,H=240;
function scene(variant,objects=[],distractor=false){
  const c=new PixelCanvas(W,H),d=c.data;
  const bgs=[[53,92,120],[100,133,142],[151,156,143],[61,81,82],[104,113,132],[126,150,161],[86,94,110],[164,165,164],[47,58,72]];
  const bg=bgs[variant%bgs.length];
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const n=(((x*13+y*19+variant*7)%17)-8)*.7+(Math.sin(x/19)+Math.cos(y/17))*4;
    let color=bg.map(z=>z+n);
    if(distractor&&x>30&&x<106&&y>50&&y<143)color=[90+n,182+n,45+n];
    for(const o of objects){if(x>=o.x&&x<o.x+o.w&&y>=o.y&&y<o.y+o.h){
      const u=(x-o.x)/o.w,v=(y-o.y)/o.h;
      if(o.kind==='other'){color=[227+n,66+n,70+n];if((u+v)>.9)color=[42+n,30+n,112+n];}
      else{color=[226+n,90+n,34+n];if(u<.12||u>.88||v<.10||v>.9)color=[49+n,35+n,29+n];if(u>.36&&u<.64&&v>.19&&v<.8)color=[240+n,225+n,178+n];if(v>.44&&v<.57)color=[28+n,37+n,45+n];}
    }}
    const k=(y*W+x)*4;d[k]=color[0];d[k+1]=color[1];d[k+2]=color[2];d[k+3]=255;
  }return c;
}
(async()=>{
  const {makeProject,train,positiveSample,backgroundSample,detectObjects,scoreRegion,confirmObjectFrame,drawOverlay,normalizeLandmarks,cameraControls,landmarkPrefs,hasObjectGuard,validateObjectGuard,validateProject}=hooks;
  const p=makeProject('Test object','object');p.classes[0].name='Target';p.config.epochs=32;p.config.validation=.2;
  for(let i=0;i<6;i++){const o={x:65+i*7,y:55+i*4,w:88+i*2,h:100+i};p.classes[0].samples.push(positiveSample(scene(i,[o]),o));p.classes[1].samples.push(backgroundSample(scene(i,[],i%2===0)));}
  p.model=await train(p);assert(hasObjectGuard(p.model));assert(validateObjectGuard(p.model));
  assert.equal(p.classes[1].samples[0].negatives.length,40);
  console.log('Detector validation:',p.model.detector.validation,'radius:',p.model.detector.classes[0].radius,'floor:',p.model.detector.classes[0].floor);
  const clean=await detectObjects(p.model,scene(6),85,1);const clutter=await detectObjects(p.model,scene(7,[],true),85,1);const unknown=await detectObjects(p.model,scene(8,[{x:103,y:70,w:92,h:104,kind:'other'}]),85,1);
  console.log('Empty:',clean,'clutter:',clutter,'unrelated:',unknown);
  assert.equal(clean.length,0);assert.equal(clutter.length,0);assert.equal(unknown.length,0);
  const target={x:113,y:69,w:94,h:103};
  const hit=await detectObjects(p.model,scene(7,[target]),85,1);
  console.log('Target:',hit);assert.equal(hit.length,1);assert.equal(hit[0].label,'Target');
  const center={x:(target.x+target.w/2)/W,y:(target.y+target.h/2)/H};
  assert(Math.abs(hit[0].x+hit[0].w/2-center.x)<.13&&Math.abs(hit[0].y+hit[0].h/2-center.y)<.13,'Bounding box overlaps target');
  const two=scene(3,[{x:38,y:55,w:88,h:100},{x:200,y:95,w:94,h:104}]);
  const oneMax=await detectObjects(p.model,two,85,1),twoMax=await detectObjects(p.model,two,85,2);
  console.log('One max:',oneMax.length,'Two max:',twoMax.length);assert.equal(oneMax.length,1);assert(twoMax.length>=1&&twoMax.length<=2,'Keep instance counts within the specified limit');
  assert.equal(confirmObjectFrame('a',hit,100).length,0);assert.equal(confirmObjectFrame('a',hit,700).length,1);assert.equal(confirmObjectFrame('a',[],1400).length,0);assert.equal(confirmObjectFrame('a',hit,2000).length,0);
  const legacy={...p.model};delete legacy.detector;await assert.rejects(()=>detectObjects(legacy,scene(1),85,1),/retraining/);
  // Export model-only metadata and restore; no training images required for prediction.
  const attached=JSON.parse(JSON.stringify({...p,classes:p.classes.map(c=>({...c,samples:[]}))}));assert(hasObjectGuard(validateProject(attached).model));
  // Landmark joint and skeleton drawing is separate from feature capture; checkbox
  // only controls rendering, not the training vector.
  for(const [type,n] of [['pose',17],['hand',21]]){
    const project=makeProject(type,type),points=Array.from({length:n},(_,i)=>({x:10+(i%5)*18,y:20+Math.floor(i/5)*25,score:1}));
    points[0].score=.01;
    const c=new PixelCanvas(320,240),r={points,width:320,height:240};
    drawOverlay(c,r,type,true);assert.equal(c.calls.filter(v=>v==='joint').length,n-1);assert(c.calls.includes('line'));
    c.calls=[];drawOverlay(c,r,type,false);assert(!c.calls.includes('joint'));assert(!c.calls.includes('line'));
    const vec=normalizeLandmarks(points,n);assert.equal(vec.length,n*3);
    assert(cameraControls(project).includes('Show landmarks'));landmarkPrefs.set(project.id,false);assert(!cameraControls(project).includes('type="checkbox" checked'));
  }
  // Other model types still train.
  const num=makeProject('Numbers','numbers');num.config.epochs=12;num.classes[0].samples=[{x:[0,0]},{x:[.1,.2]},{x:[.2,.1]}];num.classes[1].samples=[{x:[9,9]},{x:[9.1,8.9]},{x:[8.9,9.1]}];num.model=await train(num);assert.equal(hooks.compute(num.model,[9,9]).label,num.classes[1].name);
  const opcodes=extension.getInfo().blocks;assert(opcodes.some(b=>b.opcode==='setInstances'));assert(opcodes.some(b=>b.opcode==='setThreshold'&&b.arguments.N.defaultValue===85));
  console.log('PASS: actual region-based training and synthetic scene detection, background/unknown rejection, instance limits, temporal confirmation, landmark rendering/toggle, model-only compatibility and number classification.');
})().catch(e=>{console.error(e);process.exitCode=1});

// Run from the repository root with @oai/artifact-tool available to Node.
import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const p = Presentation.create({slideSize:{width:1280,height:720}});
const C = {bg:"#F5F7F5",ink:"#142D38",muted:"#45616B",teal:"#087E80",light:"#DCEBE7",white:"#FFFFFF",dark:"#10333D",amber:"#B56819"};
const noLine = {style:"solid",fill:"none",width:0};
function box(s,x,y,w,h,fill) {
  return s.shapes.add({geometry:"rect",position:{left:x,top:y,width:w,height:h},fill,line:noLine});
}
function txt(s,t,x,y,w,h,sz=20,color=C.ink,bold=false) {
  const a=s.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:noLine});
  a.text=t;
  a.text.style={fontFamily:"Arial",fontSize:sz+"pt",color,bold};
  return a;
}
function page(k,title,source) {
  const s=p.slides.add(); s.background.fill=C.bg;
  box(s,0,0,1280,9,C.teal);
  txt(s,"CSE281   /   "+k,64,30,1100,28,13,C.teal,true);
  txt(s,title,64,65,1160,68,32,C.ink,true);
  box(s,64,660,1152,1,C.light);
  txt(s,source,64,670,1080,28,11,C.muted);
  txt(s,String(p.slides.items.length).padStart(2,"0"),1155,668,60,28,12,C.teal,true);
  return s;
}
async function image(s,file,x,y,w,h) {
  const bytes=await fs.readFile(file);
  s.images.add({blob:new Uint8Array(bytes),contentType:"image/png",alt:path.basename(file),fit:"contain",position:{left:x,top:y,width:w,height:h}});
}
function item(s,n,title,body,y) {
  txt(s,n,68,y,62,46,22,C.teal,true);
  txt(s,title,144,y,1000,42,23,C.ink,true);
  txt(s,body,144,y+43,1000,63,17,C.muted);
}
{
  const s=p.slides.add(); s.background.fill=C.dark;
  box(s,64,90,8,480,C.teal);
  txt(s,"CSE281  /  DIGITAL IMAGE PROCESSING",100,96,1000,40,16,"#7CD2C6",true);
  txt(s,"Concrete crack\nsegmentation",100,180,1090,190,48,C.white,true);
  txt(s,"Classical image processing · Final project",100,385,1030,55,23,"#DCEBE7");
  txt(s,"Alamein International University",100,540,1050,36,17,"#DCEBE7");
  txt(s,"Ahmed Abdelrahman  ·  Mohamed Tamer  ·  Yousef Walled\nOmar Ashraf Elsaed  ·  Mohamed Hosny",100,590,1100,80,15,"#DCEBE7");
}
{
  const s=page("01  PROBLEM","From a photograph to a crack mask","Source: report/CSE281_Final_Report.pdf, sections 1–2");
  item(s,"01","Input","Concrete photographs with uneven lighting and textured surfaces.",165);
  item(s,"02","Output","A binary mask, crack-area ratio and connected-component measurements.",310);
  item(s,"03","Evaluation","458 labelled pairs · 321 development / 137 held-out · seed 42.",455);
}
{
  const s=page("02  ANALYSIS","Image characteristics guide the pipeline","Source: experiments/results/analysis/low_contrast.png");
  await image(s,"experiments/results/analysis/low_contrast.png",60,155,720,470);
  txt(s,"Low contrast",815,190,390,45,23,C.teal,true);
  txt(s,"Intensity overlap makes a single global threshold fragile.",815,245,380,105,19,C.muted);
  txt(s,"Frequency content",815,380,390,45,23,C.teal,true);
  txt(s,"Low-pass filtering reduces texture while risking thin detail.",815,435,380,120,19,C.muted);
}
{
  const s=page("03  METHOD","The frozen pipeline","Source: configs/final.json · src/pipeline.py");
  const stages=[["01","Butterworth","Cutoff 40 · order 2"],["02","Gamma + Gaussian","γ 1.15 · 3×3, σ 0.8"],["03","Local threshold","Gaussian · block 15 · C 4"],["04","Morphology","Close 3×3 · fill · remove <4"]];
  stages.forEach(([n,a,b],i)=>{
    const x=64+(i%2)*586,y=170+Math.floor(i/2)*220;
    box(s,x,y,556,185,C.light);
    txt(s,n,x+20,y+16,70,35,16,C.teal,true);
    txt(s,a,x+20,y+54,520,52,23,C.ink,true);
    txt(s,b,x+20,y+113,520,45,17,C.muted);
  });
}
{
  const s=page("04  DEVELOPMENT","Compare methods on development data","Source: experiments/milestone4_log.csv · development_comparison.png");
  await image(s,"experiments/development_comparison.png",65,155,760,460);
  txt(s,"0.4209",860,190,340,76,34,C.teal,true);
  txt(s,"Mean development IoU for the selected filtered C configuration.",860,282,340,130,18,C.muted);
  txt(s,"Parameters were frozen before held-out evaluation.",860,450,340,105,17,C.ink,true);
}
{
  const s=page("05  TEST RESULTS","Final C improves held-out overlap","Source: experiments/results/final/summary.json · 137 held-out images");
  const bars=[["Fixed threshold",0.3844,C.muted],["Otsu + opening",0.0714,C.muted],["Final pipeline C",0.4343,C.teal]];
  bars.forEach(([label,v,col],i)=>{
    const y=195+i*125;
    txt(s,label,68,y,320,42,20,C.ink,true);
    box(s,390,y+3,Math.round(v*1500),42,col);
    txt(s,v.toFixed(4),1060,y,140,42,19,col,true);
  });
  txt(s,"Mean pixel IoU · final SD 0.1204 · about 0.060 s/image on the recorded machine",68,590,1130,45,16,C.muted);
}
{
  const s=page("06  LIMITATIONS","Failures show where the method struggles","Source: experiments/results/final/failure_review.csv · case 297");
  await image(s,"experiments/results/final/failure_cases/297.png",60,160,770,400);
  txt(s,"IoU 0.1263",850,190,350,50,24,C.teal,true);
  txt(s,"Faint crack segments are missed. Texture and wide regions also appear in the 20 reviewed cases.",850,255,350,190,18,C.muted);
  txt(s,"Future changes require development validation.",850,475,350,90,16,C.ink,true);
}
{
  const s=page("07  BONUS","Measured compression and speed","Source: experiments/bonus_summary.json · 32 development images");
  item(s,"01","24.5× lossless RLE vs uint8 masks","All 32 masks round-tripped exactly. PNG was smaller than RLE on this sample.",165);
  item(s,"02","43.5× hole-filling speedup","SciPy and reference outputs matched. Timing compares the same masks and operation.",315);
  txt(s,"CI runs the unit tests on pushes and pull requests.",145,495,1000,55,18,C.ink,true);
}
{
  const s=page("08  LIVE DEMO","Run and inspect one image","Source: README.md · src/run_pipeline.py");
  txt(s,"python -m src.run_pipeline image.jpg",68,180,1130,50,24,C.teal,true);
  txt(s,"--config configs/final.json --output mask.png --stages-dir stages",68,240,1140,50,18,C.ink);
  item(s,"01","Inspect the mask and intermediate stages","Check the input, threshold mask and final mask for missed cracks and false positives.",330);
  txt(s,"The CLI also prints area ratio, component count and stage timings.",145,500,1000,65,17,C.muted);
}
{
  const s=page("09  TEAM","Work packages and reproducibility","Source: README.md · Milestone 3 allocation · commit history");
  const roles=[["Ahmed Abdelrahman","Integration, data, baselines, enhancement"],["Mohamed Tamer","Restoration and frequency processing"],["Yousef Walled","Segmentation"],["Omar Ashraf Elsaed","Morphology, measurement and evaluation"],["Mohamed Hosny","Dataset readiness and experiment reporting"]];
  roles.forEach(([a,b],i)=>{
    const y=160+i*84;
    if(i%2===0)box(s,64,y,1152,76,C.light);
    txt(s,a,82,y+14,375,46,19,C.ink,true);
    txt(s,b,480,y+14,710,46,18,C.muted);
  });
}
const out=path.resolve("report/CSE281_Final_Presentation.pptx");
await (await PresentationFile.exportPptx(p)).save(out);
if(process.env.RENDER_SLIDES) {
  const dir=process.env.RENDER_SLIDES; await fs.mkdir(dir,{recursive:true});
  for(const [i,s] of p.slides.items.entries()){
    const png=await p.export({slide:s,format:"png",scale:1});
    await fs.writeFile(path.join(dir,String(i+1).padStart(2,"0")+".png"),new Uint8Array(await png.arrayBuffer()));
  }
}
console.log(out);

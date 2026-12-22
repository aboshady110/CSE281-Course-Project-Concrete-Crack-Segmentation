// Build the final discussion deck from the project's labelled evidence images.
import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const p = Presentation.create({slideSize:{width:1280,height:720}});
const C={bg:"#F3F6F4",ink:"#102E39",muted:"#48636B",teal:"#087F79",
  dark:"#102E39",light:"#DFEBE7",white:"#FFFFFF",accent:"#55C6B3"};
const none={style:"solid",fill:"none",width:0};
const assets=path.resolve("report/presentation_assets");
function rect(s,x,y,w,h,color){
  return s.shapes.add({geometry:"rect",position:{left:x,top:y,width:w,height:h},fill:color,line:none});
}
function text(s,t,x,y,w,h,size=20,color=C.ink,bold=false){
  const q=s.shapes.add({name:"Text",geometry:"textbox",position:{left:x,top:y,width:w,height:h},
    fill:"none",line:none});
  q.text=t; q.text.style={typeface:"Arial",fontSize:size+"pt",color,bold}; return q;
}
async function pic(s,file,x,y,w,h){
  const b=await fs.readFile(file);
  const iw=b.readUInt32BE(16), ih=b.readUInt32BE(20);
  const scale=Math.min(w/iw,h/ih), ww=iw*scale, hh=ih*scale;
  s.images.add({blob:new Uint8Array(b),contentType:"image/png",alt:path.basename(file),
    fit:"contain",position:{left:x+(w-ww)/2,top:y+(h-hh)/2,width:ww,height:hh}});
}
function notes(s,body,source){s.speakerNotes.text=body+"\n\nEvidence: "+source;}
function page(role,title,subtitle,source){
  const s=p.slides.add();s.background.fill=C.bg;
  rect(s,0,0,1280,8,C.teal);
  text(s,role,64,27,1120,30,14,C.teal,true);
  text(s,title,64,60,1152,58,31,C.ink,true);
  text(s,subtitle,64,120,1152,38,17,C.muted);
  rect(s,64,663,1152,1,C.light);
  text(s,source,64,672,1070,27,10,C.muted);
  text(s,String(p.slides.items.length).padStart(2,"0"),1154,670,60,30,12,C.teal,true);
  return s;
}
async function evidence(role,title,sub,file,caption,source,script){
  const s=page(role,title,sub,source);
  await pic(s,path.join(assets,file),64,164,1152,408);
  rect(s,64,588,1152,57,C.light);
  text(s,caption,80,600,1120,42,17,C.ink,true);
  notes(s,script,source);
}
async function code(role,title,sub,file,caption,source,script){
  const s=page(role,title,sub,source);
  await pic(s,path.join(assets,file),64,166,1152,390);
  rect(s,64,579,1152,66,C.light);
  text(s,caption,80,592,1120,47,17,C.ink,true);
  notes(s,script,source);
}
const A="01  /  Ahmed Abdelrahman  /  Integration and data";
const T="02  /  Mohamed Tamer  /  Restoration and frequency";
const Y="03  /  Yousef Walled  /  Segmentation";
const O="04  /  Omar Ashraf Elsaed  /  Morphology and evaluation";
const H="05  /  Mohamed Hosny  /  Dataset readiness and experiments";
{
  const s=p.slides.add(); s.background.fill=C.dark;
  await pic(s,path.join(assets,"hero.png"),650,72,566,566);
  rect(s,64,93,7,475,C.teal);
  text(s,"CSE281  /  FINAL DISCUSSION",91,95,530,40,15,C.accent,true);
  text(s,"Concrete crack\nsegmentation",91,182,555,176,42,C.white,true);
  text(s,"Classical image processing",91,380,530,52,23,C.light);
  text(s,"Alamein International University",91,505,530,38,16,C.light);
  text(s,"Five work packages  |  Final project",91,554,530,40,15,C.accent);
  notes(s,"Opening, 20 seconds. Introduce the inspection problem and hand over to Ahmed.",
    "report/presentation_assets/hero.png; development image 402, overlay generated from frozen pipeline.");
}
await evidence(A,"Problem, data and outputs","A concrete photograph becomes a binary mask and area measurement.",
  "input.png","321 development images: median range of tile means was 48.6 intensity units.",
  "Development image 402  |  src/data.py, src/pipeline.py",
  "Explain the inspection user, missed-crack and false-positive costs. Point to the input, reference and prediction. The development diagnostic measured a median tile-mean range of 48.6 intensity units. This is a proxy for illumination variation and also reflects texture.");
await code(A,"Pipeline C connects the stages","The integration returns intermediate images, parameters and timings.",
  "code_integration.png","The stage dictionary preserves the images needed to inspect each step.",
  "src/pipeline.py  |  source excerpt",
  "Walk through frequency filtering, gamma, smoothing, thresholding and morphology. Explain why stage outputs aid debugging.");
await code(A,"The CLI returns measurements","A single command processes a new image and exports the mask.",
  "terminal.png","For image 402, the predicted crack area is 1.71% of pixels.",
  "src/run_pipeline.py  |  CLI output, selected fields  |  image 402",
  "Show the actual CLI output. Area ratio is a fraction of pixels and component count is the number of connected regions. The live demo can be run after the final slide.");
await evidence(T,"Noise affects crack continuity","A controlled salt-and-pepper example uses level 0.10 and seed 42.",
  "restoration.png","Example PSNR rises from 14.96 dB to 33.61 dB after median filtering.",
  "src/restoration.py, src/data.py  |  development image 402",
  "Explain why a median replaces isolated extreme values. These PSNR values compare the synthetic noisy and restored images with the clean reference.");
await code(T,"Butterworth low-pass filtering","The cutoff controls how strongly high spatial frequencies are attenuated.",
  "code_frequency.png","H = 1 / [1 + (D / D0)^(2n)]  |  Final settings: D0 = 40, n = 2.",
  "src/frequency.py  |  source excerpt",
  "Explain the centered frequency distance D. At D equal to D0 the response is 0.5. The filter can suppress texture and also thin detail.");
await evidence(T,"Frequency filtering changes the spectrum","Log magnitude makes the frequency distribution visible.",
  "frequency.png","The filtered spectrum has less high-frequency content.",
  "src/frequency.py  |  development image 402",
  "Point out the center of the spectrum and the attenuation away from it. The two spectra are independently normalized for display.");
await evidence(Y,"Local thresholds handle uneven light","The three masks below use the same smoothed development image.",
  "thresholds.png","Adaptive Gaussian thresholding follows local intensity variation.",
  "src/segmentation.py  |  development image 402",
  "Compare global, Otsu and local thresholds. Explain why the global method can mark a large dark region as crack.");
await code(Y,"Adaptive threshold implementation","The local mean is rounded before the dark-pixel comparison.",
  "code_threshold.png","The frozen configuration uses a 15x15 Gaussian window and offset 4.",
  "src/segmentation.py  |  source excerpt",
  "Explain the replicated border and the comparison to local mean minus offset. The implementation uses OpenCV to accelerate large windows.");
await evidence(Y,"Edges are useful diagnostic cues","Sobel highlights local intensity changes on the smoothed input.",
  "edges.png","The final mask adds region refinement after thresholding.",
  "src/segmentation.py, src/pipeline.py  |  development image 402",
  "Explain that Sobel estimates gradients. Edge maps can contain texture and do not directly represent the full crack region.");
await evidence(O,"Morphology refines the mask","Closing links nearby foreground pixels before filling and size filtering.",
  "morphology.png","The final mask removes components smaller than four pixels.",
  "src/morphology.py, configs/final.json  |  development image 402",
  "Explain dilation followed by erosion, hole filling and component removal. Small legitimate cracks can also be removed.");
await code(O,"IoU measures pixel overlap","The intersection is divided by the union of the predicted and reference masks.",
  "code_metrics.png","Example: A = {1,2,3}, B = {2,3,4} gives IoU = 2 / 4 = 0.5.",
  "src/metrics.py  |  source excerpt",
  "Explain shape validation and the empty-mask convention. IoU penalizes both missed and extra crack pixels.");
{
  const source="experiments/results/final/failure_cases/297.png";
  const s=page(O,"Failure cases reveal missed cracks","Held-out case 297  |  IoU 0.1263",source);
  await pic(s,path.resolve(source),64,180,795,370);
  text(s,"Observed issue",884,211,326,45,21,C.teal,true);
  text(s,"Faint crack segments are missing from the prediction.",884,264,325,115,19,C.ink);
  text(s,"Future work",884,405,326,42,21,C.teal,true);
  text(s,"Evaluate contrast or multi-scale line filters on new development data.",884,455,325,130,18,C.muted);
  notes(s,"Use the input and reference to show the missed region. This case was selected from the recorded failure review. Proposed changes require fresh validation.",source);
}
await code(H,"A fixed split protects evaluation","Seed 42 produces 321 development and 137 held-out image-mask pairs.",
  "code_split.png","Pairs are matched by filename stem, then shuffled with a fixed seed.",
  "src/data.py  |  source excerpt",
  "Explain pairing, nearest-neighbor mask resizing and the fixed split. Parameter selection uses development data.");
await code(H,"Experiments record each change","The post-freeze study changes one stage at a time on development data.",
  "code_experiment.png","Removing gamma scored 0.4406 on development; the frozen result remains documented.",
  "experiments/final_ablation.py  |  experiments/milestone5_log.csv",
  "Explain the log fields, seeds, timing and IoU. The post-freeze sensitivity finding is recorded for future validation.");
{
  const s=page(H,"Final C improves held-out IoU","The frozen pipeline is evaluated on 137 held-out images.",
    "experiments/results/final/summary.json  |  experiments/bonus_summary.json");
  await pic(s,path.join(assets,"heldout.png"),64,185,820,350);
  text(s,"Bonus evidence",905,199,300,43,21,C.teal,true);
  text(s,"24.5x lossless RLE vs uint8 masks\n\n43.5x hole-fill speedup in the recorded run\n\n56 unit tests passed",905,255,300,260,18,C.ink);
  rect(s,64,568,1152,76,C.light);
  text(s,"Live demo: open Image Processing Lab, process a new image and evaluate CrackForest.",80,583,1120,55,17,C.ink,true);
  notes(s,"Close with the held-out comparison and limitations. Open the local GUI with Start_CSE281_GUI.cmd. Press Optimize performance to activate the faster path. Process an unseen image, demonstrate lossless compression and the before/after benchmark, then evaluate CrackForest. Its 118-image mean IoU for C was 0.1785. Show case 297 if asked about failures.",
    "experiments/results/final/summary.json; experiments/bonus_summary.json; tests/");
}
const out=process.env.DECK_OUTPUT || path.resolve("report/CSE281_Final_Presentation.pptx");
await (await PresentationFile.exportPptx(p)).save(out);
if(process.env.RENDER_SLIDES){
  const dir=process.env.RENDER_SLIDES;await fs.mkdir(dir,{recursive:true});
  for(const [i,s] of p.slides.items.entries()){
    const png=await p.export({slide:s,format:"png",scale:1});
    await fs.writeFile(path.join(dir,String(i+1).padStart(2,"0")+".png"),
      new Uint8Array(await png.arrayBuffer()));
  }
}
console.log(out);

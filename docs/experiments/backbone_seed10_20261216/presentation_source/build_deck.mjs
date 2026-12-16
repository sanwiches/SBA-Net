import fs from 'node:fs/promises';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {Presentation,PresentationFile,FileBlob} from '@oai/artifact-tool';
const BUILD=path.dirname(fileURLToPath(import.meta.url));
const TASK=path.dirname(BUILD),ROOT=path.dirname(TASK);
const SKILL=process.env.PRESENTATIONS_SKILL_ROOT;
const RPY=process.env.RUNTIME_PYTHON;
const helpers=await import(pathToFileURL(path.join(SKILL,'container_tools/artifact_tool_utils.mjs')).href);
const layouts=await import(pathToFileURL(path.join(SKILL,'container_tools/native_layout_slots.mjs')).href);
const {resolvePresentationFont,applyPresentationChartFont,makeSpeakerNotesParagraphs,finalizePresentation}=helpers;
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=layouts;
const D=JSON.parse(await fs.readFile(path.join(BUILD,'deck_data.json'),'utf8'));
const FONT=resolvePresentationFont({fontFamily:'Microsoft YaHei'});
const C={navy:'#142C4B',teal:'#087F78',orange:'#D97C3F',muted:'#65758A',light:'#EDF3F8',line:'#D5E0EA',white:'#FFFFFF',black:'#1D2A39'};
const p=Presentation.create({slideSize:{width:1280,height:720}});
p.theme.defaultFont=FONT;
const bodyMaster=p.masters.add('Research body');
addSlideNumber(bodyMaster,{position:{left:1214,top:671,width:30,height:24},style:{fontFamily:FONT,fontSize:'10.5pt',color:C.muted,insets:0,alignment:'right'}});
const bodyLayout=p.layouts.add('Research evidence');bodyLayout.setParentLayoutId(bodyMaster.id);
const titleSlot=defineLayoutSlot(bodyLayout,{name:'Title',type:'title',index:0,position:{left:56,top:38,width:1168,height:64},style:{fontFamily:FONT,fontSize:'32pt',bold:true,color:C.navy,insets:0}});
const subtitleSlot=defineLayoutSlot(bodyLayout,{name:'Subtitle',type:'subtitle',index:1,position:{left:56,top:111,width:1168,height:48},style:{fontFamily:FONT,fontSize:'17pt',color:C.muted,insets:0}});
const sourceSlot=defineLayoutSlot(bodyLayout,{name:'Source footnote',type:'body',index:2,position:{left:56,top:669,width:1120,height:28},style:{fontFamily:FONT,fontSize:'10.5pt',color:C.muted,insets:0}});
const coverMaster=p.masters.add('Research cover');
const coverLayout=p.layouts.add('Photographic research cover');coverLayout.setParentLayoutId(coverMaster.id);
const coverTitle=defineLayoutSlot(coverLayout,{name:'Title',type:'title',index:0,position:{left:64,top:184,width:540,height:176},style:{fontFamily:FONT,fontSize:'42pt',bold:true,color:C.navy,insets:0}});

function shape(slide,name,x,y,w,h,fill='none',geometry='rect',lineFill='none',lineWidth=0){return slide.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:lineFill,width:lineWidth}});}
function text(slide,name,value,x,y,w,h,size=18,color=C.black,bold=false,extra={}){
 const s=shape(slide,name,x,y,w,h);s.text=value;s.text.style={fontFamily:FONT,fontSize:`${size}pt`,color,bold,insets:0,...extra};return s;
}
function panel(slide,value,x,y,w){text(slide,'Panel heading '+value,value,x,y,w,32,18.5,C.navy,false);shape(slide,'Panel rule '+value,x,y+34,w,1,C.line);}
function image(slide,name,file,x,y,w,h,fit='contain'){return slide.images.add({blob:new Uint8Array(readFileSync(path.join(BUILD,'assets',file))),contentType:file.endsWith('.jpg')?'image/jpeg':'image/png',name,alt:name,fit,position:{left:x,top:y,width:w,height:h}});}
function table(slide,values,x,y,w,h,widths,highlight=-1,size=17){
 const t=slide.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});
 t.styleOptions={headerRow:true,bandedRows:false};
 t.borders.assign({style:'solid',fill:C.line,width:1});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
   let cell=t.getCell(r,c);cell.fill=r===0?C.navy:r===highlight?'#E5F3EF':C.white;
   cell.text.style={fontFamily:FONT,fontSize:`${r===0?17:size}pt`,color:r===0?C.white:C.navy,bold:r===0||r===highlight,alignment:c===0?'left':'right',verticalAlignment:'middle'};
 }
 return t;
}
function notes(slide,num){slide.speakerNotes.text=makeSpeakerNotesParagraphs({cues:D.slides[num-1].notes,sources:D.slides[num-1].sources});}
function body(num,source){
 const s=p.slides.add({layoutId:bodyLayout.id});s.background.fill=C.white;
 fillLayoutSlot(s,titleSlot,D.slides[num-1].title);fillLayoutSlot(s,subtitleSlot,D.slides[num-1].subtitle);
 fillLayoutSlot(s,sourceSlot,source);notes(s,num);return s;
}
function labels(numberFormat){return {showValue:true,position:'outEnd',showLegendKey:false,showCategoryName:false,showSeriesName:false,showPercent:false,showBubbleSize:false,numberFormatCode:numberFormat,numberFormatSourceLinked:false,textStyle:{typeface:FONT,fontSize:'15pt',fill:C.navy}};}
function bar(slide,values,x,y,w,h,max,fmt,seriesName){
 const ch=slide.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories:['SMT','PVTv2','Trans','P2T'],series:[{name:seriesName,values,fill:'#8DA4B7',valuesFormatCode:fmt}],hasLegend:false,
  barOptions:{direction:'column',grouping:'clustered',gapWidth:100},dataLabels:labels(fmt),
  xAxis:{textStyle:{typeface:FONT,fontSize:'15pt',fill:C.navy},line:{style:'solid',fill:C.line,width:1}},
  yAxis:{min:0,max,numberFormatCode:fmt,textStyle:{typeface:FONT,fontSize:'14pt',fill:C.muted},majorGridlines:{style:'solid',fill:C.line,width:1}},
  chartFill:C.white,plotAreaFill:C.white,chartLine:{style:'solid',fill:'none',width:0},plotAreaLine:{style:'solid',fill:'none',width:0}});
 ch.series.getItemAt(0).apply({name:seriesName,points:[{idx:2,fill:C.teal}]});applyPresentationChartFont(ch,{fontFamily:FONT});return ch;
}

// 1 Dedicated cover
{
 const s=p.slides.add({layoutId:coverLayout.id});s.background.fill=C.white;
 image(s,'遥感岛屿原图','0146_rgb.jpg',640,0,640,720,'cover');
 fillLayoutSlot(s,coverTitle,'SBA-Net骨干替换\n阶段汇报');
 text(s,'Subtitle','四组实验复现、误差诊断\n与下一步验证',64,389,520,88,21,C.muted);
 text(s,'Audience','课题组阶段汇报',64,74,460,40,18,C.teal,true);
 text(s,'Presenter','汇报人：胡心彤',64,595,480,36,18,C.navy);
 text(s,'Date','2026年12月16日',64,639,480,32,16,C.muted,false,{italic:true});
 notes(s,1);
}
// 2 Protocol and controlled interface
{
 const s=body(2,'来源：四组实验配置与归档记录。计划5组，已完成4组，PKINet-S等待预训练权重');
 const nodes=[['RGB输入\n352×352',56,180],['候选编码器\n四阶段特征',278,236],['共同适配接口\n五级特征对齐',556,240],['SBA显著性解码\n与边界分支',838,386]];
 nodes.forEach(([label,x,w],i)=>{let b=shape(s,'Flow '+i,x,218,w,114,i===1?'#E5F3EF':C.light,'rect',C.line,1);b.text=label;b.text.style={fontFamily:FONT,fontSize:'20pt',color:C.navy,alignment:'center',verticalAlignment:'middle',insets:10};if(i<3)shape(s,'Flow arrow '+i,x+w+8,260,28,24,C.teal,'rightArrow');});
 panel(s,'数据与训练预算',56,388,550);panel(s,'共同训练设置',670,388,554);
 text(s,'Protocol left','训练 / 测试：1400 / 600\n输入：352×352，真实batch4\nseed10，每组80轮',56,445,550,170,20,C.black);
 text(s,'Protocol right','Adam，初始学习率0.0001\nFP32与激活重计算，关闭算法搜索\n保留原SBA损失，区域辅助权重为0',670,445,554,170,20,C.black);
}
// 3 Overall result table and benchmark qualification
{
 const s=body(3,'来源：四组固定80轮评估、600图独立复算及历史MiT对照。历史GT统一后改善方向不变');
 table(s,D.overall_table,56,205,838,354,[258,145,145,145,145],4,17);
 panel(s,'相对历史MiT参考',932,188,292);
 text(s,'wF gain','+1.97',932,249,292,80,44,C.teal,true);
 text(s,'wF gain unit','wF提高约1.97个百分点',932,334,292,50,17,C.navy);
 text(s,'MAE gain label','MAE下降',932,415,292,38,18.5,C.navy);
 text(s,'MAE gain','0.00010986',932,460,292,60,28,C.teal,true);
 text(s,'Single seed qualification','单种子结果\n同设置MiT对照待补',932,553,292,64,17,C.muted);
 text(s,'Result implication','保留TransNeXt-Micro，继续检验局部失败与收益稳定性',56,591,838,50,20,C.navy);
}
// 4 Reproduction proof
{
 const s=body(4,'来源：600张预测与GT逐图复算，评分库核心源码摘要与历史记录一致');
 table(s,D.replication_table,56,214,754,282,[170,292,292],-1,16.5);
 text(s,'Exact reproduction','最大绝对差 0.0',56,545,754,70,32,C.teal,true);
 panel(s,'GT差异的实际影响',864,196,360);
 text(s,'GT difference count','5图，13个像素',864,255,360,60,26,C.navy,true);
 text(s,'GT impact','统一历史GT口径后\nwF变化约0.0000010\nMAE变化约0.0000000017',864,345,360,150,18.5,C.black);
 text(s,'GT impact conclusion','九项改善方向保持一致',864,545,360,54,20,C.teal,true);
}
// 5 Native editable comparison charts
{
 const s=body(5,'来源：217张图级小前景统计。GT占比≤1%，不等同于实例尺度。低召回定义为recall<0.5');
 panel(s,'小前景平均IoU',56,182,548);panel(s,'低召回图数',676,182,548);
 bar(s,D.small_iou,56,225,548,326,1,'0.000','小前景平均IoU');
 bar(s,D.small_low_recall,676,225,548,326,24,'0','低召回图数');
 text(s,'FP reduction context','小前景FP像素净减66.35%，其中83.8%的净减量来自1570、1571两图',56,583,1168,58,18.5,C.navy);
}
// 6 Weak-response and failed-region examples
{
 const s=body(6,'来源：0250、0842原图与保存掩膜。低阈值和测试GT选阈只用于诊断，不作新模型成绩');
 const xs=[56,270,484,698];
 ['原图','GT','Trans原灰度','阈值1诊断'].forEach((h,i)=>text(s,'Panel heading '+h,h,xs[i],178,198,35,18,C.navy));
 [['0250',229,174],['0842',444,160]].forEach(([id,y,h])=>{
   ['rgb.jpg','gt.png','trans.png','low1.png'].forEach((suffix,i)=>image(s,id+' '+suffix,id+'_'+suffix,xs[i],y,198,h));
   text(s,id+' label',id,xs[0],y+h+4,198,30,17,C.navy,true);
 });
 text(s,'0250 interpretation','0250 河道\n区域响应失败\n诊断IoU上界0.099',936,247,288,140,18.5,C.navy);
 text(s,'0842 interpretation','0842 条状结构\n定位信息存在\n响应强度不足\n诊断IoU上界0.874',936,450,288,160,18.5,C.teal);
}
// 7 Region-level false activation with native ROI boxes
{
 const s=body(7,'来源：1346原尺度ROI和逐像素误差。绿色TP，红色FP，蓝色FN，距离按原图像素计算');
 image(s,'1346 full scene','1346_rgb.jpg',56,194,470,398);
 const scale=470/587;
 shape(s,'Target ROI',56+281*scale,194+343*scale,73*scale,73*scale,'none','rect',C.teal,2);
 shape(s,'False positive ROI',56+262*scale,194+91*scale,73*scale,102*scale,'none','rect','#C85243',2);
 const xs=[594,808,1022];
 ['GT','Trans灰度','误差图'].forEach((h,i)=>text(s,'Panel heading '+h,h,xs[i],175,194,32,17,C.navy));
 [['1346','真实目标',220,C.teal],['1346far','远处背景',428,'#C85243']].forEach(([id,label,y,color])=>{
   text(s,'Panel heading '+label,label,xs[0],y-8,610,34,17,color,true);
   ['gt_roi.png','trans_roi.png','error_roi.png'].forEach((suffix,i)=>image(s,id+' '+suffix,id+'_'+suffix,xs[i],y+32,194,148));
 });
 text(s,'Region false positive conclusion','目标召回99.12%，但928个误报中883个远离目标',56,612,1168,42,19,C.navy);
}
// 8 Multiple target and connected-component proxy
{
 const s=body(8,'来源：1937图像复核与600图连通分量统计。连通分量仅作标注代理，不作为语义实例');
 panel(s,'1937：次要目标覆盖不足',56,182,560);
 [['rgb','原图',56,245],['gt','GT',346,245],['smt','SMT',56,452],['trans','Trans',346,452]].forEach(([suffix,label,x,y])=>{
   text(s,'Panel heading '+label,label,x,y-30,270,30,17,C.navy);
   image(s,'1937 '+suffix,'1937_'+suffix+'_roi.png',x,y,270,152);
 });
 text(s,'Extreme component statement','33个极小连通分量\n其中31个无覆盖',680,184,544,88,24,C.navy,true);
 table(s,D.component_table,680,300,544,268,[244,150,150],1,17);
 text(s,'Proxy interpretation','面积按原图比例折算至352×352\n分量可能包含标注碎片',680,596,544,62,17,C.muted);
}
// 9 Next actions, strictly idle hardware
{
 const s=body(9,'来源：本阶段复核与下一阶段验证方案。GPU状态为用户2026-12-16 14:47:05快照');
 table(s,D.next_table,56,210,1168,326,[100,482,586],-1,17);
 text(s,'Next stage resource state','14:47快照：8张卡均有计算进程，目前没有完全空闲卡',56,569,1168,42,18.5,C.navy);
 text(s,'Next stage execution','新入口等待空闲GPU，默认只补MiT对照，当前未启动新训练',56,619,1168,38,18.5,C.teal,true);
}

if(p.slides.items.length!==9)throw new Error('Expected nine slides including cover');
for(const slide of p.slides.items){
 for(const s of slide.shapes.items){if(/^(Title|Subtitle|Panel heading)/.test(s.name??'')){const t=String(s.text??'');if(/[。.]\s*$/.test(t))throw new Error('Trailing heading period: '+t);}}
}
const candidate=path.join(BUILD,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
console.log('Draft exported',candidate);
const sourcedCandidate=path.join(BUILD,'candidate_sourced.pptx');
const sourceFix=spawnSync(RPY,[path.join(BUILD,'source_chart_workbooks.py'),candidate,sourcedCandidate],{encoding:'utf8'});
if(sourceFix.status!==0)throw new Error(sourceFix.stderr||sourceFix.stdout);
console.log(sourceFix.stdout.trim());
const version=process.env.DECK_VERSION??'v1';
const finalPath=path.join(TASK,'output',`SBA-Net_阶段汇报_20261216_${version}.pptx`);
const result=await finalizePresentation({workspaceDir:TASK,candidatePath:sourcedCandidate,finalPath,
 pythonExecutable:RPY,
 integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--require-native-table-slide','3','--require-native-table-slide','4','--require-native-table-slide','8','--require-native-table-slide','9'],
 maxTotalSlideCount:10,requiredNativeTableOwnerSlides:[3,4,8,9],requiredNativeChartOwnerSlides:[5],
 fontPolicy:{basis:'design',families:[FONT]},
 verifyArtifactToolImport:true,receiptPath:path.join(BUILD,`validation_${version}.json`)});
console.log('Finalized',JSON.stringify(result));
const finalDeck=await PresentationFile.importPptx(await FileBlob.load(finalPath));
const renderDir=path.join(TASK,`renders_${version}`);await fs.mkdir(renderDir,{recursive:true});
for(let i=0;i<finalDeck.slides.items.length;i++){
 const blob=await finalDeck.export({slide:finalDeck.slides.getItem(i),format:'png',scale:1});
 await fs.writeFile(path.join(renderDir,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
 console.log('Rendered',i+1);
}
await fs.writeFile(path.join(TASK,'deck_delivery.json'),JSON.stringify({pptx:finalPath,renderDir,slideCount:9,font:FONT,version},null,2));

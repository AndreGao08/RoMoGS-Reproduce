"""Generate scene-by-scene figures only from independently verified, completed sweep results."""
from pathlib import Path
from statistics import mean
from shutil import copy2
from argparse import ArgumentParser
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image,ImageDraw,ImageFont
from report_iteration_budgets import NAMES,OUT,R,table,tri,read

DB=[('Deblur-NeRF','synthetic',['blurfactory','blurtanabata','blurpool','blurwine','blurcozy2room']),
    ('EvBlender','evblender',['blurfactory','bluroutdoorpool','blurtanabata','blurwine'])]
ARMS=['25-pose8','100-pose8','1000-pose8'];TITLE='每个关键帧 1,000 步的画质核验'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def data(tag,n):
    return R/(tag+('-modp-1000-iteration' if n==1000 else '-modp-iteration-budget'))
def root():return data('synthetic',1000)
def summarize(tag,arr):
    sel='training_pixel_aligned' if tag=='synthetic' else 'training_reprojection'
    tr=mean(v['blurred_training']['mean']['psnr'] for v in arr)
    held={k:mean(v['held_out'][sel]['mean'][k] for v in arr) for k in ('psnr','ssim','lpips')}
    return tr,held
def get(tag,scene,arm):
    n=int(arm.split('-')[0]);f=data(tag,n)/'independent'/scene/arm
    return read(f/'verified.json')['evaluation'] if n==1000 else read(f/'results.json')
def on_disk(tag,scene):
    return (data(tag,1000)/'independent'/scene/ARMS[-1]/'verified.json').exists()

def birth_section():
    directory=R/'synthetic-modp-tanabata-birth-audit'
    suffix=next((s for s in ('25-100-1000','1000') if (directory/f'depth-state-swap-{s}.verification.json').exists()),None)
    if not suffix:return []
    replay=read(directory/f'depth-state-swap-{suffix}.verification.json')
    swaps=read(directory/f'depth-state-swap-{suffix}.json')
    rows=[]; shape=[]
    for n in [int(v) for v in suffix.split('-')]:
        d=read(directory/f'birth-depth-{n}.json')
        assert d['ply_sha256']==swaps['map_sha256'][str(n)]
        source=d['by_reference']['fitted_midpoint']['within_one_pixel']
        rows.append([n,f"{source['birth_error']['n']:,}",f"{source['birth_error']['median']:.2%}",f"{source['final_error']['median']:.2%}"])
        frames=[v['thresholds']['0.5'] for v in swaps['rows'][str(n)] if v['thresholds']['0.5']['statistics']]
        if frames:
            shape.append([n,len(frames),f"{sum(f['common_pixels'] for f in frames):,}",
              *[f"{mean(v['statistics'][state]['median_relative_depth_error'] for v in frames):.2%}" for state in ('000','111')],
              *[f"{100*mean(v['contributions']['median_relative_depth_error'][key] for v in frames):+.2f}" for key in ('center','shape','opacity')]])
    out=['## Tanabata 的深度从哪一步开始偏离',
         '在每批新高斯被地图接收时保存中心、椭球和不透明度。只选源像素没有 ORB 稀疏深度、可以确定由 DepthCov 生成的点。下表把同一个点放回出生相机，与清晰训练对应图拟合的曝光中点处 Blender 深度比较。统计局部平坦、最终投影偏移不超过 1 个像素的样本。清晰图和 Blender 深度仅在地图冻结后使用。',
         table(['每窗步数','配对点数','出生中心相对深度误差中位数','最终中心相对深度误差中位数'],rows)]
    if shape:
        out+=['再固定最终颜色和同一批高斯，在清晰留出相机上依次替换高斯中心、椭球形状和不透明度。下表在所有组合的累积不透明度均达到 0.50 的平滑像素上计算每图深度误差中位数，再对各图求均值。最后三列将从出生状态到最终状态的误差变化按六种替换顺序平均分摊。正数表示误差增加，单位为百分点。',
              table(['每窗步数','留出视角数','共同像素合计','出生状态误差','最终状态误差','中心','形状','不透明度'],shape)]
    if len(replay)>1:
        out.append('为记录出生状态，25 和 100 步各另跑了一次。与主表同预算地图相比，两次重新训练的留出 PSNR 差值分别为 '
           +'、'.join(f"{replay[str(n)]['traced_replay_heldout_psnr']-replay[str(n)]['main_heldout_psnr']:+.3f}" for n in (25,100))+' dB。主表保留原先的对照值。')
    return out

def update_overview(lead):
    title='## 每个常规关键帧一千步的独立复测'
    anchor='## 当前结论'
    path=R/'复现核验.md';old=path.read_text();assert anchor in old
    if title in old:
        start=old.index(title);end=old.index('\n## ',start+len(title))
        old=old[:start]+old[end+1:]
    snippet=title+'\n\n'+lead+'\n\n逐场分数、实际更新次数和训练对照见[千步迭代核验](synthetic-modp-1000-iteration/千步迭代核验.md)。\n\n'
    path.write_text(old.replace(anchor,snippet+anchor,1))
    mirror=path.read_text().replace('(synthetic-modp-1000-iteration/千步迭代核验.md)','(RoMo-GS-千步迭代核验.md)')
    mirror=mirror.replace('(evblender-dataset-gt-pose-audit/数据集GT位姿对照.md)','(RoMo-GS-数据集GT位姿对照.md)')
    (OUT/'RoMo-GS-复现核验.md').write_text(mirror)
def rgb_path(tag,scene,arm,frame):
    if arm==ARMS[0]:
        a=(R/'synthetic-orb-measured-sparse-depth'/scene/'renders/projected-correct' if tag=='synthetic' else
           R/'evblender-depthcov-pixel-index'/scene/'renders/pixel-index')
    else:
        n=int(arm.split('-')[0]);a=data(tag,n)/scene/arm/'renders'
    return a/'training_pixel_aligned'/f'{frame:03d}.png'
def contact(name,tag,scenes):
    w,h=276,184;gap=12;pad=18;top=80;rowh=h+33
    wmax=2*pad+4*w+3*gap
    canvas=Image.new('RGB',(wmax,top+rowh*len(scenes)+8),'white');pen=ImageDraw.Draw(canvas)
    def font(n,b=False):return ImageFont.truetype(BOLD if b else FONT,n,index=2)
    pen.text((pad,8),name+'  ·  同一清晰留出视角，第 16 帧',font=font(25,True),fill='#20343b')
    for i,title in enumerate(['25 步','100 步','1,000 步','数据集清晰参考']):pen.text((pad+i*(w+gap),48),title,font=font(18,True),fill='#344c53')
    for j,s in enumerate(scenes):
        yy=top+j*rowh
        f=data(tag,1000)/s/ARMS[-1]/'scores.json';refs=read(f)['score']['physical_reference_paths']
        for i,(a,p) in enumerate(list(zip(ARMS,[rgb_path(tag,s,k,16) for k in ARMS]))+[('reference',Path(refs['16']))]):
            xx=pad+i*(w+gap);im=Image.open(p).convert('RGB');assert im.size==(600,400)
            canvas.paste(im.resize((w,h),Image.Resampling.LANCZOS),(xx,yy))
            if a=='reference':txt=NAMES[s]
            else:
                d=get(tag,s,a)['held_out']['training_pixel_aligned' if tag=='synthetic' else 'training_reprojection'];ev=tag!='synthetic'
                row=next(v for v in d['views' if ev else 'rows'] if v['frame' if ev else 'dataset_index']==16)
                txt=f"{NAMES[s]}   {row['psnr']:.2f} dB"
            pen.text((xx,yy+h+2),txt,font=font(15),fill='#33454b')
    namefile=name+'-千步同视角对照.png';dest=root()/namefile;canvas.save(dest,optimize=True);copy2(dest,OUT/namefile)
def figure(results):
    fp=FontProperties(fname=FONT);fig,axes=plt.subplots(2,len(results),figsize=(4.8*len(results),6.6),squeeze=False,layout='constrained')
    for col,(name,rows) in enumerate(results.items()):
        xx=np.array([25,100,1000]);ax,ay=axes[:,col]
        for k,key,color,m,label in [(0,None,'#086c6b','o','模糊训练图'),(1,'psnr','#b34936','s','清晰留出图')]:
            y=[r[k] if not key else r[k][key] for r in rows];ax.plot(xx,y,color=color,marker=m,label=label,lw=2)
            for j,(x,v) in enumerate(zip(xx,y)):ax.annotate(f'{v:.2f}',(x,v),xytext=(0,7 if k==0 else -12),textcoords='offset points',ha='center',color=color,fontsize=9)
        y=[r[1]['lpips'] for r in rows];ay.plot(xx,y,color='#525a8b',marker='D',lw=2)
        for x,v in zip(xx,y):ay.annotate(f'{v:.3f}',(x,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9,color='#525a8b')
        ax.set_title(name,fontproperties=fp,fontsize=14);ax.legend(prop=fp,loc='upper left',frameon=False,ncol=2)
        ax.margins(y=.34);ay.margins(y=.34)
        for q in (ax,ay):
            q.set_xscale('log');q.set_xlim(18,1500);q.set_xticks(xx,['25','100','1,000']);q.set_xticks([],minor=True)
            q.grid(axis='y',color='#dce3e5');q.set_facecolor('#f7f9fa');q.spines[['top','right']].set_visible(False)
        ay.set_xlabel('每个常规关键帧的高斯更新次数',fontproperties=fp)
    axes[0,0].set_ylabel('PSNR (dB)');axes[1,0].set_ylabel('清晰留出 LPIPS（越低越好）',fontproperties=fp)
    f=root()/'千步画质曲线.png';fig.savefig(f,dpi=160,bbox_inches='tight');plt.close(fig);copy2(f,OUT/'RoMo-GS-千步画质曲线.png')
def main(final):
    blocks=['# '+TITLE,'仅改变常规关键帧的高斯更新预算。两套数据均使用该场景原先的纯模糊 RGB ORB 轨迹、固定地标、评分相机和留出图，从相同的种子重新建图。每窗前 8 步允许刚体位姿更新，曝光速度按既有实现随高斯更新。特殊初始化窗口保持 20 步，序列结束不做额外精修。为能与 25 和 100 步比较，三组都沿用此前的帧末增点顺序。']
    results={};total=0
    for name,tag,allscenes in DB:
        scenes=[s for s in allscenes if on_disk(tag,s)];total+=len(scenes)
        if final:assert scenes==allscenes
        if not scenes:continue
        vv={s:[get(tag,s,a) for a in ARMS] for s in scenes}
        stats=[summarize(tag,[v[j] for v in vv.values()]) for j in range(3)]
        label=f'{name} · {len(scenes)} 场';results[label]=stats
        blocks.append('## '+label)
        blocks.append('场景内先对所有已跟踪的模糊训练图或五张清晰留出图逐图求平均，再在这些场景间等权平均。留出图采用固定训练特征标定相机。PSNR 与 SSIM 越高越好，LPIPS 越低越好。')
        rows=[]
        for i,(a,(tr,h)) in enumerate(zip(ARMS,stats)):
            key='gaussian_count' if tag=='synthetic' else 'gaussians';n=mean(v[i][key] for v in vv.values())
            secs=mean(v[i]['mapping_seconds'] for v in vv.values())
            rows.append([f"{int(a.split('-')[0]):,}",f'{tr:.3f}',f"{h['psnr']:.3f}",f"{h['ssim']:.3f}",f"{h['lpips']:.3f}",f'{n:,.0f}',f'{secs:.1f}'])
        blocks.append(table(['每窗高斯步数','模糊训练 PSNR','清晰留出 PSNR','SSIM','LPIPS','高斯数','每场建图时间（秒）'],rows))
        scene_rows=[]
        for s,xs in vv.items():
            hs=[summarize(tag,[v])[1] for v in xs]
            vr=read(data(tag,1000)/'independent'/s/ARMS[-1]/'verified.json')
            scene_rows.append([NAMES[s],vr['trace']['training_frames'],vr['trace']['gaussian_calls'],tri(hs[1]),tri(hs[2]),f"{hs[2]['psnr']-hs[1]['psnr']:+.3f}"])
        blocks.append(table(['场景','模糊训练帧','实测高斯更新总次数','100 步 PSNR / SSIM / LPIPS','1,000 步 PSNR / SSIM / LPIPS','留出 PSNR 变化'],scene_rows))
        delta=[summarize(tag,[v[2]])[1]['psnr']-summarize(tag,[v[1]])[1]['psnr'] for v in vv.values()]
        less=[summarize(tag,[v[2]])[1]['lpips']<summarize(tag,[v[1]])[1]['lpips'] for v in vv.values()]
        blocks.append(f'相对 100 步，{sum(x>0 for x in delta)}/{len(delta)} 场的清晰留出 PSNR 提高，{sum(less)}/{len(less)} 场的 AlexNet LPIPS 降低。')
        notes={}
        for s in scenes:
            f=data(tag,1000)/'independent'/s/ARMS[-1]/'geometry-and-appearance.json'
            if f.exists():notes[s]=read(f)
        if notes and len(notes)==len(scenes) and all('lpips_vgg' in v for v in notes.values()):
            vgg=[mean(v['lpips_vgg'][a]['mean'] for v in notes.values()) for a in ARMS]
            blocks.append('以 VGG 重算相同清晰参考的 LPIPS，25、100 与 1,000 步的场景均值分别为 '+ '、'.join(f'{x:.3f}' for x in vgg)+'。')
            ratios=[mean(v['geometry'][a]['axis_ratio_median'] for v in notes.values()) for a in ARMS]
            opaque=[mean(v['geometry'][a]['opacity_at_least_99'] for v in notes.values()) for a in ARMS]
            blocks.append('读取最终高斯点云，按场景等权。25、100 与 1,000 步的椭球最长轴与最短轴之比（每场先取中位数）分别为 '
                          +'、'.join(f'{v:.1f}' for v in ratios)+'。不透明度达到 0.99 的高斯占比分别为 '
                          +'、'.join(f'{v:.1%}' for v in opaque)+'。')
            if tag=='synthetic':
                fixed=mean(v['training_camera_drift']['fixed_psnr'] for v in notes.values())
                moved=mean(v['training_camera_drift']['corrected']['psnr'] for v in notes.values())
                blocks.append(f'用 25 步和 1,000 步分别优化后的训练轨迹估计整体坐标漂移，并同步移动留出相机重新评分。1,000 步的清晰留出 PSNR 从 {fixed:.3f} 变为 {moved:.3f} dB。')
        geomrows=[]
        for s,note in notes.items():
            if 'reference_depth' in note:
                sums=note['reference_depth']['means']
                geomrows.append([NAMES[s],*[f"{sums[a]['stable_opaque_fraction']:.1%} / {sums[a]['relative_median']:.1%}" for a in ARMS]])
        if geomrows:
            blocks.append('有 Blender 参考几何的场景另测清晰留出轴深。下表每格依次是平滑表面的覆盖率、三组共同不透明像素上的相对深度误差。累积不透明度阈值为 0.90，每图先取像素误差的中位数。')
            blocks.append(table(['场景','25 步 覆盖 / 深度误差','100 步 覆盖 / 深度误差','1,000 步 覆盖 / 深度误差'],geomrows))
        alias=[v for v in notes.values() if 'sharp_training' in v]
        if alias:
            blocks.append(f'有逐像素匹配的清晰训练对应图的 {len(alias)} 个场景，按训练相机零曝光渲染后，25、100、1,000 步的同视角清晰 PSNR 分别为 '+ '、'.join(f"{mean(v['sharp_training'][a]['mean']['psnr'] for v in alias):.3f}" for a in ARMS)+' dB。')
        contact(name,tag,scenes)
    if not total:return
    figure(results)
    blocks.extend(birth_section())
    blocks+=['## 核验口径',
        '每份 1,000 步点云都独立按两套评分相机重渲染，并在原始模糊训练图上用最终位姿和曝光速度重做曝光渲染。逐项比对物理帧号、轨迹、输入文件、评分相机、完整训练配置及实际优化器调用。每组主实验每场训练一次。表中的时间是本机 RTX 4090 D 记录的建图耗时，归档的低步数组在不同时间运行。部分千步场景与另行比较数据集 GT 位姿的 100 步实验共享显卡。原版 Tanabata 千步组的时间还包含记录新增高斯初始状态的开销。',
        '原版五场使用与先前对照相同的 20 ms 曝光假设。EvBlender 使用本机逐帧曝光记录，约 39.77 ms。论文表 1 的 25.148 dB、0.799 与 0.179 来源于 Deblur-NeRF，作者没有公布逐帧评分相机。[论文表 1](https://arxiv.org/html/2610.24605v1#S4.T1)']
    if not final:blocks.insert(1,f'已独立复核 {total} / 9 个场景。下方均值只覆盖列出的已完成场景。')
    else:
        sections=[]
        for label,v in results.items():
            d=v[2][1];prev=v[1][1]
            sections.append(f"{label}，从 100 步到 1,000 步的模糊训练 PSNR 改变 {v[2][0]-v[1][0]:+.3f} dB，清晰留出 PSNR 改变 {d['psnr']-prev['psnr']:+.3f} dB，SSIM 改变 {d['ssim']-prev['ssim']:+.3f}，LPIPS 改变 {d['lpips']-prev['lpips']:+.3f}。")
        lead=' '.join(sections);blocks.insert(1,lead);update_overview(lead)
    out=root()/'千步迭代核验.md';out.write_text('\n\n'.join(blocks)+'\n');copy2(out,OUT/'RoMo-GS-千步迭代核验.md')
    print('verified scenes',total)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--final',action='store_true');main(p.parse_args().final)

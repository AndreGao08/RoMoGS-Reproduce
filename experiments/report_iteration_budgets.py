"""Publish independently rerendered online training budgets and their limits."""
from pathlib import Path
from shutil import copy2
from statistics import mean
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
import numpy as np

R=Path('/home/gao/Documents/RoMo-GS/runs/validation')
B=R/'synthetic-modp-iteration-budget';E=R/'evblender-modp-iteration-budget'
OUT=Path(__file__).resolve().parents[1]/'outputs'
ARMS=['25-pose8','50-pose8','100-pose8','100-pose32']
LAB=['25 / 8','50 / 8','100 / 8','100 / 32']
NAMES={'blurfactory':'Factory','blurtanabata':'Tanabata','blurpool':'Pool','bluroutdoorpool':'Outdoorpool','blurwine':'Wine','blurcozy2room':'Cozyroom'}
def read(f):return json.loads(f.read_text())
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']+['---:']*(len(headers)-1))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])
def stats(d,arm,keys):
    x=[v[arm] for v in d.values()]
    for k in keys:x=[v[k] for v in x]
    if isinstance(x[0],dict):return {k:mean(v[k] for v in x) for k in x[0]}
    return mean(x)
def tri(v):return ' / '.join(f'{v[k]:.3f}' for k in ('psnr','ssim','lpips'))
def figure(vals,ev):
    fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.3),width_ratios=[1.7,1],height_ratios=[1.45,1],layout='constrained');axs=axes[0]
    for ax,arr,labs,title in zip(axs,(vals,ev),(LAB,['25 / 8','100 / 8']),('Deblur-NeRF · 五场','EvBlender · 四场')):
        xx=np.arange(len(arr));ax.set_facecolor('#f8fafb')
        for k,col,mark,label in [(0,'#126e71','o','模糊训练图'),(1,'#b04936','s','清晰留出图')]:
            y=[v[k] for v in arr]
            ax.plot(xx,y,marker=mark,color=col,linewidth=2.6,markersize=7,label=label)
            for i,n in enumerate(y):
                ax.annotate(f'{n:.2f}',(i,n),xytext=(0,10 if k==0 else -15),textcoords='offset points',ha='center',fontsize=10,color=col)
        ax.set_xticks(xx,labs);ax.set_xlim(-.35,len(arr)-.65);ax.set_ylim(15,27)
        ax.set_title(title,fontproperties=fp,fontsize=16,loc='left',pad=12);ax.grid(axis='y',color='#dbe1e4')
        ax.spines[['right','top']].set_visible(False);ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
        ax.set_xlabel('每个常规关键帧的高斯步数 / 位姿步数',fontproperties=fp,labelpad=9)
    for ax,arr,labs in zip(axes[1],(vals,ev),(LAB,['25 / 8','100 / 8'])):
        xx=np.arange(len(arr));y=[v[3] for v in arr]
        ax.set_facecolor('#f8fafb');ax.plot(xx,y,marker='D',color='#4f5481',linewidth=2.3,markersize=6)
        for i,n in enumerate(y):ax.annotate(f'{n:.3f}',(i,n),xytext=(0,8),textcoords='offset points',ha='center',color='#4f5481',fontsize=10)
        ax.set_xticks(xx,labs);ax.set_xlim(-.35,len(arr)-.65);ax.set_ylim(.33,.54);ax.grid(axis='y',color='#dbe1e4')
        ax.spines[['right','top']].set_visible(False);ax.set_xlabel('每个常规关键帧的高斯步数 / 位姿步数',fontproperties=fp,labelpad=8)
    axes[1,0].set_ylabel('清晰留出 LPIPS（越低越好）',fontproperties=fp)
    axs[0].set_ylabel('PSNR (dB)');axs[0].legend(prop=fp,loc='upper left',frameon=False,ncol=2)
    dest=B/'在线迭代次数与画质.png';fig.savefig(dest,dpi=165,bbox_inches='tight');plt.close(fig);copy2(dest,OUT/'Deblur-NeRF与EvBlender-迭代次数与画质.png')
def main():
    d=read(B/'independent-20-maps.json');e=read(E/'independent-8-maps.json');zz=read(B/'three-scene-sharp-training.json')
    drift=read(B/'training-camera-drift.json');edges=read(B/'heldout-image-gradients.json')
    ge=read(E/'independent-training-pose-geometry.json');go=read(B/'independent-training-pose-geometry.json')
    verification=[read(p/'independent-optimizer-and-score-check.json') for p in (B,E)]
    assert len(d)==5 and len(e)==4 and len(zz)==3
    rows=[];sv=[];ev=[];erows=[];edge=[];angles=[]
    for a,l in zip(ARMS,LAB):
        hold=stats(d,a,['held_out','training_pixel_aligned','mean'])
        tr=stats(d,a,['blurred_training','mean','psnr']);fix=stats(d,a,['fixed_25step_training_cameras','mean_psnr'])
        rows.append([l,f'{tr:.3f}',tri(hold),f'{stats(d,a,["held_out","nominal_pose_aligned","mean","psnr"]):.3f}',f'{fix:.3f}',f'{stats(d,a,["gaussian_count"]):,.0f}'])
        sv.append([tr,hold['psnr'],hold['ssim'],hold['lpips']])
        ed=stats(edges,a,['mean']);edge.append([l,f'{ed["contrast_ratio"]:.3f}',f'{ed["edge_vector_cosine"]:.3f}',tri(stats(zz,a,['mean']))])
    for a in (ARMS[0],ARMS[2]):
        hold=stats(e,a,['held_out','training_reprojection','mean'])
        tr=stats(e,a,['blurred_training','mean','psnr']);ev.append([tr,hold['psnr'],hold['ssim'],hold['lpips']])
        erows.append([LAB[ARMS.index(a)],f'{tr:.3f}',tri(hold),tri(stats(e,a,['held_out','nominal','mean'])),f'{stats(e,a,["gaussians"]):,.0f}'])
    for s in e:
        g=ge[s];angles.append([NAMES[s],str(e[s][ARMS[0]]['frames']),*[f"{g[a]['mid']['median_rotation_deg']:.3f}" for a in ('input',ARMS[0],ARMS[2])],
            *[f"{g[a]['angular_sweep']['error_median_deg']:.3f}" for a in (ARMS[0],ARMS[2])]])
    byscene=[[NAMES[s],d[s][ARMS[0]]['training_frames']]+[f'{d[s][a]["held_out"]["training_pixel_aligned"]["mean"]["psnr"]:.3f}' for a in ARMS] for s in d]
    evscene=[[NAMES[s],e[s][ARMS[0]]['frames']]+[tri(e[s][a]['held_out']['training_reprojection']['mean']) for a in (ARMS[0],ARMS[2])] for s in e]
    residual=max(abs(v[a]['fixed_psnr']-v[a]['corrected']['psnr']) for v in drift.values() for a in ARMS)
    tests=sum(len(group) for x in verification for group in x.values())*10
    vals=[v['max_score_difference'] for x in verification for group in x.values() for v in group.values()]
    errs=[max(v[k] for v in vals) for k in ('psnr','ssim','lpips')]
    assert tests==190
    figure(sv,ev)
    body=['# 在线迭代次数与清晰新视角',
      f'原版 Deblur-NeRF 五场在同一轨迹上将每个常规关键帧的高斯更新从 25 次提高到 100 次，模糊训练图提高 {sv[2][0]-sv[0][0]:.3f} dB。清晰新视角的 PSNR 改变 {sv[2][1]-sv[0][1]:+.3f} dB，SSIM 改变 {sv[2][2]-sv[0][2]:+.3f}，LPIPS 改变 {sv[2][3]-sv[0][3]:+.3f}。同为 100 次高斯更新，把可更新位姿的步数从 8 次延长到 32 次，留出 PSNR 改变 {sv[3][1]-sv[2][1]:+.3f} dB。',
      '## 原版 Deblur-NeRF',
      '五场共 137 张原始模糊训练图，每场固定 5 张清晰新视角。相同的纯 RGB ORB 位姿和地标输入，四组均在线建图。曝光取 20 ms，沿用 gamma 2.2、逐相机速度 Adam、关键帧后仅更新高斯的 LM 及关闭 Hessian 剪枝的设置。所有增步地图均从头训练；清晰参考图仅供评分。下表逐图计算后先在场景内、再在场景间等权平均。PSNR 单位为 dB，SSIM 越高越好，LPIPS 越低越好。',
      table(['高斯 / 位姿步数','模糊训练 PSNR','清晰留出 PSNR / SSIM / LPIPS','名义相机对齐留出 PSNR','固定 25 步训练相机的模糊 PSNR','平均高斯数'],rows),
      table(['场景','训练帧']+LAB,byscene),
      '主列使用训练特征标定的留出相机。同场各组的标定参数和物理参考图相同。名义相机对齐是另一套固定评分坐标。固定 25 步训练相机一列同时固定相机位姿与曝光速度，只替换点云。再用优化后的训练相机间相似变换补偿整图漂移，所有场景与设置的清晰 PSNR 变化最大为 '+f'{residual:.3f} dB。','## 清晰新视角中的细节',
      '预测图与清晰参考均使用相同的灰度转换和 Sobel 梯度。对比度列是整张预测图与参考图的平均梯度模长之比。方向列在参考梯度最强的 10% 像素上计算预测与参考梯度的整体余弦相似度。另外独立检查 Pool、Wine、Cozyroom 的 81 张清晰训练对应图。在这三场，参考归档的清晰留出图与本机原版逐像素相同。训练视角一列采用本组优化后的相机、零曝光，仅用于诊断。',
      table(['高斯 / 位姿步数','留出梯度对比度比值','参考强边缘的梯度余弦','三场清晰训练视角 PSNR / SSIM / LPIPS'],edge),
      '## 本机 EvBlender',
      '四场共 95 张模糊训练图和 20 张清晰留出图。训练曝光时间逐帧取自本机记录，为 39.7727 ms。保留同一纯模糊 RGB 前端轨迹，含 Tanabata 可用的 11 帧。EvBlender 单列以检验迭代的影响，论文表 1 使用 Deblur-NeRF。',
      table(['高斯 / 位姿步数','模糊训练 PSNR','清晰留出 PSNR / SSIM / LPIPS','名义相机对齐 PSNR / SSIM / LPIPS','平均高斯数'],erows),
      table(['场景','训练帧','25 / 8 清晰留出','100 / 8 清晰留出'],evscene),
      '用 EvBlender 记录的连续轨迹独立比较训练相机。相对旋转误差取原始帧号相距不超过 3 的已用训练帧对的中位数。曝内转动误差比较估计角速度乘曝光时长与真实首末角位移，两个方向取较小误差，避免把对称曝光的方向歧义计入。表中角度均为度。',
      table(['场景','训练帧','ORB 输入相对旋转','25 / 8 优化后','100 / 8 优化后','25 / 8 曝内转动误差','100 / 8 曝内转动误差'],angles),
      '## 运行与复核',
      '常规关键帧优化步数与位姿可更新步数如表头所示。每条序列的第九个优化窗口统一执行 20 次高斯更新，此时位姿更新上限为两者较小值。每个窗口中参与渲染的训练相机可能重复出现。曝光速度有独立的优化器，有梯度时可贯穿整个窗口。新实验逐次计数高斯和刚体相机优化器调用；序列结束时均未额外优化。25 步历史基线核对了原始配置、轨迹、点云与归档评分。',
      f'直接读取 PLY 与图像重渲染 20 张原版地图和 8 张 EvBlender 地图。19 张新图共 {tests} 个逐视角、逐评分坐标记录，两条评分路径的最大差值分别为 PSNR {errs[0]:.2g} dB、SSIM {errs[1]:.2g}、LPIPS {errs[2]:.2g}。Factory 的 100 / 32 运行跨过用户暂停，其记录耗时含暂停，已从速度比较中剔除。归档另含训练图逐图评分、训练位姿几何误差和实际优化窗口计数。',
      '论文表 1 报告 25.148 dB、0.799、0.179。作者未列出该表逐帧评分相机、清晰帧清单及精确优化预算。本机当前五场清晰留出评分仍有差距。[论文表 1](https://arxiv.org/html/2610.24605v1#S4.T1)',
      '独立重渲染与计数详见本目录的 `independent-20-maps.json`、`independent-optimizer-and-score-check.json`、`training-camera-drift.json`、`three-scene-sharp-training.json`、`heldout-image-gradients.json`。EvBlender 对应结果在相邻的 `evblender-modp-iteration-budget` 目录。']
    nets=read(B/'heldout-lpips-two-backbones.json')
    txt='、'.join(f'{stats(nets,a,["mean","vgg"]):.3f}' for a in ARMS)
    body.insert(body.index('## 本机 EvBlender'),f'另在同一批 8 位输出图和清晰参考图上，用 VGG 重新计算 LPIPS。按上述四组顺序，五场均值为 {txt}。表格主数值采用 AlexNet 与浮点渲染输出。')
    depth=read(B/'two-scene-reference-depth.json')['scenes']
    deep_rows=[]
    for s,v in depth.items():
        for arm,l in zip(ARMS,LAB):
            h=v['means'][arm];deep_rows.append([NAMES[s],l,f"{h['stable_opaque_fraction']:.1%}",f"{h['relative_median']:.1%}"])
    j=body.index('## 本机 EvBlender')
    body[j:j]=['## 留出视角的几何', 'Factory 与 Tanabata 有逐像素 Blender 轴向参考深度。对五个留出视角采用相同评分相机，用训练标定的尺度把点云深度换回参考单位。覆盖率的分母为局部深度变化小的表面像素；深度误差仅在所有四组累积不透明度均至少为 0.90 的相同像素上统计。每张图先取相对深度误差的中位数，随后在场景内取平均。',table(['场景','高斯 / 位姿步数','稳定表面覆盖率','共同像素相对深度误差'],deep_rows),'迭代增加后两场的表面覆盖率升高。Tanabata 的共同像素深度误差同时升高，反映出相机与地图仍存在几何偏差。两层已知透明度的合成高斯数值检查和十张参考图的逐图结果保存在 `two-scene-reference-depth.json`。']
    filename='在线迭代次数核验.md';text='\n\n'.join(body)+'\n';(B/filename).write_text(text);copy2(B/filename,OUT/('RoMo-GS-'+filename))
    cum=R/'复现核验.md';title='## 纯模糊 RGB 的在线迭代次数复测';entry=(title+'\n\n'+body[1]+f' EvBlender 四场的清晰留出为 {tri(stats(e,ARMS[0],["held_out","training_reprojection","mean"]))} 与 {tri(stats(e,ARMS[2],["held_out","training_reprojection","mean"]))}。见 `synthetic-modp-iteration-budget/在线迭代次数核验.md`。\n\n')
    old=cum.read_text()
    if title not in old:cum.write_text(old.replace('## 当前结论\n',entry+'## 当前结论\n',1))
    copy2(cum,OUT/'RoMo-GS-复现核验.md')
    print('Deblur',rows,'Ev',erows,'counts',tests)
if __name__=='__main__':main()

"""Scientific figures; original image and prediction files are never changed."""
from pathlib import Path
import csv
import json
import os
HERE=Path(__file__).resolve().parent
DATA=HERE/'inputs'
os.environ['MPLCONFIGDIR']=str(HERE/'.mplconfig')
import numpy as np
from PIL import Image
from scipy.ndimage import label, distance_transform_edt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS=['smt_tiny','pvtv2_b2','transnext_micro','p2t_base']
TABLE={m:{r['id']:r for r in csv.DictReader((DATA/'records'/m/'test600.csv').open(encoding='utf8',newline=''))} for m in MODELS}


def arrays(sid):
    rgb=np.array(Image.open(DATA/'images'/(sid+'.jpg')).convert('RGB'))
    gt=np.array(Image.open(HERE/'display_gt'/(sid+'.png')))>128
    predictions={m:np.array(Image.open(DATA/'predictions'/m/(sid+'.png')).convert('L')) for m in MODELS}
    return rgb,gt,predictions


def stretched(pred):
    lo,hi=int(pred.min()),int(pred.max())
    return np.zeros_like(pred) if hi==lo else (pred.astype(float)-lo)/(hi-lo)*255


def errors(gt,pred):
    out=np.zeros((*gt.shape,3),dtype='uint8')
    binary=pred>=128
    out[gt&binary]=[25,205,90]
    out[~gt&binary]=[245,60,55]
    out[gt&~binary]=[55,120,255]
    return out


def bbox(mask,pad=24,min_side=80):
    ys,xs=np.where(mask)
    if not len(xs):return (0,0,mask.shape[1],mask.shape[0])
    cx,cy=(xs.min()+xs.max())/2,(ys.min()+ys.max())/2
    width=max(xs.max()-xs.min()+1+pad*2,min_side)
    height=max(ys.max()-ys.min()+1+pad*2,min_side)
    return (max(0,int(cx-width/2)),max(0,int(cy-height/2)),
            min(mask.shape[1],int(cx+width/2)+1),min(mask.shape[0],int(cy+height/2)+1))


def show(ax,arr,title):
    if arr.ndim==2:ax.imshow(arr,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    else:ax.imshow(arr,interpolation='nearest')
    ax.set_title(title,fontsize=9)
    ax.set_xticks([]);ax.set_yticks([])
    for edge in ax.spines.values():edge.set_visible(False)


def contact(ids,name):
    fig,axes=plt.subplots(len(ids),7,figsize=(16,2.45*len(ids)),layout='constrained')
    for i,sid in enumerate(ids):
        rgb,gt,p=arrays(sid)
        panels=[rgb,gt.astype('uint8')*255,p['smt_tiny'],p['pvtv2_b2'],p['transnext_micro'],stretched(p['transnext_micro']),p['p2t_base']]
        titles=[sid+' RGB','GT current','SMT-Tiny','PVTv2-B2','TransNeXt raw','TransNeXt stretched*','P2T-Base']
        for j,(panel,title) in enumerate(zip(panels,titles)):
            if j in (2,3,4,6):
                m={2:'smt_tiny',3:'pvtv2_b2',4:'transnext_micro',6:'p2t_base'}[j]
                title+='\nIoU {:.3f}; max {}'.format(float(TABLE[m][sid]['iou']),int(p[m].max()))
            show(axes[i,j],panel,title)
    fig.suptitle('* Stretched display is diagnostic only; raw prediction range is fixed at 0-255.',fontsize=11)
    fig.savefig(HERE/name,dpi=160)
    plt.close(fig)


def details_case1346():
    sid='1346';rgb,gt,p=arrays(sid)
    fp=(p['transnext_micro']>=128)&~gt
    far=fp&(distance_transform_edt(~gt)>10)
    labels,n=label(far,np.ones((3,3)))
    counts=np.bincount(labels.ravel());counts[0]=0
    biggest=labels==int(counts.argmax())
    rois=[(0,0,gt.shape[1],gt.shape[0]),bbox(gt,pad=22,min_side=72),bbox(biggest,pad=20,min_side=72)]
    fig,axes=plt.subplots(3,5,figsize=(13,8.2),layout='constrained')
    for i,(x0,y0,x1,y1) in enumerate(rois):
        s=np.s_[y0:y1,x0:x1]
        panels=[rgb[s],gt[s].astype('uint8')*255,p['smt_tiny'][s],p['transnext_micro'][s],errors(gt,p['transnext_micro'])[s]]
        titles=['RGB','GT','SMT raw','TransNeXt raw','TP green / FP red / FN blue']
        for j,(arr,title) in enumerate(zip(panels,titles)):
            if j==0:title+='\nROI=({},{},{},{})'.format(x0,y0,x1,y1)
            show(axes[i,j],arr,title)
    fig.suptitle('1346: correct target response plus distant false-positive region',fontsize=13)
    fig.savefig(HERE/'detail_1346.png',dpi=180)
    plt.close(fig)


def diagnostic_cases():
    ids=['0250','0842','1863','1414','1937']
    fig,axes=plt.subplots(len(ids),5,figsize=(13,12),layout='constrained')
    for i,sid in enumerate(ids):
        rgb,gt,p=arrays(sid)
        if sid in ['1863','1414','1937']:
            region=gt|((p['transnext_micro']>=128)&~gt)
            roi=bbox(region,pad=24,min_side=96)
        else:roi=(0,0,gt.shape[1],gt.shape[0])
        x0,y0,x1,y1=roi;s=np.s_[y0:y1,x0:x1]
        panels=[rgb[s],gt[s].astype('uint8')*255,p['transnext_micro'][s],stretched(p['transnext_micro'])[s],errors(gt,p['transnext_micro'])[s]]
        titles=[sid+' RGB\nROI '+str(roi),'GT current','TransNeXt raw\nmax='+str(int(p['transnext_micro'].max())),'Stretched display only','TP green / FP red / FN blue']
        for j,(arr,title) in enumerate(zip(panels,titles)):show(axes[i,j],arr,title)
    fig.savefig(HERE/'failure_types.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    contact(['0250','0249','0842','1863'],'cases_01.png')
    contact(['1414','1346','1571','1937'],'cases_02.png')
    contact(['0146','1570','1973','0808'],'cases_03.png')
    details_case1346()
    diagnostic_cases()
    print('Wrote three full contact sheets and two detailed review figures')

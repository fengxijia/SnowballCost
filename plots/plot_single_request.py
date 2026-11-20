#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-request figures: inference time (TTFT + decode) against output length.

  four-engine : Figure 3a, HF Eager / HF FA2 / vLLM / SGLang, 1 to 128K, with an inset of
                the normal range; dashed lines extrapolate the linear fit on outputs below
                5K and the boxed number is measured over extrapolated at the longest point.
  ultralong   : Figure 3b, vLLM and SGLang, 128K to 1M; the dashed line is the linear
                extrapolation anchored at the shortest point of each sweep.
  reasoning   : appendix reasoning-model figure, one panel per model.

Inputs: single-request CSVs from run_single_user_bench.py (four-engine, reasoning) and
single_stream_client.py JSON lists (ultralong). See README.md for the data paths.

Usage:
  python plots/plot_single_request.py four-engine --csv hf_eager=A.csv --csv hf_fa2=B.csv \
      --csv vllm=C.csv --csv sglang=D.csv --out figs/fig_inference_time_7b.pdf
  python plots/plot_single_request.py ultralong --sweep vllm=V.json --sweep sglang=S.json \
      --out figs/fig_ultralong_single_user.pdf
  python plots/plot_single_request.py reasoning --panel "gpt-oss-120b=G.csv" \
      --panel "Qwen3-235B-A22B=Q.csv" --out figs/single_user_reasoning.pdf
"""
import argparse, json, csv
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","DejaVu Serif"],
    "font.weight":"bold","axes.labelweight":"bold","font.size":14,"axes.labelsize":15.5,
    "xtick.labelsize":13,"ytick.labelsize":13,"lines.linewidth":2.0,"lines.markersize":7.5,
    "axes.linewidth":1.1,"savefig.dpi":300})
def kfmt(v,_): return f"{v/1000:.0f}K" if v>=1000 else f"{v:.0f}"
def boldticks(ax):
    for l in ax.get_xticklabels()+ax.get_yticklabels(): l.set_fontweight("bold")
    ax.yaxis.set_major_formatter(kfmt)
def errbox(ax,x,y,txt,c,dx=-78,dy=2):
    ax.annotate(txt,xy=(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=13.5,
        fontweight="bold",color=c,bbox=dict(boxstyle="round,pad=0.25",fc="white",ec=c,lw=1.2))
NORMAL_MAX=5000
def csv_pts(f):
    rows=[r for r in csv.DictReader(open(f)) if not r.get('error') and r.get('actual_output_tokens')]
    P=[]
    for r in rows:
        L=int(r['actual_output_tokens']); it=float(r.get('ttft_s',0) or 0)+float(r['decode_s'])
        P.append((L,it))
    return sorted(P)
def linfit_normal(P):  # slope through normal-range points (anchored, no intercept)
    nn=[p for p in P if p[0]<=NORMAL_MAX] or P[:2]
    x=np.array([p[0] for p in nn]); y=np.array([p[1] for p in nn])
    return (x*y).sum()/(x*x).sum()


def four_engine(CSVS, OUT_PDF, label):
    ENG=[("hf_eager","HF Eager","#C1362F","o"),("hf_fa2","HF FA2","#3A7CA5","s"),
         ("vllm","vLLM","#E8792B","^"),("sglang","SGLang","#7C4FD6","D")]
    fig,ax=plt.subplots(figsize=(6.8,3.2))
    # pre-scan measured max for a stable top frame used by the HF extension clip
    _ymax=0.0
    for _k,_,_,_ in ENG:
        _fs=CSVS.get(_k)
        if _fs:
            _P=csv_pts(_fs)
            if _P: _ymax=max(_ymax,max(p_[1] for p_ in _P))
    Y_TOP=_ymax*1.06
    DATA=[]
    for key,lab,c,mk in ENG:
        fs=CSVS.get(key)
        if not fs: continue
        P=csv_pts(fs)
        if not P: continue
        x=np.array([p[0] for p in P])/1000; y=np.array([p[1] for p in P])
        norm=[p for p in P if p[0]<=NORMAL_MAX]; ele=[p for p in P if p[0]>NORMAL_MAX]
        ax.plot(x,y,color=c,lw=2,zorder=3)
        if norm: ax.plot([p[0]/1000 for p in norm],[p[1] for p in norm],mk,mfc="white",mec=c,mew=1.6,ms=7,zorder=4)
        if ele: ax.plot([p[0]/1000 for p in ele],[p[1] for p in ele],mk,mfc=c,mec=c,ms=7,zorder=4)
        s=linfit_normal(P)
        x_end=P[-1][0]/1000.0 if key in ("hf_eager","hf_fa2") else 133.0
        xs=np.linspace(0,x_end,200)
        ax.plot(xs,s*xs*1000,color=c,ls="--",lw=1.3,alpha=0.8,zorder=2)
        # shade the gap between the short-output linear estimate and what was measured:
        # that area IS the underestimation the paper quantifies
        ax.fill_between(x,s*x*1000,y,color=c,alpha=0.10,lw=0,zorder=1)
        err=y[-1]/(s*P[-1][0])
        off={"hf_eager":(10,-14),"hf_fa2":(10,-2),"vllm":(-30,20),"sglang":(-30,-22)}
        ddx,ddy=off.get(key,(8,-4))
        errbox(ax,x[-1],y[-1],f"{err:.2f}$\\times$",c,dx=ddx,dy=ddy)
        DATA.append((key,c,mk,P))
    axin=ax.inset_axes([0.04,0.50,0.28,0.45])
    ymax=0
    for key,c,mk,P in DATA:
        nn=[p for p in P if p[0]<=5500]
        if not nn: continue
        xn=np.array([0.0]+[p[0]/1000 for p in nn]); yn=np.array([0.0]+[p[1] for p in nn])
        axin.plot(xn,yn,color=c,lw=1.6,zorder=3)
        axin.plot(xn[1:],yn[1:],mk,mfc="white",mec=c,mew=1.5,ms=6,zorder=4)
        ymax=max(ymax,yn.max())
    axin.set_xlim(0,5.2); axin.set_ylim(0,ymax*1.08)
    axin.tick_params(labelsize=9,width=1.0)
    axin.tick_params(axis='y',pad=1)
    for lab in axin.get_xticklabels()+axin.get_yticklabels(): lab.set_fontweight("bold")
    axin.set_xticks([0,2,4])
    for xm,xb in [(0.0,0.0),(5.2,1.0)]:
        ax.add_artist(ConnectionPatch(xyA=(xm,0),coordsA=ax.transData,xyB=(xb,0),
            coordsB=axin.transAxes,color="0.5",lw=0.9,alpha=0.7,zorder=1))
    ax.set_xlim(0,133); ax.set_ylim(0,Y_TOP)
    ax.text(0.97,0.94,label,transform=ax.transAxes,fontsize=14,fontweight="bold",va="top",ha="right")
    ax.set_xlabel(r"Output length $\ell$ (k tokens)"); ax.set_ylabel("Inference time (s)")
    for sp in ax.spines.values(): sp.set_visible(True)
    boldticks(ax)
    h=[Line2D([0],[0],color=c,marker=mk,lw=2,label=lab) for _,lab,c,mk in ENG]
    h+=[Line2D([0],[0],marker='o',color='0.35',mfc='white',lw=0,label='normal'),
        Line2D([0],[0],marker='o',color='0.35',mfc='0.35',lw=0,label='elephant'),
        Line2D([0],[0],color='0.35',ls='--',lw=1.3,label='extrapolation')]
    ax.legend(handles=h,loc="lower center",bbox_to_anchor=(0.5,1.01),ncol=4,frameon=False,
        fontsize=11.5,columnspacing=1.0,handletextpad=0.4)
    plt.tight_layout(); out=Path(OUT_PDF)
    out.parent.mkdir(parents=True,exist_ok=True)
    plt.savefig(out,bbox_inches="tight"); plt.close(); print("saved",out)


def ultralong(SWEEPS, out, label, marks):
    SRC={"vllm":("vLLM","#E8792B","o"),"sglang":("SGLang","#7C4FD6","^")}
    fig,ax=plt.subplots(figsize=(6.8,3.1))
    for eng,(lab,c,mk) in SRC.items():
        if eng not in SWEEPS: continue
        rows=[r for r in json.load(open(SWEEPS[eng])) if not r.get('error')]
        rows.sort(key=lambda r:r['completion_tokens'])
        x=np.array([r['completion_tokens'] for r in rows])/1000
        y=np.array([r.get('ttft_s',0)+r['decode_s'] for r in rows])
        ax.plot(x,y,color=c,marker=mk,mfc=c,label=lab,zorder=3)
        s=y[0]/(x[0]*1000); ax.plot(x,s*x*1000,color=c,ls="--",lw=1.5,alpha=0.85,zorder=2)
        ax.fill_between(x,s*x*1000,y,color=c,alpha=0.10,lw=0,zorder=1)
        err=y[-1]/(s*x[-1]*1000)
        ed=(-118,-4) if eng=="vllm" else (-40,-32)
        errbox(ax,x[-1],y[-1],f"err {err:.2f}$\\times$",c,dx=ed[0],dy=ed[1])
    # optional vertical marks, e.g. a break length: --mark vllm=1010 (k tokens)
    for eng_m,Lstar in marks:
        col=SRC.get(eng_m,("","0.3",""))[1]; lab="L*"
        ax.axvline(Lstar,color=col,ls="--",lw=1.6,alpha=0.8,zorder=1)
        ax.text(Lstar+14,0.5,lab,transform=ax.get_xaxis_transform(),
                fontsize=13.5,fontweight="bold",color=col,va="center",ha="left")
    ax.set_xlim(left=100,right=1030)
    ax.text(0.03,0.93,label,transform=ax.transAxes,fontsize=14,fontweight="bold",va="top")
    ax.set_xlabel(r"Output length $\ell$ (k tokens)"); ax.set_ylabel("Inference time (s)")
    for sp in ax.spines.values(): sp.set_visible(True)
    boldticks(ax)
    h=[Line2D([0],[0],color="#E8792B",marker="o",lw=2,label="vLLM"),
       Line2D([0],[0],color="#7C4FD6",marker="^",lw=2,label="SGLang"),
       Line2D([0],[0],color="0.35",lw=2,label="measured"),
       Line2D([0],[0],color="0.35",lw=1.5,ls="--",label="extrapolation")]
    ax.legend(handles=h,loc="lower center",bbox_to_anchor=(0.5,1.01),ncol=4,frameon=False,fontsize=12)
    plt.tight_layout(); Path(out).parent.mkdir(parents=True,exist_ok=True)
    plt.savefig(out,bbox_inches="tight"); plt.close(); print("saved",out)


def reasoning(PANELS, out):
    COLS=["#C1362F","#7C4FD6","#3A7CA5","#E8792B"]
    fig,axs=plt.subplots(1,len(PANELS),figsize=(3.45*len(PANELS),2.5),squeeze=False)
    axs=axs[0]
    for ax,(lab,path),c in zip(axs,PANELS,COLS):
        P=csv_pts(path); x=np.array([p[0] for p in P])/1000; y=np.array([p[1] for p in P])
        norm=[p for p in P if p[0]<=NORMAL_MAX]; ele=[p for p in P if p[0]>NORMAL_MAX]
        ax.plot(x,y,color=c,lw=2,zorder=3)
        if norm: ax.plot([p[0]/1000 for p in norm],[p[1] for p in norm],'o',mfc='white',mec=c,mew=1.6,ms=7,zorder=4)
        if ele: ax.plot([p[0]/1000 for p in ele],[p[1] for p in ele],'o',mfc=c,mec=c,ms=7,zorder=4)
        s=linfit_normal(P); ax.plot(x,s*x*1000,color=c,ls="--",lw=1.4,alpha=0.85,zorder=2)
        ax.fill_between(x,s*x*1000,y,color=c,alpha=0.10,lw=0,zorder=1)
        ax.plot([x[-1],x[-1]],[s*x[-1]*1000,y[-1]],color=c,ls=":",lw=1.4,zorder=2)
        err=y[-1]/(s*x[-1]*1000); errbox(ax,x[-1],y[-1],f"{err:.2f}$\\times$",c,dx=-64,dy=-4)
        ax.text(0.04,0.95,lab,transform=ax.transAxes,fontsize=13,fontweight="bold",color=c,va="top")
        ax.set_xlabel(r"Output length $\ell$ (k tokens)")
        for sp in ax.spines.values(): sp.set_visible(True)
        boldticks(ax)
    axs[0].set_ylabel("Inference time (s)")
    h=[Line2D([0],[0],marker='o',color='0.35',mfc='white',lw=0,label='normal'),
       Line2D([0],[0],marker='o',color='0.35',mfc='0.35',lw=0,label='elephant'),
       Line2D([0],[0],color='0.35',lw=2,label='fitting line'),
       Line2D([0],[0],color='0.35',ls='--',lw=1.4,label='extrapolation')]
    fig.legend(handles=h,loc="lower center",bbox_to_anchor=(0.5,0.955),ncol=4,frameon=False,fontsize=12)
    plt.tight_layout(rect=[0,0,1,0.985]); Path(out).parent.mkdir(parents=True,exist_ok=True)
    plt.savefig(out,bbox_inches="tight"); plt.close(); print("saved",out)



def _kv(items):
    return [tuple(x.split("=", 1)) for x in items]


def main():
    ap = argparse.ArgumentParser(description="Single-request figures")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("four-engine"); a1.add_argument("--csv", action="append", required=True, metavar="ENGINE=CSV")
    a1.add_argument("--label", default="Qwen2.5-7B-1M"); a1.add_argument("--out", required=True)
    a2 = sub.add_parser("ultralong"); a2.add_argument("--sweep", action="append", required=True, metavar="ENGINE=JSON")
    a2.add_argument("--mark", action="append", default=[], metavar="ENGINE=KTOKENS")
    a2.add_argument("--label", default="Qwen2.5-7B-1M"); a2.add_argument("--out", required=True)
    a3 = sub.add_parser("reasoning"); a3.add_argument("--panel", action="append", required=True, metavar="LABEL=CSV")
    a3.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "four-engine":
        four_engine(dict(_kv(a.csv)), a.out, a.label)
    elif a.cmd == "ultralong":
        ultralong(dict(_kv(a.sweep)), a.out, a.label, [(e, float(v)) for e, v in _kv(a.mark)])
    else:
        reasoning(_kv(a.panel), a.out)


if __name__ == "__main__":
    main()

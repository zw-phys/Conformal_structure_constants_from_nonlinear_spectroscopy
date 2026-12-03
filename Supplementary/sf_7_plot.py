import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,FuncFormatter
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
INPUTS=tuple(HERE/f'sf_7_{letter}.csv'for letter in 'ab')
OUTPUT=HERE/'SFig_7.png'
PR_2COLUMN_WIDTH_IN=6.7
FIGURE_HEIGHT_IN=0.8*PR_2COLUMN_WIDTH_IN/3.236
COLORS=('#F20D0D','#0D2DFF')
plt.rcParams.update({'text.usetex':True,'text.latex.preamble':'\\usepackage{amsmath}\\usepackage{bm}','font.family':'serif','font.serif':['Times'],'font.size':8,'axes.labelsize':10,'axes.labelpad':2,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,'axes.linewidth':0.65})
def _validate_paths(data_dir,output_png):
 output_png=Path(output_png)
 if output_png.suffix.lower()!='.png':
  raise ValueError('Figure output must have a .png suffix')
 required=[Path(data_dir)/f'sf_7_{letter}.csv' for letter in 'ab']
 missing=[path for path in required if not path.is_file()]
 if missing:
  names=', '.join(str(path) for path in missing)
  calculators=', '.join(path.with_name(path.stem+'_calc.py').name for path in missing)
  raise FileNotFoundError(f'Missing CSV input(s): {names}. Run {calculators} separately before plotting.')
 output_png.parent.mkdir(parents=True,exist_ok=True)
 return output_png
def plot(output_png=OUTPUT):
 output_png=_validate_paths(HERE,output_png)
 data=pd.concat([pd.read_csv(path)for path in INPUTS],ignore_index=True)
 fig,axes=plt.subplots(1,2,figsize=(PR_2COLUMN_WIDTH_IN,FIGURE_HEIGHT_IN),layout='constrained')
 fig.get_layout_engine().set(w_pad=0.03,h_pad=0.025,wspace=0.045)
 for ax,L,color,panel in zip(axes,(18,26),COLORS,'ab'):
  d=data.loc[data.L.eq(L)].sort_values('alpha_scanned');a=d.alpha_scanned.to_numpy();w=d.fitted_weight.to_numpy()
  coefficients=np.polynomial.polynomial.polyfit(a,w,2);dense=np.linspace(-.25,-.15,501);alpha=-coefficients[1]/(2*coefficients[2])
  ax.plot(dense,np.polynomial.polynomial.polyval(dense,coefficients),color=color,linewidth=1.5)
  ax.plot(a,w,'o',markersize=3.5,markerfacecolor='none',markeredgewidth=1,color=color)
  ax.axvline(alpha,color='#929AA3',linewidth=1.5,linestyle=':',zorder=1)
  ax.set(xlabel=r'$\boldsymbol{\alpha}$',ylabel=r'$\boldsymbol{W_{\sigma^\prime}\ (10^{-4})}$',xlim=(-.253,-.147),ylim=(-max(w)*.025,max(w)*1.12))
  ax.set_xticks([-.25,-.225,-.2,-.175,-.15])
  ax.xaxis.set_major_formatter(FuncFormatter(lambda value,_:f'${value:g}$'))
  ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'${value/1e-4:g}$'))
  ax.xaxis.set_minor_locator(AutoMinorLocator(2));ax.yaxis.set_minor_locator(AutoMinorLocator(2))
  ax.tick_params(which='both',direction='in',top=True,right=True,width=0.65,pad=2)
  ax.tick_params(which='major',length=2.5);ax.tick_params(which='minor',length=1.4)
  ax.text(0.0,1.015,f'\\textbf{{({panel})}}',transform=ax.transAxes,va='bottom',fontsize=11)
 output_png=Path(output_png);fig.savefig(output_png,format='png',dpi=600,bbox_inches='tight',pad_inches=0.01);plt.close(fig)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args();plot(a.output)

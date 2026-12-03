import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,FuncFormatter,NullFormatter
import pandas as pd
HERE=Path(__file__).resolve().parent
INPUTS=tuple(HERE/f'sf_8_{letter}.csv'for letter in 'abc')
OUTPUT=HERE/'SFig_8.png'
PR_2COLUMN_WIDTH_IN=6.7
FIGURE_HEIGHT_IN=PR_2COLUMN_WIDTH_IN/3.236
FAMILIES=(('allowed_two','#F20D0D','o-',r'$L^{-6/5},L^{-2}$'),('allowed_three_24','#0D2DFF','s--',r'$L^{-6/5},L^{-2},L^{-12/5}$'))
plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.serif':['Times'],'text.latex.preamble':'\\usepackage{amsmath}\\usepackage{bm}','font.size':8,'axes.labelsize':10,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':0.65,'lines.linewidth':1.5,'lines.markersize':3.5,'lines.markeredgewidth':1,'savefig.dpi':600})
def _validate_paths(data_dir,output_png):
 output_png=Path(output_png)
 if output_png.suffix.lower()!='.png':
  raise ValueError('Figure output must have a .png suffix')
 required=[Path(data_dir)/f'sf_8_{letter}.csv' for letter in 'abc']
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
 fig,axs=plt.subplots(1,3,figsize=(PR_2COLUMN_WIDTH_IN,FIGURE_HEIGHT_IN),sharey=True,layout='constrained')
 fig.get_layout_engine().set(w_pad=0.035,h_pad=0.025,wspace=0.035)
 for ax,channel,panel in zip(axs,('epsilon_first','sigma_first','shared'),'abc'):
  for family,color,style,label in FAMILIES:
   d=data[(data.channel==channel)&(data.family==family)].sort_values('L_min')
   ax.fill_between(d.L_min,d.minimum,d.maximum,color=color,alpha=.16)
   ax.plot(d.L_min,d['median'],style,markersize=3.5,linewidth=1.5,markeredgewidth=1,color=color,label=label)
  ax.axhline(.5,color='#5B6573',linewidth=1.5,linestyle=':',label='TCI CFT',zorder=1)
  ax.set_xlabel(r'$\boldsymbol{L_{\min}}$');ax.set_xticks([10,12,14,16]);ax.set_xlim(9.7,16.3)
  ax.xaxis.set_major_formatter(FuncFormatter(lambda value,_:f'${value:g}$'))
  ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'${value:g}$'))
  ax.xaxis.set_minor_locator(AutoMinorLocator(2));ax.yaxis.set_minor_locator(AutoMinorLocator(2))
  ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_minor_formatter(NullFormatter())
  ax.tick_params(which='both',direction='in',top=True,right=True,labelsize=8,width=0.65)
  ax.tick_params(which='major',length=2.5,pad=1.5);ax.tick_params(which='minor',length=1.4)
  ax.xaxis.labelpad=1.5;ax.yaxis.labelpad=1.5
  ax.text(0.0,1.015,f'\\textbf{{({panel})}}',transform=ax.transAxes,fontsize=11,va='bottom')
 axs[0].set_ylabel(r'\textbf{Free} $\boldsymbol{C_\infty}$')
 axs[0].legend(loc='upper left',fontsize=8,frameon=False,handlelength=1.7,borderpad=0.15,labelspacing=0.25)
 output_png=Path(output_png);fig.savefig(output_png,format='png',dpi=600,bbox_inches='tight',pad_inches=0.01);plt.close(fig)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args()
 plot(a.output)

from pathlib import Path
import argparse
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import AutoMinorLocator,FixedLocator,FuncFormatter,NullFormatter
HERE=Path(__file__).resolve().parent
DATA_DIR=HERE
OUTPUT_PNG=HERE/'SFig_1.png'
PR_2COLUMN_WIDTH_IN=6.7
def format_axis(axis,x_ticks,y_ticks,y_unit=1.0):
 axis.set_xlim(x_ticks[0],x_ticks[-1])
 axis.set_ylim(y_ticks[0],y_ticks[-1])
 axis.xaxis.set_major_locator(FixedLocator(x_ticks))
 axis.yaxis.set_major_locator(FixedLocator(y_ticks))
 axis.xaxis.set_major_formatter(FuncFormatter(lambda value,position:f'${value:g}$'))
 axis.yaxis.set_major_formatter(FuncFormatter(lambda value,position:f'${value / y_unit:g}$'))
 axis.xaxis.set_minor_locator(AutoMinorLocator(2))
 axis.yaxis.set_minor_locator(AutoMinorLocator(2))
 axis.xaxis.set_minor_formatter(NullFormatter())
 axis.yaxis.set_minor_formatter(NullFormatter())
 axis.tick_params(which='both',direction='in',top=True,right=True,labelsize=8,width=0.65)
 axis.tick_params(which='major',length=2.5,pad=1.5)
 axis.tick_params(which='minor',length=1.4)
 axis.xaxis.labelpad=1.5
 axis.yaxis.labelpad=1.5
def _validate_paths(data_dir,output_png):
 output_png=Path(output_png)
 if output_png.suffix.lower()!='.png':
  raise ValueError('Figure output must have a .png suffix')
 required=[Path(data_dir)/f'sf_1_{letter}.csv' for letter in 'abc']
 missing=[path for path in required if not path.is_file()]
 if missing:
  names=', '.join(str(path) for path in missing)
  calculators=', '.join(path.with_name(path.stem+'_calc.py').name for path in missing)
  raise FileNotFoundError(f'Missing CSV input(s): {names}. Run {calculators} separately before plotting.')
 output_png.parent.mkdir(parents=True,exist_ok=True)
 return output_png
def plot(data_dir:Path,output_png:Path)->None:
 output_png=_validate_paths(data_dir,output_png)
 real=pd.read_csv(data_dir/'sf_1_a.csv')
 imaginary=pd.read_csv(data_dir/'sf_1_b.csv')
 scan=pd.read_csv(data_dir/'sf_1_c.csv')
 extent=(real.deltaSigma_eta.min(),real.deltaSigma_eta.max(),real.delta1_eta.min(),real.delta1_eta.max())
 plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.serif':['Times'],'text.latex.preamble':'\\usepackage{amsmath}\\usepackage{bm}','font.size':8,'axes.labelsize':10,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':0.65,'lines.linewidth':1.5,'lines.markersize':3.5,'lines.markeredgewidth':1,'savefig.dpi':600})
 fig,ax=plt.subplots(1,3,figsize=(PR_2COLUMN_WIDTH_IN,PR_2COLUMN_WIDTH_IN/3.236),layout='constrained')
 fig.get_layout_engine().set(w_pad=0.035,h_pad=0.025,wspace=0.035)
 for i,(table,component)in enumerate([(real,'real'),(imaginary,'imag')]):
  image=table.pivot(index='delta1_eta',columns='deltaSigma_eta',values='residual')
  residual=image.to_numpy()
  lower=np.floor(residual.min()/0.0001)*0.0001
  upper=np.ceil(residual.max()/0.0001)*0.0001
  im=ax[i].pcolormesh(image.columns.to_numpy(),image.index.to_numpy(),residual,cmap='RdBu_r',shading='nearest',edgecolors='none',norm=TwoSlopeNorm(vmin=lower,vcenter=0,vmax=upper))
  colorbar=fig.colorbar(im,ax=ax[i],fraction=0.045,pad=0.025,aspect=30,ticks=[lower,0,upper],format=FuncFormatter(lambda value,position:f'${value / 0.0001:g}$'))
  colorbar.ax.set_xlabel('$\\boldsymbol{10^{-4}}$',fontsize=10,labelpad=3)
  colorbar.ax.xaxis.set_label_position('top')
  colorbar.ax.tick_params(which='both',direction='in',labelsize=8,length=2,width=0.65,pad=1.5)
  colorbar.ax.yaxis.set_minor_locator(AutoMinorLocator(2))
  colorbar.ax.yaxis.set_minor_formatter(NullFormatter())
  ax[i].set_xlabel('$\\boldsymbol{\\delta_\\Sigma/\\eta}$',fontsize=10)
  ax[i].set_ylabel('$\\boldsymbol{\\delta_1/\\eta}$',fontsize=10)
  format_axis(ax[i],np.linspace(extent[0],extent[1],3),np.linspace(extent[2],extent[3],3))
 colors=['#F20D0D','#0D2DFF','#17823B']
 linestyles=['-','--','-.']
 markers=['o','s','^']
 for i,degree in enumerate((1,2,3)):
  curve=scan[scan.degree==degree].sort_values('configuration_index')
  x=curve.configuration_index.to_numpy()
  y=curve.complex_error_recomputed.to_numpy()
  markevery=np.unique(np.round(np.linspace(0,len(x)-1,min(8,len(x)))).astype(int))
  ax[2].plot(x,y,color=colors[i],linestyle=linestyles[i],marker=markers[i],markevery=markevery,linewidth=1.5,markersize=3.5,markeredgewidth=1,label=rf'$d={degree}$')
 ax[2].set_xlabel(r'\textbf{Configuration index}',fontsize=10)
 ax[2].set_ylabel(r'$\boldsymbol{|\widehat{C}_{\mathrm{freq}}-C_L^{\mathrm{dir}}|\ (10^{-5})}$',fontsize=10)
 format_axis(ax[2],np.arange(0,9,2),np.array([0,1.2,2.4,3.6])*1e-5,y_unit=1e-5)
 ax[2].set_xlim(-0.16,8.16)
 ax[2].set_ylim(-0.04*scan.complex_error_recomputed.max(),3.6e-5)
 ax[2].yaxis.tick_right()
 ax[2].yaxis.set_label_position('right')
 ax[2].legend(loc='upper left',fontsize=8,frameon=False,handlelength=1.7,borderpad=0.15,labelspacing=0.25)
 for axis,letter in zip(ax,'abc'):
  axis.text(0.0,1.015,f'\\textbf{{({letter})}}',transform=axis.transAxes,fontsize=11,va='bottom')
 fig.savefig(output_png,format='png',bbox_inches='tight',pad_inches=0.01,dpi=600)
 plt.close(fig)
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output',type=Path,default=OUTPUT_PNG)
 parser.add_argument('--data-dir',type=Path,default=DATA_DIR)
 args=parser.parse_args()
 plot(args.data_dir,args.output)

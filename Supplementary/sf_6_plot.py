"""Plot the two mixed-channel CSV panels using the supplementary figure style."""
from pathlib import Path
import argparse
import csv
import sys
sys.dont_write_bytecode=True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,FuncFormatter,LogLocator
HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'SFig_6.png'
PR_2COLUMN_WIDTH_IN=6.7
FIGURE_HEIGHT_IN=0.8*PR_2COLUMN_WIDTH_IN/3.236
COLORS={'epsilon_first':'#0D2DFF','sigma_first':'#F20D0D'}
plt.rcParams.update({'text.usetex':True,'text.latex.preamble':'\\usepackage{amsmath}\\usepackage{bm}','font.family':'serif','font.serif':['Times'],'font.size':8,'axes.labelsize':10,'axes.labelpad':2,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,'axes.linewidth':0.65})

def read(input_csv,channel):
 with input_csv.open(newline='') as stream:
  rows=[r for r in csv.DictReader(stream) if r['readout']=='prime' and r['channel']==channel]
 return sorted(rows,key=lambda r:int(r['L']))

def plot(output_png=OUTPUT,data_dir=HERE):
 output_png=Path(output_png)
 if output_png.suffix.lower()!='.png':
  raise ValueError('Figure output must have a .png suffix')
 input_a=Path(data_dir)/'sf_6_a.csv'
 input_b=Path(data_dir)/'sf_6_b.csv'
 missing=[path for path in (input_a,input_b)if not path.is_file()]
 if missing:
  names=', '.join(str(path)for path in missing)
  calculators=', '.join(path.stem+'_calc.py'for path in missing)
  raise FileNotFoundError(f'Missing CSV input(s): {names}. Run {calculators} separately before plotting.')
 output_png.parent.mkdir(parents=True,exist_ok=True)
 main=read(input_a,'epsilon_first');cross=read(input_a,'sigma_first')
 fig,(ax,bx)=plt.subplots(1,2,figsize=(PR_2COLUMN_WIDTH_IN,FIGURE_HEIGHT_IN),layout='constrained')
 fig.get_layout_engine().set(w_pad=0.03,h_pad=0.025,wspace=0.045)
 for rows,marker,label,key,channel in [(main,'o',r'$0\to\epsilon\to\sigma^\prime$','audit_C_direct','epsilon_first'),(cross,'s',r'$0\to\sigma\to\sigma^\prime$','audit_C_direct','sigma_first')]:
  color=COLORS[channel]
  L=np.array([int(r['L']) for r in rows]); direct=np.array([float(r[key]) for r in rows]); extracted=np.array([float(r['C_real']) for r in rows])
  ax.plot(1/L,direct,marker=marker,markerfacecolor='none',markeredgecolor=color,markersize=5,markeredgewidth=1,color=color,linewidth=1.5,label=label)
  ax.plot(1/L,extracted,marker=marker,markerfacecolor=color,markeredgecolor=color,markersize=2.2,markeredgewidth=0,linestyle='none')
  error_rows=read(input_b,channel)
  error_L=np.array([int(r['L'])for r in error_rows]);err=np.array([float(r['audit_complex_error'])for r in error_rows])
  bx.semilogy(error_L,err,marker=marker,color=color,markersize=3.5,markeredgewidth=1,linewidth=1.5)
 ax.axhline(.5,color='#5B6573',linestyle=':',linewidth=1.5,zorder=1,label='TCI CFT')
 ax.set(xlabel=r'$\boldsymbol{1/L}$',ylabel=r'$\boldsymbol{C_L}$',xlim=(.025,.175),ylim=(.438,.507))
 ax.set_xticks([.04,.08,.12,.16]);ax.set_yticks([.44,.46,.48,.50])
 legend_options=dict(frameon=False,fontsize=8,handlelength=1.3,handletextpad=0.35,labelspacing=0.2,borderaxespad=0.35)
 ax.legend(loc='lower left',**legend_options)
 bx.set(xlabel=r'$\boldsymbol{L}$',ylabel=r'$\boldsymbol{|\widehat C_{\mathrm{freq}}-C_L^{\mathrm{dir}}|\ (10^{-12})}$',xlim=(5,27))
 bx.set_xticks([6,10,14,18,22,26]);bx.set_ylim(2e-13,2e-12)
 bx.set_yticks([2e-13,5e-13,1e-12,2e-12]);bx.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'${value/1e-12:g}$'))
 bx.yaxis.set_minor_locator(LogLocator(base=10,subs=[]))
 ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'${value:g}$'))
 ax.yaxis.set_minor_locator(AutoMinorLocator(2))
 for a,panel in [(ax,'a'),(bx,'b')]:
  a.xaxis.set_major_formatter(FuncFormatter(lambda value,_:f'${value:g}$'))
  a.xaxis.set_minor_locator(AutoMinorLocator(2))
  a.tick_params(which='both',direction='in',top=True,right=True,width=0.65,pad=2)
  a.tick_params(which='major',length=2.5)
  a.tick_params(which='minor',length=1.4)
  a.text(0.0,1.015,f'\\textbf{{({panel})}}',transform=a.transAxes,va='bottom',fontsize=11)
 fig.savefig(output_png,format='png',dpi=600,bbox_inches='tight',pad_inches=0.01)
 plt.close(fig)

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output',type=Path,default=OUTPUT,help='Figure path; default is beside this script')
 parser.add_argument('--data-dir',type=Path,default=HERE,help='Directory containing sf_6_a.csv and sf_6_b.csv')
 args=parser.parse_args()
 plot(args.output,args.data_dir)

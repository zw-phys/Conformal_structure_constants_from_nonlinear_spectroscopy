"""Fresh two-channel response, gap-only critical calibration and free-intercept fits.
This calculation does not read a saved OPE result, target value, or old fit.
Full L=28 calculations require substantial memory and time.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import mixed_model_calc as mixed
import linear_calibration_calc as linear
LENGTHS=range(10,29,2)
GAP_LENGTHS=range(6,29,2)
G_NODES=np.array([.85587,.856,.85608])
G0=.856
H=.001
STATES=96
CHANNELS=('epsilon_first','sigma_first')
FAMILIES={'allowed_two':(1.2,2.),'allowed_three_24':(1.2,2.,2.4),'phenomenological_three_3':(1.2,2.,3.),'stress_only':(2.,),'empirical_1':(1.,2.),'empirical_08':(.8,2.)}
GAP_FAMILIES=((1.2,2.),(1.2,2.,2.4),(1.2,2.,3.))
MINIMA=(10,12,14,16)
PRIMARY_FAMILIES=('allowed_two','allowed_three_24')
OUTPUT=Path(__file__).with_name('st_53.csv')
def least_squares(X,y):
    scales=np.linalg.norm(X,axis=0)
    beta,_,rank,singular=np.linalg.lstsq(X/scales,y,rcond=None)
    beta/=scales
    weights=np.linalg.pinv(X/scales)[0]/scales[0]
    error=X@beta-y
    return beta,dict(rank=int(rank),columns=X.shape[1],residual_dof=len(y)-X.shape[1],
                     rms=float(np.sqrt(np.mean(error**2))),max_residual=float(max(abs(error))),
                     scaled_condition=float(singular[0]/singular[-1]),
                     intercept_weights_json=json.dumps(weights.tolist()),
                     intercept_noise_amplification_l1=float(sum(abs(weights))))

def matrix(L,powers):
    L=np.asarray(L,float)
    return np.column_stack([np.ones_like(L)]+[L**(-p) for p in powers])

def interpolate(group,g):
    values=np.array([group.loc[np.isclose(group.g,node,rtol=0,atol=1e-10),'C_real'].item()
                     for node in G_NODES])
    x=(G_NODES-.856)/.0001
    coefficients=np.linalg.solve(np.vander(x,3,increasing=True),values)
    target=(g-.856)/.0001
    quadratic=float(np.dot([1.,target,target**2],coefficients))
    linear=float(np.interp(g,G_NODES[[0,-1]],values[[0,-1]]))
    return quadratic,linear,coefficients

def condition_data(frame,candidates,maxL):
    rows=[]; slopes=[]
    for length in range(10,maxL+1,2):
        for channel in CHANNELS:
            group=frame[(frame.L==length)&(frame.channel==channel)]
            for g in G_NODES:
                if np.count_nonzero(np.isclose(group.g,g,rtol=0,atol=1e-10))!=1:
                    raise ValueError(f'Need exactly one response for L={length}, channel={channel}, g={g}')
            central,_,coef=interpolate(group,.856)
            slopes.append(dict(L=length,channel=channel,dC_dg=coef[1]/.0001,
                               d2C_dg2=2*coef[2]/.0001**2,
                               scaled_derivative=coef[1]/.0001/length**.8))
            for candidate in candidates.itertuples():
                value,linear,_=interpolate(group,candidate.g_c)
                rows.append(dict(candidate_id=candidate.candidate_id,g_c=candidate.g_c,
                                 L=length,channel=channel,C_real=value,C_center=central,
                                 shift_from_center=value-central,linear_C_real=linear,
                                 quadratic_minus_linear=value-linear))
    return pd.DataFrame(rows),pd.DataFrame(slopes)

def independent_fits(data,maxL):
    fits=[]; holdouts=[]
    for (candidate,channel),group in data.groupby(['candidate_id','channel']):
        for family,powers in FAMILIES.items():
            for low in MINIMA:
                train=group[group.L>=low].sort_values('L')
                if len(train)<len(powers)+3:
                    continue
                beta,diag=least_squares(matrix(train.L,powers),train.C_real.to_numpy())
                beta_linear,_=least_squares(matrix(train.L,powers),train.linear_C_real.to_numpy())
                fits.append(dict(candidate_id=candidate,g_c=group.g_c.iloc[0],channel=channel,
                                 family=family,primary_family=family in PRIMARY_FAMILIES,
                                 L_min=low,L_max=maxL,C_infinite=beta[0],
                                 C_infinite_linear_interpolation=beta_linear[0],
                                 interpolation_intercept_shift=beta[0]-beta_linear[0],
                                 coefficients=json.dumps(beta.tolist()),**diag))
                for upper in (20,22,24,26):
                    subset=train[train.L<=upper];test=train[train.L>upper]
                    if len(subset)<len(powers)+3 or test.empty:
                        continue
                    b,d=least_squares(matrix(subset.L,powers),subset.C_real.to_numpy())
                    predictions=matrix(test.L,powers)@b
                    for row,prediction in zip(test.itertuples(),predictions):
                        holdouts.append(dict(candidate_id=candidate,g_c=row.g_c,channel=channel,
                                             family=family,L_min=low,L_train_max=upper,L_test=row.L,
                                             prediction=prediction,observed=row.C_real,error=prediction-row.C_real,
                                             scope='OPE held out; g candidate calibrated independently from gaps',**d))
    return pd.DataFrame(fits),pd.DataFrame(holdouts)

def joint_fits(data,maxL,independent):
    rows=[]
    for candidate,group in data.groupby('candidate_id'):
        for family,powers in FAMILIES.items():
            for low in MINIMA:
                table=group[group.L>=low].sort_values(['channel','L'])
                if table.L.nunique()<len(powers)+3:
                    continue
                L=table.L.to_numpy(float)
                X=np.column_stack([np.ones(len(table))]+
                    [(table.channel.to_numpy()==channel)*L**(-p) for channel in CHANNELS for p in powers])
                beta,diag=least_squares(X,table.C_real.to_numpy())
                beta_linear,_=least_squares(X,table.linear_C_real.to_numpy())
                singles=independent[(independent.candidate_id==candidate)&
                                    (independent.family==family)&(independent.L_min==low)]
                separate_rss=sum(row.rms**2*(row.residual_dof+row.columns) for row in singles.itertuples())
                joint_rss=diag['rms']**2*len(table)
                rows.append(dict(candidate_id=candidate,g_c=group.g_c.iloc[0],family=family,
                                 primary_family=family in PRIMARY_FAMILIES,L_min=low,L_max=maxL,
                                 C_infinite=beta[0],independent_intercept_spread=float(np.ptp(singles.C_infinite)),
                                 C_infinite_linear_interpolation=beta_linear[0],
                                 interpolation_intercept_shift=beta[0]-beta_linear[0],
                                 joint_to_independent_rss=joint_rss/separate_rss if separate_rss else None,
                                 coefficients=json.dumps(beta.tolist()),**diag))
    return pd.DataFrame(rows)

def envelope(frame,keys):
    rows=[]
    for name,group in frame.groupby(keys):
        name=(name,) if not isinstance(name,tuple) else name
        rows.append(dict(zip(keys,name),count=len(group),minimum=float(group.C_infinite.min()),
                         maximum=float(group.C_infinite.max()),median=float(group.C_infinite.median())))
    return rows

def gap_arrays(points):
    ls=np.array(sorted(points.L.unique()),float)
    rr=np.empty((2,3,len(ls)))
    for j,L in enumerate(ls):
        d=points[points.L==L].sort_values('g')
        if not np.allclose(d.g,[G0-H,G0,G0+H],atol=1e-13,rtol=0):
            raise ValueError('Unexpected g grid')
        rr[:,:,j]=d[['r_eps_sigma','r_prime_eps']].to_numpy().T
    return ls,rr

def gap_scaled_fit(design,y):
    scale=np.linalg.norm(design,axis=0)
    coef,_,rank,s=np.linalg.lstsq(design/scale,y,rcond=None)
    if rank!=design.shape[1]: raise ValueError('Rank deficient')
    return coef/scale,float(s[0]/s[-1])

def gap_calibrate(ls,rr,powers,low,high,quadratic=False):
    keep=(ls>=low)&(ls<=high)
    L=ls[keep];r=rr[:,:,keep];n=len(L);p=len(powers)
    if n-p-1<2: return None
    slope=(r[:,2]-r[:,0])/(2*H)
    curvature=(r[:,2]+r[:,0]-2*r[:,1])/(2*H*H) # coefficient of delta_g**2
    y=(r[:,1]-1).ravel()
    D=np.zeros((2*n,2*p))
    for c in range(2): D[c*n:(c+1)*n,c*p:(c+1)*p]=np.column_stack([L**-x for x in powers])
    if quadratic:
        residuals=[]
        for vec in (y,slope.ravel()*H,curvature.ravel()*H*H):
            a,_=gap_scaled_fit(D,vec);residuals.append(vec-D@a)
        cost=np.zeros(5)
        for i in range(3):
            for j in range(3):cost[i+j]+=np.dot(residuals[i],residuals[j])
        roots=np.polynomial.polynomial.polyroots(np.arange(1,5)*cost[1:])
        candidates=[-1.,1.]+[float(z.real) for z in roots if abs(z.imag)<1e-8 and -1<=z.real<=1]
        u=min(candidates,key=lambda x:np.polynomial.polynomial.polyval(x,cost))
        delta=u*H
        corrected=y+slope.ravel()*delta+curvature.ravel()*delta*delta
        a,_=gap_scaled_fit(D,corrected)
        _,condition=gap_scaled_fit(np.column_stack([D,(slope.ravel()+2*curvature.ravel()*delta)*H]),corrected)
        residual=D@a-corrected
    else:
        b,condition=gap_scaled_fit(np.column_stack([D,slope.ravel()]),y)
        a=b[:-1];delta=-b[-1]
        residual=D@a-(y+slope.ravel()*delta)
    row=dict(powers='+'.join(map(str,powers)),L_min=low,L_max=high,n_sizes=n,
             model='quadratic_g_interpolation' if quadratic else 'linear_g_interpolation',
             g_c=G0+delta,delta_g=delta,inside_original_bracket=abs(delta)<=H,
             max_normalized_gap_residual=float(np.max(abs(residual))),
             rms_normalized_gap_residual=float(np.sqrt(np.mean(residual**2))),
             scaled_condition=condition,coefficients_json=json.dumps(a.tolist()),
             max_retuning_curvature=float(np.max(abs(curvature*delta*delta))))
    return row,(L,r,a,slope,curvature,delta)

def gap_heldout(ls,rr,powers,low,high,quadratic):
    ans=gap_calibrate(ls,rr,powers,low,high,quadratic)
    if ans is None:return []
    fit,(L,r,a,slope,curvature,delta)=ans
    p=len(powers);test=ls>high
    if not np.any(test):return []
    x=np.column_stack([np.ones(len(L)),*[L**-ex for ex in powers]])
    lt=ls[test];xt=np.column_stack([np.ones(len(lt)),*[lt**-ex for ex in powers]])
    rows=[]
    for c,name in enumerate(('epsilon_over_sigma','sigma_prime_over_epsilon')):
        sb,sc=gap_scaled_fit(x,slope[c]/L**.8)
        qb,qc=gap_scaled_fit(x,curvature[c]/L**1.6)
        st=(xt@sb)*lt**.8;qt=(xt@qb)*lt**1.6
        decay=np.column_stack([lt**-ex for ex in powers])@a[c*p:(c+1)*p]
        for gi,dg in enumerate((-H,0.,H)):
            pred=1+decay+st*(dg-delta)
            if quadratic:pred+=qt*(dg*dg-delta*delta)
            for j,length in enumerate(lt):
                rows.append(dict(**{k:fit[k] for k in ('powers','L_min','L_max','model','g_c')},
                                 channel=name,heldout_L=int(length),g=G0+dg,
                                 predicted=float(pred[j]),observed=float(rr[c,gi,test][j]),
                                 error=float(pred[j]-rr[c,gi,test][j]),
                                 slope_condition=sc,curvature_condition=qc,
                                 use='retrospective holdout; slopes and curvature also predicted from training sizes'))
    return rows

def calculate():
    responses=[];gaps=[]
    for L in LENGTHS:
        for coupling in G_NODES:
            states=(16 if coupling==G0 else 8) if L==28 else ((10000 if L<=12 else STATES) if coupling==G0 else (STATES if L in (14,18) else 32))
            model=mixed.build_mixed_model(L,g=float(coupling),states=states)
            calibration=linear.calibrate_mixed_model(model)
            model['O_sigma_prime']=calibration['beta']*model['O_sigma']-model['O_aux']
            eta=.01*calibration['epsilon_first']['gap_intermediate']
            for channel in CHANNELS:
                grid,fit=mixed.mixed_frequency_from_model(model,calibration[channel],channel,eta)
                value=fit['C_extracted']
                responses.append(dict(L=L,g=float(coupling),channel=channel,C_real=value.real,C_imag=value.imag))
    for L in GAP_LENGTHS:
        for coupling in [G0-H,G0,G0+H]:
            model=mixed.build_mixed_model(L,g=coupling,states=8)
            indices=model['metadata']['indices'];E=model['energy'];ds=E[indices['sigma']];de=E[indices['epsilon']];dp=E[indices['sigma_prime']]
            gaps.append(dict(L=L,g=coupling,gap_sigma=ds,gap_epsilon=de,gap_sigma_prime=dp,r_eps_sigma=de/ds/(8/3),r_prime_eps=dp/de/(35/8)))
    response=pd.DataFrame(responses);points=pd.DataFrame(gaps)
    response.to_csv(OUTPUT.with_name('st_53_responses.csv'),index=False);points.to_csv(OUTPUT.with_name('st_53_gaps.csv'),index=False)
    ls,rr=gap_arrays(points);candidates=[]
    for powers in GAP_FAMILIES:
        for low in MINIMA:
            for quadratic in [False,True]:
                result=gap_calibrate(ls,rr,powers,low,max(GAP_LENGTHS),quadratic)
                if result is None:continue
                row=result[0];row['candidate_id']=('quad_' if quadratic else 'gap_')+'_'.join(str(p).replace('.','p') for p in powers)+'_Lmin'+str(low);candidates.append(row)
    candidates=pd.concat([pd.DataFrame(candidates),pd.DataFrame([dict(candidate_id='working_g',g_c=G0,model='working')])],ignore_index=True)
    candidates.to_csv(OUTPUT.with_name('st_53_gap_candidates.csv'),index=False)
    if np.any((candidates.g_c<G_NODES.min())|(candidates.g_c>G_NODES.max())):raise ValueError('Gap-calibrated coupling lies outside response grid; expand G_NODES')
    data,derivatives=condition_data(response,candidates,max(LENGTHS))
    independent,holdouts=independent_fits(data,max(LENGTHS));joint=joint_fits(data,max(LENGTHS),independent)
    data.to_csv(OUTPUT.with_name('st_53_conditioned.csv'),index=False);derivatives.to_csv(OUTPUT.with_name('st_53_sensitivity.csv'),index=False);holdouts.to_csv(OUTPUT.with_name('st_53_holdouts.csv'),index=False)
    independent['fit_kind']='independent';joint['fit_kind']='shared_intercept';joint['channel']='shared'
    return pd.concat([independent,joint],ignore_index=True)
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)

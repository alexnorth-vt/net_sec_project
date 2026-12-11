"""Team 15 - diagnostics for the MVDR mitigation results (ablation, blind zone, sensitivity).

Usage:  python p3_diagnostics.py [path/to/net_sec_bench2.py]      (about 10-20 s)

Loads the team's own functions from net_sec_bench2.py (calc_aoa, demodulate_signal, apply_beamformer,
text_to_bits) and rebuilds the same signal model with parameters exposed for sweeps. Sections:
  F1  angular separation: interferer fixed, satellite swept finely around the interferer's angle
  F2  spoofer and jammer at the same time (two antennas give MVDR only one null)
  F3  replay spoofer (same data bits as the satellite), printed only
  S1  thermal-noise sweep            S2  jammer-to-signal (J/S) sweep
  S3  spoofer power-advantage sweep  S4  angular separation with thermal noise (blind zone)
  A   noise-free ablation: 1 antenna vs. 2 antennas vs. delay-and-sum vs. MVDR
Writes results/p3_diagnostics/*.csv and figures/p3_diagnostics/*.png. The figure file names
(fig16_*, fig17_*) match the Presentation 3 slide numbers they were first shown on.

Short names used in run():
  bt, bs   true / spoofed data bits (+/-1)      st, ss  the same bits repeated per sample
  car      complex carrier                      jp      jammer position (moves each step)
  ds, dp, dj  inter-antenna phase of satellite, spoofer, jammer (rad)
  x1, x2   samples at antenna 1 and 2            S       satellite received power at antenna 1
  y_mv, y_ds  MVDR and delay-and-sum beamformer outputs
"""
import os, sys, runpy, warnings, string, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
os.makedirs('results/p3_diagnostics', exist_ok=True)
os.makedirs('figures/p3_diagnostics', exist_ok=True)

# Run the team's testbed once to load its functions and constants (its plot window is suppressed).
plt.show = lambda *a, **k: None
SIM = sys.argv[1] if len(sys.argv) > 1 else 'net_sec_bench2.py'
G = runpy.run_path(SIM)
plt.close('all')
calc_aoa, demod, bf = G['calc_aoa'], G['demodulate_signal'], G['apply_beamformer']
text_to_bits = G['text_to_bits']; lam = G['lambda_L1']; spb = G['samples_per_bit']
rx1_pos, rx2_pos = G['rx1_pos'], G['rx2_pos']; R_SAT = G['sat_altitude']


def run(spoof_pwr=3.2e-5, jam_pwr=25e-3, spoof_pos=(10000.,10000.,5.), jam_pos=(10000.,-10000.,5.),
        jam_moves=True, msg_true="SAT_DATA_TRUE ", msg_spoof="SPOOF_SAT_DATA", use_spoof=False, use_jam=False,
        noise_w=0.0, angles=np.linspace(10,170,100), seed=444, spoof_dir_fn=None):
    rng = np.random.default_rng(seed); np.random.seed(seed)
    bt, bs = text_to_bits(msg_true), text_to_bits(msg_spoof)
    st, ss = np.repeat(bt, spb), np.repeat(bs, spb); N = len(st)
    t = np.arange(N)/1e6; car = np.exp(1j*2*np.pi*0.05*t)
    jp = np.array(jam_pos, float); out = []
    bl = rx2_pos - rx1_pos
    for ang in angles:
        r = np.deg2rad(ang); sat = np.array([R_SAT*np.cos(r), 0, R_SAT*np.sin(r)])
        sp = np.array(spoof_dir_fn(ang) if spoof_dir_fn else spoof_pos, float)
        def P(pw, pos, rx): return pw/(4*np.pi*np.linalg.norm(pos-rx)**2)
        def dphi(pos): u=(pos-rx1_pos)/np.linalg.norm(pos-rx1_pos); return 2*np.pi/lam*np.dot(bl,u)
        ds, dp, dj = dphi(sat), dphi(sp), dphi(jp)
        x1 = np.sqrt(2*P(50.0,sat,rx1_pos))*st*car
        x2 = np.sqrt(2*P(50.0,sat,rx2_pos))*st*car*np.exp(1j*ds)
        S = P(50.0,sat,rx1_pos)
        if use_spoof:
            x1 = x1 + np.sqrt(2*P(spoof_pwr,sp,rx1_pos))*ss*car
            x2 = x2 + np.sqrt(2*P(spoof_pwr,sp,rx2_pos))*ss*car*np.exp(1j*dp)
        if use_jam:
            jw = np.random.normal(0,1,N)+1j*np.random.normal(0,1,N)
            x1 = x1 + np.sqrt(P(jam_pwr,jp,rx1_pos))*jw*car
            x2 = x2 + np.sqrt(P(jam_pwr,jp,rx2_pos))*jw*np.exp(1j*dj)*car
        if noise_w > 0:
            x1 = x1 + np.sqrt(noise_w/2)*(rng.normal(size=N)+1j*rng.normal(size=N))
            x2 = x2 + np.sqrt(noise_w/2)*(rng.normal(size=N)+1j*rng.normal(size=N))
        b1 = demod(x1, car, 0.0); b2 = demod(x2, car, ds)
        y_mv = bf(x1, x2, ds, True); y_ds = bf(x1, x2, ds, False)
        bmv = demod(y_mv, car, 0.0); bds = demod(y_ds, car, 0.0)
        ber = lambda b: 100*np.mean(b != bt)
        # output SINR-ish: fidelity of beamformer output to the clean reference
        ref = np.sqrt(2*S)*st*car
        def sinr(y):
            a = np.vdot(ref,y)/np.vdot(ref,ref); e = y - a*ref
            return 10*np.log10(np.abs(a)**2*np.vdot(ref,ref).real/max(np.vdot(e,e).real,1e-300))
        aoa_true = calc_aoa(np.sqrt(2*S)*st*car, np.sqrt(2*S)*st*car*np.exp(1j*ds))
        out.append(dict(angle=ang, aoa_true=aoa_true, aoa_meas=calc_aoa(x1,x2),
                        ber_rx1=ber(b1), ber_rx2=ber(b2), ber_dual=(ber(b1)+ber(b2))/2,
                        ber_das=ber(bds), ber_mvdr=ber(bmv), sinr_das=sinr(y_ds), sinr_mvdr=sinr(y_mv),
                        sep_deg=np.rad2deg(np.arccos(np.clip(np.dot((sat-rx1_pos)/np.linalg.norm(sat), (sp-rx1_pos)/np.linalg.norm(sp-rx1_pos)),-1,1))),
                        spoof_cone=np.rad2deg(np.arccos(np.clip(dp/np.pi,-1,1))), sat_cone=np.rad2deg(np.arccos(np.clip(ds/np.pi,-1,1))),
                        jam_dist=np.linalg.norm(jp-rx1_pos)))
        if jam_moves: jp[0]-=25; jp[1]+=70.11
    return pd.DataFrame(out)

# ======================================================================
# F1-F3: failure cases without receiver noise
# ======================================================================
# --- F1: angular separation. Put interferer on a fixed cone angle; sweep satellite pass finely.
# Spoofer at default (10km,10km,5m): cone angle 45 deg from baseline -> satellite at theta=45 deg is on the same cone.
fine = np.linspace(35,55,401)
sp = run(use_spoof=True, angles=fine)
sp['dcone'] = sp.sat_cone - sp.spoof_cone
print("F1 spoofer, fine sweep around cone match:")
for d in [10,5,2,1,0.5,0.2,0.1,0.05]:
    sub = sp[sp.dcone.abs()<=d]
    print(f"  |dcone|<= {d:5}: n={len(sub):3d} MVDR BER max {sub.ber_mvdr.max():6.2f}  min SINR {sub.sinr_mvdr.min():6.1f} dB")
print("  exact-ish match row:", sp.loc[sp.dcone.abs().idxmin(), ['angle','dcone','ber_mvdr','sinr_mvdr','ber_das']].round(3).to_dict())
# fixed jammer at default start, no motion, fine sweep
jm = run(use_jam=True, angles=fine, jam_moves=False)
jm['dcone'] = jm.sat_cone - np.rad2deg(np.arccos(np.clip(np.dot(np.array([1,0,0]), np.array([1e4,-1e4,5])/np.linalg.norm([1e4,-1e4,5])),-1,1)))
print("F1 jammer (fixed at start pos, cone 45):")
for d in [10,5,2,1,0.5,0.2,0.1,0.05]:
    sub = jm[jm.dcone.abs()<=d]
    print(f"  |dcone|<= {d:5}: n={len(sub):3d} MVDR BER max {sub.ber_mvdr.max():6.2f} mean {sub.ber_mvdr.mean():6.2f} min SINR {sub.sinr_mvdr.min():6.1f} dB")
sp.to_csv('results/p3_diagnostics/f1_spoof_sep.csv', index=False); jm.to_csv('results/p3_diagnostics/f1_jam_sep.csv', index=False)

# --- F2: spoofer AND jammer at the same time (2 elements -> 1 null)
both = run(use_spoof=True, use_jam=True)
print("F2 spoof+jam together: MVDR BER min/mean/max %.2f/%.2f/%.2f ; DAS mean %.2f ; dual no-BF mean %.2f"%(both.ber_mvdr.min(), both.ber_mvdr.mean(), both.ber_mvdr.max(), both.ber_das.mean(), both.ber_dual.mean()))
print("   MVDR SINR mean %.1f dB"%both.sinr_mvdr.mean())
both.to_csv('results/p3_diagnostics/f2_both.csv', index=False)

# --- F3: replay/meaconing spoofer (same data bits as satellite) => coherent with desired signal
rep = run(use_spoof=True, msg_spoof="SAT_DATA_TRUE ")
print("F3 replay spoofer (same bits): MVDR BER max %.2f, MVDR SINR mean %.1f min %.1f dB; DAS SINR mean %.1f"%(rep.ber_mvdr.max(), rep.sinr_mvdr.mean(), rep.sinr_mvdr.min(), rep.sinr_das.mean()))
# message correlation of the team's two messages
bt, bs = text_to_bits("SAT_DATA_TRUE "), text_to_bits("SPOOF_SAT_DATA")
print("   corr(team true, team spoof bits) =", np.mean(bt*bs), " fraction differing =", np.mean(bt!=bs))
# random independent spoof message as a control
random.seed(1); msg = ''.join(random.choice(string.ascii_uppercase) for _ in range(14))
ind = run(use_spoof=True, msg_spoof=msg)
print("   control random msg %r corr %.3f: MVDR SINR mean %.1f"%(msg, np.mean(bt*text_to_bits(msg)), ind.sinr_mvdr.mean()))

# ======================================================================
# S1-S4: sensitivity with thermal noise (5 seeds per point)
# ======================================================================
S = 50.0/(4*np.pi*R_SAT**2)          # team's satellite received power (their units)
kTB = 1.380649e-23*290*1e6            # thermal noise, 290 K, 1 MHz (= sample rate)
print("sat power %.3e, kTB %.3e, SNR/sample %.2f dB, per-bit (20 samples) %.2f dB"%(S,kTB,10*np.log10(S/kTB),10*np.log10(20*S/kTB)))
seeds=[444,1,2,3,4]
def mc(**kw):
    dfs=[run(seed=s, **kw) for s in seeds]; return pd.concat(dfs)
rows=[]
# S1: noise sweep (no attack, spoof, jam) — SNR per sample relative to satellite
for snr in [-10,-5,0,3.9,5,10,20]:
    nw = S/10**(snr/10)
    c = mc(noise_w=nw); s_ = mc(noise_w=nw, use_spoof=True); j = mc(noise_w=nw, use_jam=True)
    rows.append(dict(snr=snr, clean_rx1=c.ber_rx1.mean(), clean_mvdr=c.ber_mvdr.mean(),
        spoof_rx1=s_.ber_rx1.mean(), spoof_das=s_.ber_das.mean(), spoof_mvdr=s_.ber_mvdr.mean(),
        jam_rx1=j.ber_rx1.mean(), jam_das=j.ber_das.mean(), jam_mvdr=j.ber_mvdr.mean()))
s1=pd.DataFrame(rows); print("S1 noise sweep (mean BER %, 5 seeds x 100 angles):"); print(s1.round(2).to_string(index=False)); s1.to_csv('results/p3_diagnostics/s1_noise.csv',index=False)
NW = kTB
# S2: J/S sweep at kTB noise. Scale jammer tx power; J/S quoted at start position (14.14 km)
rows=[]
for js in [0,10,20,30,40,50,60]:
    d0=np.linalg.norm([1e4,-1e4,5.0]); pj = S*10**(js/10)*4*np.pi*d0**2
    j = mc(noise_w=NW, use_jam=True, jam_pwr=pj)
    rows.append(dict(js_db=js, rx1=j.ber_rx1.mean(), das=j.ber_das.mean(), mvdr=j.ber_mvdr.mean(), mvdr_max=j.ber_mvdr.max()))
s2=pd.DataFrame(rows); print("S2 J/S sweep (kTB noise):"); print(s2.round(2).to_string(index=False)); s2.to_csv('results/p3_diagnostics/s2_js.csv',index=False)
# S3: spoofer power advantage sweep at kTB noise
rows=[]
for pa in [-6,-3,-1,0,1,3,6,9,12]:
    d0=np.linalg.norm([1e4,1e4,5.0]); ps = S*10**(pa/10)*4*np.pi*d0**2
    s_ = mc(noise_w=NW, use_spoof=True, spoof_pwr=ps)
    rows.append(dict(pa_db=pa, rx1=s_.ber_rx1.mean(), dual=s_.ber_dual.mean(), das=s_.ber_das.mean(), mvdr=s_.ber_mvdr.mean(), mvdr_max=s_.ber_mvdr.max()))
s3=pd.DataFrame(rows); print("S3 spoofer power advantage sweep (kTB noise):"); print(s3.round(2).to_string(index=False)); s3.to_csv('results/p3_diagnostics/s3_pa.csv',index=False)
# S4: angular separation with noise: fixed interferers, sweep sat finely 25..65
fine=np.linspace(25,65,161)
sp=mc(noise_w=NW, use_spoof=True, angles=fine); sp['dcone']=sp.sat_cone-sp.spoof_cone
jc=np.rad2deg(np.arccos(1e4/np.linalg.norm([1e4,-1e4,5.0])))
jm=mc(noise_w=NW, use_jam=True, angles=fine, jam_moves=False); jm['dcone']=jm.sat_cone-jc
gs=sp.groupby('dcone').ber_mvdr.mean().reset_index(); gj=jm.groupby('dcone').ber_mvdr.mean().reset_index()
gs.to_csv('results/p3_diagnostics/s4_sep_spoof.csv',index=False); gj.to_csv('results/p3_diagnostics/s4_sep_jam.csv',index=False)
for name,g in [('spoof',gs),('jam',gj)]:
    bad=g[g.ber_mvdr>1.0]
    print(f"S4 {name}: MVDR BER>1% for dcone in [{bad.dcone.min():.2f}, {bad.dcone.max():.2f}] deg ; BER>0 range [{g[g.ber_mvdr>0].dcone.min():.2f},{g[g.ber_mvdr>0].dcone.max():.2f}] ; peak {g.ber_mvdr.max():.1f}%")
    for d in [0,1,2,3,5,8,12]:
        r=g.iloc[(g.dcone.abs()-d).abs().argsort()[:2]]; print(f"   |dcone|~{d}: BER {r.ber_mvdr.mean():.2f}%")
# Does the team's actual pass (moving jammer) cross the jammer cone? find min |dcone| along the 100-step pass
jp=np.array([1e4,-1e4,5.0]); md=[]
for i,a in enumerate(np.linspace(10,170,100)):
    md.append((a, a-np.rad2deg(np.arccos(jp[0]/np.linalg.norm(jp))))); jp[0]-=25; jp[1]+=70.11
md=np.array(md); k=np.abs(md[:,1]).argmin(); print("team pass: closest sat/jammer cone gap %.2f deg at elevation %.1f"%(md[k,1],md[k,0]))
# Overall team-scenario with kTB noise
s_=mc(noise_w=NW,use_spoof=True); j=mc(noise_w=NW,use_jam=True); b=mc(noise_w=NW,use_spoof=True,use_jam=True); c=mc(noise_w=NW)
for nm,d in [('clean',c),('spoof',s_),('jam',j),('both',b)]:
    print(f"kTB team scenario {nm}: rx1 {d.ber_rx1.mean():.2f} dualNoBF {d.ber_dual.mean():.2f} DAS {d.ber_das.mean():.2f} MVDR {d.ber_mvdr.mean():.2f} (max {d.ber_mvdr.max():.2f})")

# ======================================================================
# A: noise-free ablation (same model and seed as net_sec_bench2.py); feeds Fig. fig16_ablation
# ======================================================================
ablation = []
for nm,kw in [('spoof',dict(use_spoof=True)),('jam',dict(use_jam=True)),('both',dict(use_spoof=True,use_jam=True))]:
    d=run(**kw)
    ablation.append(dict(scenario=nm, rx1=d.ber_rx1.mean(), dual=d.ber_dual.mean(), das=d.ber_das.mean(), mvdr=d.ber_mvdr.mean()))
    print(f"noise-free {nm}: rx1 {d.ber_rx1.mean():.2f} dual {d.ber_dual.mean():.2f} DAS {d.ber_das.mean():.2f} MVDR {d.ber_mvdr.mean():.2f} max {d.ber_mvdr.max():.2f}  AoAerr mean {(d.aoa_meas-d.aoa_true).abs().mean():.1f}")
# AoA check blind spot: raw AoA error vs cone separation (noise-free, spoofer)
fine=np.linspace(25,65,161); sp=run(use_spoof=True, angles=fine); sp['dcone']=sp.sat_cone-sp.spoof_cone; sp['aerr']=(sp.aoa_meas-sp.aoa_true).abs()
for d in [0,1,2,5,10,15,20]:
    r=sp.iloc[(sp.dcone.abs()-d).abs().argsort()[:2]]; print(f" spoof |dcone|~{d}: raw AoA error {r.aerr.mean():.2f} deg, MVDR BER {r.ber_mvdr.mean():.2f}")
d=run(use_spoof=True); print(" team pass spoof AoA err at el 45.6:", d.loc[(d.angle-45.56).abs().idxmin(),['angle','aoa_meas','aoa_true']].round(2).to_dict())
ablation = pd.DataFrame(ablation); ablation.to_csv('results/p3_diagnostics/ablation.csv', index=False)

# ======================================================================
# Figures
# ======================================================================
C = {'1 antenna':'#86b6ef','2 antennas, no combining':'#3987e5','Delay-and-sum (array gain only)':'#1c5cab','MVDR null-steering':'#0d366b'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size':14,'axes.edgecolor':INK2,'axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.8,
                     'axes.axisbelow':True,'figure.facecolor':'white','axes.facecolor':'white','legend.frameon':False})
# ---------- Fig 1: ablation (team model, noise-free, same seed as net_sec_bench2.py)
labels = {'spoof':'Spoofed', 'jam':'Jammed', 'both':'Spoofed + jammed\n(at the same time)'}
vals = {labels[r.scenario]: [round(r.rx1,2), round(r.dual,2), round(r.das,2), round(r.mvdr,2)] for r in ablation.itertuples()}
fig, ax = plt.subplots(figsize=(11,4.8)); ax.grid(axis='x', visible=False)
w=0.2; x=np.arange(3)
for i,(m,col) in enumerate(C.items()):
    v=[vals[g][i] for g in vals]
    b=ax.bar(x+(i-1.5)*w, v, w-0.02, color=col, label=m, edgecolor='white', linewidth=2)
    for xi,vi in zip(x+(i-1.5)*w, v):
        ax.text(xi, vi+1, f"{vi:.1f}", ha='center', va='bottom', fontsize=12, color=INK)
ax.set_xticks(x, list(vals)); ax.set_ylabel('Mean bit error rate (%)'); ax.set_ylim(0,52)
ax.legend(ncol=4, loc='lower left', fontsize=11.5, bbox_to_anchor=(0,1.0), handlelength=1.2, columnspacing=1.2)
ax.text(1.0,-0.24,'Team testbed signal model (net_sec_bench2.py; no receiver noise, seed 444), 100 satellite positions per bar',
        transform=ax.transAxes, ha='right', fontsize=11, color=INK2)
fig.tight_layout(); fig.savefig('figures/p3_diagnostics/fig16_ablation.png', dpi=200); plt.close(fig)

# ---------- Fig 2: sensitivity with thermal noise
s2=pd.read_csv('results/p3_diagnostics/s2_js.csv'); s3=pd.read_csv('results/p3_diagnostics/s3_pa.csv')
fig, axs = plt.subplots(1,2, figsize=(11,4.6), sharey=True)
for ax,df,xc,xl,ttl in [(axs[0],s2,'js_db','Jammer-to-signal ratio J/S (dB)','Jammer power sweep'),
                        (axs[1],s3,'pa_db','Spoofer power advantage over satellite (dB)','Spoofer power sweep')]:
    for col,key,lab in [('#86b6ef','rx1','1 antenna'),('#1c5cab','das','Delay-and-sum'),('#0d366b','mvdr','MVDR')]:
        ax.plot(df[xc], df[key], color=col, lw=2, marker='o', ms=8, mec='white', mew=2, label=lab)
    ax.set_xlabel(xl); ax.set_title(ttl, fontsize=14, loc='left', color=INK)
axs[0].set_ylabel('Mean bit error rate (%)'); axs[0].set_ylim(-2,55)
axs[0].axvline(30.1, color=INK2, lw=1, ls=':'); axs[0].text(31, 22, 'team scenario\n30–35 dB', fontsize=11, color=INK2, va='top')
axs[1].axvline(1.16, color=INK2, lw=1, ls=':'); axs[1].text(1.6, 40, 'team scenario\n+1.2 dB', fontsize=11, color=INK2, va='top')
axs[1].legend(loc='upper left', fontsize=12)
fig.text(0.99,0.01,'Thermal noise added (kTB, 290 K, 1 MHz → +3.9 dB SNR per sample); each point = 5 seeds × 100 positions',ha='right',fontsize=11,color=INK2)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig('figures/p3_diagnostics/fig16_sensitivity.png', dpi=200); plt.close(fig)

# ---------- Fig 3: blind zone vs angular separation
gs=pd.read_csv('results/p3_diagnostics/s4_sep_spoof.csv'); gj=pd.read_csv('results/p3_diagnostics/s4_sep_jam.csv')
fig, axs = plt.subplots(1,2, figsize=(11,4.6), sharey=True)
for ax,g,ttl,peak_note in [(axs[0],gs,'Spoofer (+1.2 dB over satellite)','27.7% = spoofer\'s message decoded'),
                           (axs[1],gj,'Jammer (J/S 30 dB)','~50% = coin flip')]:
    bad=g[g.ber_mvdr>1.0]; lo,hi=bad.dcone.min(),bad.dcone.max()
    ax.axvspan(lo,hi,color='#f0efec',zorder=0); ax.text(lo-0.6, 30, f'blind zone\n{lo:.0f}° to +{hi:.0f}°', ha='right', fontsize=12, color=INK2, va='top')
    ax.plot(g.dcone, g.ber_mvdr, color='#0d366b', lw=2)
    ax.set_title(ttl, fontsize=14, loc='left', color=INK); ax.set_xlabel('Satellite − interferer angle from baseline (°)')
    ax.set_xlim(-20,20)
axs[0].set_ylabel('MVDR bit error rate (%)'); axs[0].set_ylim(-1,50)
fig.text(0.99,0.01,'MVDR output with thermal noise (kTB); interferer fixed, satellite swept 25–65°; 5 seeds per point',ha='right',fontsize=11,color=INK2)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig('figures/p3_diagnostics/fig17_blindzone.png', dpi=200); plt.close(fig)
print('ok')

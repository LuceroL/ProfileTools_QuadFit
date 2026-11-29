import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
import re

st.set_page_config(page_title="Profilometer Quadratic Fit Tool", layout="wide")
st.title("Profilometer Profile Alignment, Averaging & Quadratic Fit Tool")
st.markdown("Upload profiles, adjust and trim each profile, optionally remove spikes, align and average, then fit a quadratic curve to the final average to emphasize the overall material-removal trend.")

# Manual refresh: rerun the Streamlit script without reloading the browser page.
refresh_col, reset_col = st.columns([1, 1])
with refresh_col:
    if st.button("🔄 Refresh / Recalculate", use_container_width=True, help="Re-run the app using the current uploaded profiles and settings."):
        st.rerun()
with reset_col:
    if st.button("🗑️ Clear Loaded Profiles", use_container_width=True, help="Remove loaded profiles and start with a fresh upload."):
        st.session_state.profiles = {}
        st.rerun()

# ---------------------------- LOAD ----------------------------
def load_profile(uploaded_file):
    raw_bytes = uploaded_file.getvalue()
    text = None
    for encoding in ["utf-8", "utf-8-sig", "latin1", "cp1252"]:
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            pass
    if text is None:
        raise ValueError("Could not decode file.")
    lines = text.splitlines()
    header_index = distance_col = height_col = None
    for i, line in enumerate(lines):
        lower = line.lower()
        if "lateral" in lower and "total profile" in lower:
            header_index = i
            for j, part in enumerate(line.split(',')):
                p = part.strip().lower()
                if distance_col is None and ("lateral" in p or "distance" in p or p == "x"):
                    distance_col = j
                if height_col is None and ("total profile" in p or "height" in p or "profile" in p):
                    height_col = j
            break
    if header_index is None:
        data_index = None
        for i, line in enumerate(lines):
            if line.strip().lower() == "data":
                data_index = i
                break
        if data_index is not None:
            for i in range(data_index + 1, len(lines)):
                lower = lines[i].lower()
                if "lateral" in lower or "distance" in lower:
                    header_index = i
                    for j, part in enumerate(lines[i].split(',')):
                        p = part.strip().lower()
                        if distance_col is None and ("lateral" in p or "distance" in p or p == "x"):
                            distance_col = j
                        if height_col is None and ("total profile" in p or "height" in p or "profile" in p):
                            height_col = j
                    break
    if header_index is None:
        for i, line in enumerate(lines):
            parts = line.split(',')
            if len(parts) >= 2:
                try:
                    float(parts[0].strip()); float(parts[1].strip())
                    header_index = i - 1
                    distance_col, height_col = 0, 1
                    break
                except ValueError:
                    continue
    if header_index is None:
        raise ValueError("Could not find profile data in this file.")
    if distance_col is None: distance_col = 0
    if height_col is None: height_col = 1
    xs, ys = [], []
    for line in lines[header_index + 1:]:
        if not line.strip(): continue
        parts = line.split(',')
        if len(parts) <= max(distance_col, height_col): continue
        try:
            x, y = float(parts[distance_col].strip()), float(parts[height_col].strip())
            if np.isfinite(x) and np.isfinite(y):
                xs.append(x); ys.append(y)
        except (ValueError, TypeError):
            continue
    if len(xs) < 2: raise ValueError("Could not find enough numeric profile data.")
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    order = np.argsort(x); x, y = x[order], y[order]
    ux, ui = np.unique(x, return_index=True)
    return ux, y[ui]

# ------------------------- SPIKE REMOVAL ----------------------
def remove_spikes(height, window=11, threshold=5.0, mode="High spikes only"):
    y = np.asarray(height, float).copy(); n = len(y)
    if n < 5: return y, np.zeros(n, dtype=bool)
    window = max(3, int(window) + (int(window) % 2 == 0))
    if window >= n: window = n if n % 2 else n - 1
    if window < 3: return y, np.zeros(n, dtype=bool)
    med = median_filter(y, size=window, mode="reflect")
    residual = y - med
    med_res = np.median(residual)
    mad = np.median(np.abs(residual - med_res))
    sigma = 1.4826 * mad
    if sigma <= 0 or not np.isfinite(sigma): return y, np.zeros(n, dtype=bool)
    if mode == "High spikes only": mask = residual > threshold * sigma
    elif mode == "Low spikes only": mask = residual < -threshold * sigma
    elif mode == "High + low spikes": mask = np.abs(residual) > threshold * sigma
    else: mask = np.zeros(n, dtype=bool)
    corrected = y.copy(); corrected[mask] = med[mask]
    return corrected, mask

# ---------------------------- METRICS -------------------------
def calculate_metrics(y):
    if len(y) == 0: return {"Ra": np.nan, "Rq": np.nan, "Rt": np.nan}
    centered = y - np.mean(y)
    return {"Ra": np.mean(np.abs(centered)), "Rq": np.sqrt(np.mean(centered**2)), "Rt": np.max(y)-np.min(y)}

# ------------------------- INTERPOLATION ----------------------
def interpolate_profiles(profiles):
    if not profiles: return None
    common_min = max(np.min(p["x"]) for p in profiles)
    common_max = min(np.max(p["x"]) for p in profiles)
    if common_min >= common_max: raise ValueError("The profiles do not have a common X-overlap.")
    spacings = []
    for p in profiles:
        dx = np.diff(p["x"]); dx = dx[np.isfinite(dx) & (dx > 0)]
        if len(dx): spacings.append(np.median(dx))
    if not spacings: raise ValueError("Could not determine X spacing.")
    dx = np.median(spacings)
    n = int(np.floor((common_max-common_min)/dx))+1
    common_x = common_min + np.arange(n)*dx
    return common_x, np.asarray([np.interp(common_x, p["x"], p["y"]) for p in profiles])

# ------------------------- SESSION STATE -----------------------
if "profiles" not in st.session_state: st.session_state.profiles = {}
st.header("1. Upload Profiles")
files = st.file_uploader("Upload profilometer CSV files", type=["csv", "txt"], accept_multiple_files=True)
if files:
    for f in files:
        if f.name not in st.session_state.profiles:
            try:
                x, y = load_profile(f)
                st.session_state.profiles[f.name] = {"original_x": x, "original_y": y}
            except Exception as e: st.error(f"Could not load {f.name}: {e}")
profiles = st.session_state.profiles
if not profiles:
    st.info("Upload one or more profilometer CSV files to begin."); st.stop()

st.subheader("Loaded Profiles")
st.dataframe(pd.DataFrame([{"File": n, "Points": len(p["original_x"]), "X Min": p["original_x"].min(), "X Max": p["original_x"].max(), "Height Min": p["original_y"].min(), "Height Max": p["original_y"].max()} for n,p in profiles.items()]), use_container_width=True)

# -------------------- INDIVIDUAL ADJUSTMENTS ------------------
st.header("2. Individual Profile Adjustments")
st.caption("Adjustments are applied before averaging. Left/right trimming excludes points from the averaging calculation.")
processed, spike_rows = [], []
for idx, (name, p) in enumerate(profiles.items()):
    with st.expander(name, expanded=True):
        x0, y0 = p["original_x"], p["original_y"]
        c1,c2 = st.columns(2)
        with c1: x_shift = st.number_input("X shift (µm)", value=0.0, step=0.1, format="%.4f", key=f"xs_{idx}_{name}")
        with c2: y_shift = st.number_input("Y shift (Å)", value=0.0, step=1.0, format="%.4f", key=f"ys_{idx}_{name}")
        c1,c2 = st.columns(2)
        with c1: left_trim = st.number_input("Remove from LEFT edge (µm)", min_value=0.0, value=0.0, step=1.0, format="%.3f", key=f"lt_{idx}_{name}")
        with c2: right_trim = st.number_input("Remove from RIGHT edge (µm)", min_value=0.0, value=0.0, step=1.0, format="%.3f", key=f"rt_{idx}_{name}")
        st.markdown("#### Spike Removal")
        mode = st.selectbox("Spike removal mode", ["Off", "High spikes only", "Low spikes only", "High + low spikes"], index=1, key=f"sm_{idx}_{name}")
        c1,c2 = st.columns(2)
        with c1: window = st.number_input("Local median window", min_value=3, max_value=101, value=11, step=2, key=f"sw_{idx}_{name}")
        with c2: threshold = st.number_input("Spike threshold", min_value=1.0, max_value=20.0, value=5.0, step=0.5, key=f"sth_{idx}_{name}")
        xa, ya = x0+x_shift, y0+y_shift
        if mode == "Off": yc, sm = ya.copy(), np.zeros(len(ya), bool)
        else: yc, sm = remove_spikes(ya, window, threshold, mode)
        keep = (xa >= xa.min()+left_trim) & (xa <= xa.max()-right_trim)
        xf, yf, sf = xa[keep], yc[keep], sm[keep]
        if len(xf) < 2:
            st.warning("This profile has fewer than two points after trimming and will not be included.")
        else: processed.append({"name":name,"x":xf,"y":yf,"spike_mask":sf})
        spike_rows.append({"File":name,"Points Before":len(x0),"Points After Edge Trim":len(xf),"Spikes Removed":int(sf.sum()),"Left Trim (µm)":left_trim,"Right Trim (µm)":right_trim,"X Shift (µm)":x_shift,"Y Shift (Å)":y_shift,"Spike Mode":mode,"Spike Window":window,"Spike Threshold":threshold})
        fig, ax = plt.subplots(figsize=(10,4)); ax.plot(xf,yf,lw=1,label="Adjusted profile")
        if sf.any(): ax.scatter(xf[sf],yf[sf],s=14,label="Spike-corrected points")
        ax.set(xlabel="Distance (µm)",ylabel="Height (Å)",title=f"{name} — Adjusted Profile"); ax.grid(alpha=.25); ax.legend(); st.pyplot(fig, clear_figure=True)
        st.write(f"**Points retained:** {len(xf):,} | **Spikes corrected:** {int(sf.sum()):,}")
if not processed: st.error("No profiles remain after individual trimming."); st.stop()
st.header("3. Spike Removal Summary")
spike_df = pd.DataFrame(spike_rows); st.dataframe(spike_df, use_container_width=True)

# ----------------------- ALIGN & AVERAGE ----------------------
st.header("4. Alignment & Averaging")
try: common_x, interp = interpolate_profiles(processed)
except Exception as e: st.error(str(e)); st.stop()
fig, ax = plt.subplots(figsize=(11,5))
for i,p in enumerate(processed): ax.plot(common_x,interp[i],lw=.8,alpha=.6,label=p["name"])
ax.set(xlabel="Distance (µm)",ylabel="Height (Å)",title="Aligned Profiles"); ax.grid(alpha=.25)
if len(processed)<=10: ax.legend()
st.pyplot(fig,clear_figure=True)
avg = np.mean(interp,axis=0); std = np.std(interp,axis=0)
fig,ax=plt.subplots(figsize=(11,5)); ax.plot(common_x,avg,lw=1.5,label="Raw average"); ax.fill_between(common_x,avg-std,avg+std,alpha=.22,label="±1 SD")
ax.set(xlabel="Distance (µm)",ylabel="Height (Å)",title="Full Average Profile"); ax.grid(alpha=.25); ax.legend(); st.pyplot(fig,clear_figure=True)

# ----------------------- FINAL ADJUSTMENTS --------------------
st.header("5. Final Average Adjustments & Fit")
label = st.text_input("Final output label",value="Y1").strip()
safe_label = re.sub(r"[^\w\-]+","_",label).strip("_") or "Profile"
c1,c2=st.columns(2)
with c1: final_left = st.number_input("Final LEFT truncation (µm)",min_value=0.0,value=0.0,step=1.0,format="%.3f",key="final_left")
with c2: final_right = st.number_input("Final RIGHT truncation (µm)",min_value=0.0,value=0.0,step=1.0,format="%.3f",key="final_right")
final_mask=(common_x>=common_x.min()+final_left)&(common_x<=common_x.max()-final_right)
fx, fy, fs = common_x[final_mask], avg[final_mask], std[final_mask]
if len(fx)<3: st.error("Final truncation leaves fewer than three points. Reduce truncation."); st.stop()

st.markdown("#### Quadratic fit settings")
st.caption("Fit a standard quadratic best-fit curve to the selected portion of the averaged profile. This does not apply additional smoothing or robust outlier weighting.")
c1,c2=st.columns(2)
with c1: fit_left = st.number_input("Exclude from LEFT of fit range (µm)",min_value=0.0,value=0.0,step=0.5,format="%.3f",key="fit_left")
with c2: fit_right = st.number_input("Exclude from RIGHT of fit range (µm)",min_value=0.0,value=0.0,step=0.5,format="%.3f",key="fit_right")
show_raw=st.checkbox("Overlay raw average (faint)",value=False)
show_sd=st.checkbox("Show raw average ±1 SD",value=False)
show_fit=st.checkbox("Show quadratic fit",value=True)
fit_mask=(fx>=fx.min()+fit_left)&(fx<=fx.max()-fit_right)
fit_x,fit_y=fx[fit_mask],fy[fit_mask]
if len(fit_x)<3: st.error("Fit range must contain at least three points. Reduce fit-range exclusions."); st.stop()
x_center=float(np.mean(fit_x)); x_scale=float(np.ptp(fit_x)/2) or 1.0
z=(fit_x-x_center)/x_scale
coef_z=np.polyfit(z,fit_y,2)
pred_fit_range=np.polyval(coef_z,z)
az,bz,cz=coef_z
coefficients=(az/(x_scale**2),bz/x_scale-2*az*x_center/(x_scale**2),az*(x_center**2)/(x_scale**2)-bz*x_center/x_scale+cz)
ss_res=np.sum((fit_y-pred_fit_range)**2); ss_tot=np.sum((fit_y-np.mean(fit_y))**2)
r_squared=1-ss_res/ss_tot if ss_tot>0 else np.nan
a,b,c=coefficients
fit_on_final=np.polyval(coef_z,(fx-x_center)/x_scale)
# Use a prominent, clean fitted curve; raw points are an optional background layer.
st.subheader(f"{safe_label} — Best-Fit Material-Removal Trend")
fig,ax=plt.subplots(figsize=(11,5))
if show_raw: ax.plot(fx,fy,lw=.7,alpha=.22,label="Raw final average")
if show_sd: ax.fill_between(fx,fy-fs,fy+fs,alpha=.12,label="Raw average ±1 SD")
if show_fit: ax.plot(fx,fit_on_final,lw=3.0,label="Quadratic best fit")
if fit_left>0 or fit_right>0: ax.axvspan(fit_x.min(),fit_x.max(),alpha=.05,label="Fit interval")
ax.set(xlabel="Distance (µm)",ylabel="Height (Å)",title=f"{safe_label} — Quadratic Best-Fit Trend"); ax.grid(alpha=.2); ax.legend(); st.pyplot(fig,clear_figure=True)
st.caption(f"Final profile range: {fx.min():.3f}–{fx.max():.3f} µm | {len(fx):,} points | Fit range: {fit_x.min():.3f}–{fit_x.max():.3f} µm | R² = {r_squared:.6f}")

# -------------------------- METRICS ---------------------------
st.header("6. Profile Metrics")
raw_metrics=calculate_metrics(fy); fit_metrics=calculate_metrics(fit_on_final)
metric_table=pd.DataFrame([{"Profile":"Raw final average",**raw_metrics},{"Profile":"Quadratic fit",**fit_metrics}])
st.dataframe(metric_table,use_container_width=True)
cols=st.columns(3)
for col,key in zip(cols,["Ra","Rq","Rt"]):
    with col: st.metric(f"{key} — fitted",f"{fit_metrics[key]:.4f} Å",delta=f"Raw: {raw_metrics[key]:.4f} Å",delta_color="off")

# --------------------------- EXPORTS --------------------------
st.header("7. Export Results")
final_df=pd.DataFrame({"Distance_um":fx,"RawAverageHeight_A":fy,"StdDev_A":fs,"QuadraticFitHeight_A":fit_on_final,"FitResidual_A":fy-fit_on_final})
full_df=pd.DataFrame({"Distance_um":common_x,"RawAverageHeight_A":avg,"StdDev_A":std})
aligned_data={"Distance_um":common_x}
for i,p in enumerate(processed): aligned_data[p["name"]]=interp[i]
aligned_df=pd.DataFrame(aligned_data)
corrected_df=pd.concat([pd.DataFrame({"File":p["name"],"Distance_um":p["x"],"CorrectedHeight_A":p["y"],"SpikeCorrected":p["spike_mask"]}) for p in processed],ignore_index=True)
coeff_df=pd.DataFrame([{"Label":safe_label,"Polynomial":"Quadratic","a":a,"b":b,"c":c,"R_squared":r_squared,"Fit_Start_um":fit_x.min(),"Fit_End_um":fit_x.max(),"Final_Start_um":fx.min(),"Final_End_um":fx.max(),"Fit_Left_Exclusion_um":fit_left,"Fit_Right_Exclusion_um":fit_right}])
metrics_export=pd.DataFrame([{"Label":safe_label,"Profile":"Raw final average",**raw_metrics,"Points":len(fx),"X_Start_um":fx.min(),"X_End_um":fx.max()},{"Label":safe_label,"Profile":"Quadratic fit",**fit_metrics,"Points":len(fx),"X_Start_um":fx.min(),"X_End_um":fx.max()}])
spike_csv=spike_df.to_csv(index=False).encode(); final_csv=final_df.to_csv(index=False).encode(); full_csv=full_df.to_csv(index=False).encode(); aligned_csv=aligned_df.to_csv(index=False).encode(); corrected_csv=corrected_df.to_csv(index=False).encode(); coeff_csv=coeff_df.to_csv(index=False).encode(); metrics_csv=metrics_export.to_csv(index=False).encode()
# PNG export graph
png_buf=None
fig,ax=plt.subplots(figsize=(11,5))
ax.plot(fx,fy,lw=.7,alpha=.22,label="Raw final average")
ax.plot(fx,fit_on_final,lw=3.0,label="Quadratic best fit")
ax.set(xlabel="Distance (µm)",ylabel="Height (Å)",title=f"{safe_label} — Quadratic Best-Fit Trend"); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
import io
png_buf=io.BytesIO(); fig.savefig(png_buf,dpi=300,bbox_inches="tight"); plt.close(fig); png_buf.seek(0)

st.subheader("Downloads")
buttons=[("Final Average + Fit CSV",final_csv,f"{safe_label}_Final_Average_and_Quadratic_Fit.csv","text/csv"),("Full Average CSV",full_csv,f"{safe_label}_Full_Average.csv","text/csv"),("Aligned Profiles CSV",aligned_csv,f"{safe_label}_Aligned_Profiles.csv","text/csv"),("Corrected Individual Profiles CSV",corrected_csv,f"{safe_label}_Corrected_Individual_Profiles.csv","text/csv"),("Fit Coefficients CSV",coeff_csv,f"{safe_label}_Quadratic_Fit_Coefficients.csv","text/csv"),("Profile Metrics CSV",metrics_csv,f"{safe_label}_Profile_Metrics.csv","text/csv"),("Spike Summary CSV",spike_csv,f"{safe_label}_Spike_Removal_Summary.csv","text/csv"),("Final Fit Plot PNG",png_buf.getvalue(),f"{safe_label}_Quadratic_Fit.png","image/png")]
for start in range(0,len(buttons),2):
    cc=st.columns(2)
    for col,item in zip(cc,buttons[start:start+2]):
        with col: st.download_button(item[0],data=item[1],file_name=item[2],mime=item[3],use_container_width=True)
st.subheader("Export Naming Preview")
st.dataframe(pd.DataFrame({"Output":[b[0] for b in buttons],"Filename":[b[2] for b in buttons]}),hide_index=True,use_container_width=True)

with st.expander("How the quadratic fit works / cautions"):
    st.markdown("""
- The fit is a least-squares quadratic: **y = ax² + bx + c**.
- The fit-range exclusions determine which average-profile points are used to calculate the coefficients.
- The fitted curve is then evaluated over the final-truncated profile range for visualization and export.
- Raw average values remain in the exports so the fit can be assessed against the measurements.
- **R²** describes how well the quadratic represents the selected fit interval; a high R² does not necessarily mean a quadratic is physically appropriate.
- Ra, Rq, and Rt are calculated for both the raw average and fitted curve. The fitted metrics describe the smoothed trend, while raw metrics retain the measurement variability.
""")
st.success(f"Ready — final output label: {safe_label}")

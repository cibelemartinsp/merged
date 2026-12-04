# %% [markdown]
# # Analyze Temporal Dynamics

# %%
import sys, os, tempfile
# merged/ root (parent of plots/): physion and general_tools are taken from there
try:
    merged_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError: # interactive window
    merged_root = os.path.join(os.path.expanduser('~'), 'code', 'merged')
sys.path.insert(0, os.path.join(merged_root, 'physion', 'src'))
sys.path.insert(0, merged_root)

import numpy as np
from scipy import stats

from general_tools.cell_type_color_codes import get_color
from general_tools.group_comparisons import pairs_to_compare, compare_two, is_paired # which pairs of groups are compared in the statistics

import physion.utils.plot_tools as pt
pt.set_style('dark')

summary_folder = os.path.expanduser('~/CURATED/Cibele/summary')




# %%
################################################################
###### Temporal dynamics multiple comparations #################
################## With statistics #############################
################################################################
# YOU NEED TO CHANGE THE LABLS TO MATCH YOUR DATASETS (colors come from general_tools/cell_type_color_codes.py)

import numpy as np
import os
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import physion.utils.plot_tools as pt

def compute_multi_group_stats_and_plot(
        keys,
        path,
        colors,
        group_labels=None,
        zoom_window=(0, 0.3),
        late_window=(0.8, 2.0),
        baseline_window=(-1, 0),
        peak_window=(0, 1),
        delay_window=(-0.01, 0.3),
        norm="min-max",
        figsize=(9, 4.5),
        tick_fontsize=13,
        label_fontsize=14,
        legend_fontsize=13,
        savepath=None):

    if group_labels is None:
        group_labels = [f"Group {i+1}" for i in range(len(keys))]

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(1, 2, width_ratios=[2.2, 1], wspace=0.25)
    
    ax_main = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[0, 1])

    all_late_values = []
    all_delay_values = []
    all_Ns = [] # (label, N animals, N sessions, n cells used, n cells total, color) of each group
    kept = [] # index in keys of each group with values (groups without summary are skipped)
    all_sessions = [] # session ids of each kept group, to pair the sessions of a group at two contrasts

    # ====================================================
    # DATA PROCESSING & METRIC EXTRACTION
    # ====================================================
    for i, key in enumerate(keys):
        # 'Deconvolved_dFoF_Tunings_<group>_contrast-X' summaries keep only one response per angle (no time course):
        # the traces come from 'Deconvolved_<group>_contrast-X' (same deconvolution: Tau=0.8 on dFoF, same sessions
        # and ROIs), and the significant ROIs from the Tunings summary
        tunings = None
        if key.startswith('Deconvolved_dFoF_Tunings_'):
            tunings = np.load(os.path.join(path, f"{key}.npy"), allow_pickle=True)
            key = key.replace('Deconvolved_dFoF_Tunings_', 'Deconvolved_')
        filepath = os.path.join(path, f"{key}.npy")
        if not os.path.exists(filepath):
            print(f"[warning] file not found: {filepath}")
            if tunings is not None:
                print("          the Deconvolved_dFoF_Tunings summary has no time course (one value per angle),"
                      " the traces need this file: run create_summaries/Temporal-Dynamics.py to (re)build it")
            continue

        Responses = np.load(filepath, allow_pickle=True)
        if len(Responses) == 0:
            continue
        if tunings is not None:
            assert [T['nROIs_final'] for T in tunings] == [R['nROIs_final'] for R in Responses], \
                f"sessions of {key} and its Tunings summary do not match"

        # time window common to all sessions (e.g. Taddy's 2023-02 sessions: -1.5 to 3.5 s, the others: -2 to 4 s)
        t_start, t_end = max(R['t'][0] for R in Responses), min(R['t'][-1] for R in Responses)
        t_masks = [(R['t'] >= t_start - 1e-6) & (R['t'] <= t_end + 1e-6) for R in Responses]
        t = Responses[0]['t'][t_masks[0]]

        # Gather significant ROIs per response
        Deconvolved_list = []
        for s, R in enumerate(Responses):
            if tunings is not None:
                sig = np.asarray(tunings[s]['significant_ROIs'], dtype=bool)
            else:
                sig = R.get('significant', np.ones(R["Deconvolved"].shape[0], dtype=bool))
            d = R["Deconvolved"][sig] if sig.sum() > 0 else R["Deconvolved"]
            d = d[:, t_masks[s]]
            Deconvolved_list.append(d)
        all_Ns.append((group_labels[i],
                       len(set(R['subject'] for R in Responses)),
                       len(Responses),
                       sum(len(d) for d in Deconvolved_list),
                       sum(R['Deconvolved'].shape[0] for R in Responses),
                       colors[i]))
        
        Deconvolved_sessions = [np.mean(d, axis=0) for d in Deconvolved_list if len(d) > 0]
        # session ids: the datafile (from the Tunings summary), else animal + rank of the session for that animal
        # (the Deconvolved_ summaries do not keep the datafile; their sessions are in the same order at all contrasts)
        subjects = [R['subject'] for R in Responses]
        session_ids = [tunings[s]['datafile'] if tunings is not None else '%s#%i' % (subjects[s], subjects[:s].count(subjects[s]))
                       for s in range(len(Responses))]
        all_sessions.append([sid for sid, d in zip(session_ids, Deconvolved_list) if len(d) > 0])
        Deconvolved_mat = np.vstack(Deconvolved_sessions)

        # Baseline subtraction & peak normalization per session trace
        bmask = (t >= baseline_window[0]) & (t < baseline_window[1])
        pmask = (t >= peak_window[0]) & (t <= peak_window[1])

        processed_traces = []
        for d in Deconvolved_sessions:
            d_base = d - d[bmask].mean()
            p_max = d_base[pmask].max()
            d_norm = d_base / p_max if p_max != 0 else d_base
            processed_traces.append(d_norm)
        processed_traces = np.array(processed_traces)

        # 1. Late-Window Mean Response per session/ROI
        l_mask = (t > late_window[0]) & (t < late_window[1])
        late_vals = np.array([np.mean(d[l_mask]) for d in processed_traces])
        all_late_values.append(late_vals)
        kept.append(i)

        # 2. Delay to Peak per session/ROI
        d_mask = (t > delay_window[0]) & (t < delay_window[1])
        delay_vals = []
        for d in processed_traces:
            peak_idx = np.argmax(d[d_mask])
            delay_vals.append(t[d_mask][peak_idx])
        all_delay_values.append(np.array(delay_vals))

        # Plot traces
        mean_trace = Deconvolved_mat.mean(axis=0)
        sem_trace = stats.sem(Deconvolved_mat, axis=0)
        if norm == "min-max":
            base = mean_trace[bmask].mean()
            mean_trace = mean_trace - base
            denom = mean_trace.max() if mean_trace.max() != 0 else 1
            mean_trace = mean_trace / denom
            sem_trace = sem_trace / denom

        pt.plot(t, mean_trace, sy=sem_trace, color=colors[i], ax=ax_main, ms=2)
        
        z_mask = (t >= zoom_window[0]) & (t <= zoom_window[1])
        pt.plot(t[z_mask], mean_trace[z_mask], sy=sem_trace[z_mask], color=colors[i], ax=ax_zoom, ms=2)

    # ====================================================
    # MULTI-GROUP STATISTICAL TESTING (Kruskal-Wallis & pairwise Mann-Whitney, paired Wilcoxon between contrasts)
    # ====================================================
    print("\n" + "="*50)
    print("DETAILED MULTI-GROUP STATISTICAL RESULTS")
    print("="*50)
    print("N's (cells: ROIs averaged / all ROIs of the sessions)")
    for label, n_animals, n_sessions, n_cells, n_total, _ in all_Ns:
        print(f"  {label}: N = {n_animals} animals, {n_sessions} sessions, n = {n_cells}/{n_total} cells")
    print("="*50)

    p_val_l, p_val_d = 1.0, 1.0

    # Late Window Stats
    if len(all_late_values) > 1:
        print(f"\n--- Late-Window Response ({late_window[0]}s - {late_window[1]}s) ---")
        for idx, lbl in enumerate([group_labels[k] for k in kept]):
            print(f"  {lbl} Mean ± SEM: {np.mean(all_late_values[idx]):.3f} ± {stats.sem(all_late_values[idx]):.3f}")
        
        if len(all_late_values) == 2 and is_paired(keys[kept[0]], keys[kept[1]]):
            # same group at two contrasts: paired sessions
            p_val_l, test = compare_two(all_late_values[0], all_late_values[1], keys[kept[0]], keys[kept[1]],
                                          all_sessions[0], all_sessions[1])
            print(f"  {test}: p-value: {p_val_l:.5f}")
        else:
            h_stat_l, p_val_l = stats.kruskal(*all_late_values)
            print(f"  Kruskal-Wallis H: {h_stat_l:.2f}, p-value: {p_val_l:.5f}")
        
        # Pairwise comparisons (Mann-Whitney U with Bonferroni correction) if more than 2 groups
        if len(all_late_values) > 2:
            print("  Pairwise tests (Bonferroni corrected):")
            # only the pairs that make sense (e.g. WT vs KO, SST WT vs PV WT, never SST KO vs PV KO), see pairs_to_compare
            pairs = pairs_to_compare([keys[k] for k in kept])
            n_comparisons = len(pairs)
            for i, j in pairs:
                # Mann-Whitney U between groups, Wilcoxon on paired sessions for a group at two contrasts
                p_pair, test = compare_two(all_late_values[i], all_late_values[j], keys[kept[i]], keys[kept[j]],
                                           all_sessions[i], all_sessions[j])
                p_corr = min(p_pair * n_comparisons, 1.0)
                print(f"    {group_labels[kept[i]]} vs {group_labels[kept[j]]}: {test}, p = {p_corr:.5f} (raw p = {p_pair:.5f})")

    # Delay to Peak Stats
    if len(all_delay_values) > 1:
        print(f"\n--- Delay to Peak Response ({delay_window[0]}s - {delay_window[1]}s) ---")
        for idx, lbl in enumerate([group_labels[k] for k in kept]):
            print(f"  {lbl} Mean ± SEM: {np.mean(all_delay_values[idx]):.3f} ± {stats.sem(all_delay_values[idx]):.3f}")
        
        if len(all_delay_values) == 2 and is_paired(keys[kept[0]], keys[kept[1]]):
            # same group at two contrasts: paired sessions
            p_val_d, test = compare_two(all_delay_values[0], all_delay_values[1], keys[kept[0]], keys[kept[1]],
                                          all_sessions[0], all_sessions[1])
            print(f"  {test}: p-value: {p_val_d:.5f}")
        else:
            h_stat_d, p_val_d = stats.kruskal(*all_delay_values)
            print(f"  Kruskal-Wallis H: {h_stat_d:.2f}, p-value: {p_val_d:.5f}")
        
        if len(all_delay_values) > 2:
            print("  Pairwise tests (Bonferroni corrected):")
            # only the pairs that make sense (e.g. WT vs KO, SST WT vs PV WT, never SST KO vs PV KO), see pairs_to_compare
            pairs = pairs_to_compare([keys[k] for k in kept])
            n_comparisons = len(pairs)
            for i, j in pairs:
                # Mann-Whitney U between groups, Wilcoxon on paired sessions for a group at two contrasts
                p_pair, test = compare_two(all_delay_values[i], all_delay_values[j], keys[kept[i]], keys[kept[j]],
                                           all_sessions[i], all_sessions[j])
                p_corr = min(p_pair * n_comparisons, 1.0)
                print(f"    {group_labels[kept[i]]} vs {group_labels[kept[j]]}: {test}, p = {p_corr:.5f} (raw p = {p_pair:.5f})")
            
    print("="*50 + "\n")

    # Helper function for stars
    def p_to_stars(p):
        if p < 0.001: return "***"
        elif p < 0.01: return "**"
        elif p < 0.05: return "*"
        else: return "ns"

    global_late_star = p_to_stars(p_val_l)
    global_delay_star = p_to_stars(p_val_d)

    # ====================================================
    # STYLING & DYNAMIC ANNOTATIONS ON PLOT
    # ====================================================
    ax_main.set_xlabel("time from stim. (s)", fontsize=label_fontsize, color="black")
    ax_main.set_ylabel("deconv. resp.\n(peak norm.)", fontsize=label_fontsize, color="black")
    ax_main.set_xlim(-0.6, 2.8)
    ax_main.set_ylim(-0.1, 1.25)
    # fewer ticks so that the numbers can be bigger
    ax_main.set_xticks([0, 1, 2])
    ax_main.set_yticks([0, 0.5, 1])

    # legend with the group labels (one line per plotted group, in the group color)
    handles = [plt.Line2D([], [], color=colors[i], lw=3) for i in range(len(keys))]
    ax_main.legend(handles, group_labels[:len(keys)], loc='upper right', frameon=False,
                   fontsize=legend_fontsize, labelcolor='black', handlelength=1.2)

    # N's of each group above the graph, in the group color (first group on top)
    for k, (label, n_animals, n_sessions, n_cells, n_total, color) in enumerate(reversed(all_Ns)):
        ax_main.annotate(f"{label}: N = {n_animals} animals, {n_sessions} sessions, n = {n_cells}/{n_total} cells",
                         (0, 1.03), xycoords='axes fraction', xytext=(0, 1.3*(legend_fontsize-2)*k),
                         textcoords='offset points', va='bottom', fontsize=legend_fontsize-2, color=color)
    
    # Highlight late window & add global significance label
    ax_main.axvspan(late_window[0], late_window[1], color='gray', alpha=0.1)
    if global_late_star != "ns":
        ax_main.hlines(y=0.05, xmin=late_window[0], xmax=late_window[1], color='black', linewidth=1.5)
        ax_main.text(np.mean(late_window), 0.08, global_late_star, ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')
    else:
        ax_main.text(np.mean(late_window), 0.08, "ns", ha='center', va='bottom', fontsize=10, fontstyle='italic', color='black')

    # Zoom plot settings
    ax_zoom.set_xlim(zoom_window[0], zoom_window[1])
    ax_zoom.set_ylim(-0.1, 1.25)
    ax_zoom.set_xticks([0, 0.3])
    ax_zoom.set_xticklabels(['0', '0.3'])
    ax_zoom.set_yticks([0, 0.5, 1])
    ax_zoom.yaxis.set_ticklabels([])

    if global_delay_star != "ns":
        ax_zoom.hlines(y=1.12, xmin=0.1, xmax=0.18, color='black', linewidth=1.5)
        ax_zoom.text(0.14, 1.15, global_delay_star, ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')
    else:
        ax_zoom.text(0.14, 1.15, "ns", ha='center', va='bottom', fontsize=10, fontstyle='italic', color='black')

    ax_main.axvspan(zoom_window[0], zoom_window[1], color='gray', alpha=0.1)

    for axis in [ax_main, ax_zoom]:
        axis.set_facecolor("white")
        for spine in ['top', 'right']:
            axis.spines[spine].set_visible(False)
        for spine in ['left', 'bottom']:
            axis.spines[spine].set_color("black")
            axis.spines[spine].set_linewidth(1.0)
        axis.tick_params(color="black", labelcolor="black", labelsize=tick_fontsize)

    plt.subplots_adjust(left=0.12, right=0.95, top=0.85, bottom=0.18)

    if savepath is not None:
        fig.savefig(savepath, dpi=300, facecolor="white", bbox_inches="tight")

    return fig, (ax_main, ax_zoom)

# ====================================================
# EXECUTAR O SCRIPT COM OS GRUPOS
# ====================================================
DATASETS = [
    #'Deconvolved_SST-cells_WT_P15-P19_V1_contrast-1.0',
    #'Deconvolved_SST-cells_WT_P20-P23_V1_contrast-1.0',
    #'Deconvolved_SST-cells_WT_P24-P27_V1_contrast-1.0',
    #'Deconvolved_SST-cells_NR1_KO_Adult_V1_contrast-1.0',
    #'Deconvolved_PV-cells_WT_Adult_V1_contrast-1.0',
    #'Deconvolved_PYR-SynGCaMP_WT_Adult_V1_contrast-1.0'
    # Deconvolved_dFoF_Tunings_ names: traces of Deconvolved_<group>, ROIs significant in the Tunings summary
    'Deconvolved_dFoF_Tunings_SST-cells_WT_Adult_V1_contrast-1.0',
    'Deconvolved_dFoF_Tunings_SST-cells_cond-GluN1-KO_Adult_V1_contrast-1.0',
    'Deconvolved_dFoF_Tunings_SST-cells_cond-GluN1-KO_Adult_injectionV1_contrast-1.0',
    'Deconvolved_dFoF_Tunings_SST-cells_cond-GluN1-KO_Adult_V1_Taddy_contrast-1.0',
    #'Deconvolved_dFoF_Tunings_PV-cells_WT_Adult_V1_contrast-1.0',
    #'Deconvolved_dFoF_Tunings_PV-cells_cond-GluN1-KO_Adult_V1_contrast-1.0',
    #'Deconvolved_dFoF_Tunings_PYR-SynGCaMP_WT_Adult_V1_contrast-1.0',
]
LABELS = ['SST WT', 'SST GluN1 KO', 'SST GluN1 KO injection', 'SST GluN1 KO Taddy'] # one label per dataset, in the same order
#LABELS = ['PV WT', 'PV GluN1 KO']
LABELS = LABELS[:len(DATASETS)]
#COLORS = get_color(DATASETS) # group colors of cell_type_color_codes
COLORS = [plt.cm.tab10(i) for i in range(len(DATASETS))] # distinct colors, in this notebook only
summary_folder = os.path.expanduser("~/CURATED/Cibele/summary")

fig, axes = compute_multi_group_stats_and_plot(
    keys=DATASETS,
    path=summary_folder,
    colors=COLORS,
    group_labels=LABELS,
    zoom_window=(0, 0.3),
    late_window=(0.8, 2.0),
    norm="min-max",
    savepath=os.path.expanduser("~/Desktop/Final-Figures-PhD/Temporal_dynamics_%s.svg" % '_'.join(l.replace(' ', '-') for l in LABELS))
)





# %%

# %%

import re, itertools


def group_factors(name) :
    """ (cell type, genotype, age, protocol, contrast) of a group, from any of its names
        e.g. 'Deconvolved_SST-cells_cond-GluN1-KO_P20-P23_V1_contrast-1.0' -> ('SST', 'KO', 'P20', '', '1.0')
             'PV-cells_WT_Adult_V1' -> ('PV', 'WT', 'Adult', '', '') """
    cell_type = re.search(r'(GCaMP8[ms]|SST|PYR|PV)', name)
    age = re.search(r'(?:^|[_\s-])(P\d+)', name)
    contrast = re.search(r'contrast-([\d.]+)', name)
    return (cell_type.group(1) if cell_type is not None else name,
            'KO' if re.search(r'KO', name) else 'WT',
            age.group(1) if age is not None else 'Adult',
            'Ventricule' if 'Ventricule' in name else '',
            contrast.group(1) if contrast is not None else '')


def is_pair_to_compare(name1, name2, compare_ages = True) :
    """ True if the two groups differ by one factor only, and that comparison makes sense :
      - genotype : WT vs KO of the same cell type (e.g. SST WT vs SST KO)
      - cell type : WT vs WT only (e.g. SST WT vs PV WT), never KO vs KO (SST KO vs PV KO)
      - age (if compare_ages) : the same group at two ages (e.g. SST KO P15 vs SST KO P20)
      - injection protocol : e.g. SST WT vs SST WT Ventricule
      - contrast : the same group at two contrasts (groups are compared at the same contrast only) """
    f1, f2 = group_factors(name1), group_factors(name2)
    differ = [k for k in range(len(f1)) if f1[k] != f2[k]]
    if len(differ) != 1 :
        return False
    if differ[0] == 0 : # cell type
        return f1[1] == 'WT'
    if differ[0] == 2 : # age
        return compare_ages
    return True


def is_paired(name1, name2) :
    """ True if the two datasets are the same group at two contrasts: the same sessions, measured twice """
    f1, f2 = group_factors(name1), group_factors(name2)
    return f1[:4] == f2[:4] and f1[4] != f2[4]


def compare_two(values1, values2, name1, name2, sessions1 = None, sessions2 = None) :
    """ two-sided test between two datasets of session values, returns (p, test name)
        - same group at two contrasts (is_paired) : Wilcoxon signed-rank on the sessions found in both,
          matched by their id in sessions1 / sessions2 (e.g. the datafile)
        - otherwise (independent groups) : Mann-Whitney U """
    from scipy.stats import mannwhitneyu, wilcoxon
    if is_paired(name1, name2) and sessions1 is not None and sessions2 is not None :
        sessions1, sessions2 = list(sessions1), list(sessions2)
        common = [s for s in sessions1 if s in sessions2]
        if len(common) > 1 :
            v1 = [values1[sessions1.index(s)] for s in common]
            v2 = [values2[sessions2.index(s)] for s in common]
            if not all(a == b for a, b in zip(v1, v2)) :
                return wilcoxon(v1, v2).pvalue, 'Wilcoxon signed-rank, %i paired sessions' % len(common)
    return mannwhitneyu(values1, values2, alternative = 'two-sided').pvalue, 'Mann-Whitney U'


def pairs_to_compare(names, idx = None, compare_ages = True) :
    """ pairs (i, j) of indices in names (only among idx, if given) of the groups compared in the statistics,
        see is_pair_to_compare """
    if idx is None :
        idx = range(len(names))
    return [(i, j) for i, j in itertools.combinations(idx, 2)
            if is_pair_to_compare(names[i], names[j], compare_ages = compare_ages)]

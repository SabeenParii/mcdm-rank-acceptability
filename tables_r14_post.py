"""Applied after the earlier table scripts (record of the layout changes of 5 December 2026, no new numbers):
Table 4 gets separate columns for the difference and equivalence verdicts; Table 5 shows the rows with recomputed
standard entropy weights and moves the fixed-means rows to Supplementary Table S10; Table 8 gets a Deviation row.
All numbers are copied from rows already produced by make_tables_r9.py and tab_decomp_r9_post.py."""
import re
import sys

J = 'jors/'


def rep(s, o, n, cnt=1):
    assert s.count(o) == cnt, (s.count(o), o[:70])
    return s.replace(o, n)


def table4(s):
    s = re.sub(r"every contrast called equivalent is equivalent within \$\\pm0\.005\$ and hence within \$\\pm0\.01\$\. \$\^\{a\}\$Also equivalent:[^}]*negligible\.\}",
               lambda m: r"Different: Holm $p<0.05$. Equivalent: the 90\% interval lies within the margin of $\pm0.01$; every equivalent contrast is also equivalent within $\pm0.005$. A contrast can be both, when a difference is detectable but practically negligible.}", s)
    s = rep(s, r"\begin{tabular}{lrcccccc}", r"\begin{tabular}{lrcccccccc}")
    s = rep(s, r"\multicolumn{3}{c}{Protocol bootstrap} & \multicolumn{3}{c}{Corrected resampled $t$}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r"\multicolumn{4}{c}{Protocol bootstrap} & \multicolumn{4}{c}{Corrected resampled $t$}\\\cmidrule(lr){3-6}\cmidrule(lr){7-10}")
    s = rep(s, r"Holm $p$ & Verdict & 95\% (90\%) interval & Holm $p$ & Verdict\\", r"Holm $p$ & Different & Equivalent & 95\% (90\%) interval & Holm $p$ & Different & Equivalent\\")
    s = s.replace(r"Difference$^{a}$", "Yes & Yes")
    s = re.sub(r"& (0\.\d{3}) & Equivalent &", r"& \1 & No & Yes &", s)
    s = re.sub(r"& (\d\.\d{3}) & Equivalent\\\\", r"& \1 & No & Yes\\\\", s)
    s = s.replace(r"& & & \scriptsize", r"& & & & \scriptsize").replace(r"& & \\[1pt]", r"& & & \\[1pt]")
    return s


def table5_and_s10(t5, s10):
    """Swap the fixed-means rows of Table 5 with the recomputed standard-entropy rows of Table S10."""
    for blk, fm, std in (('perf', '48--64 & -- & 36--48', '72--79 & -- & --'), ('all', '73--84 & -- & 0--1', '91--100 & -- & --')):
        t5 = rep(t5, 'Weights only, fixed means, uniform weights$^\\dagger$ & ' + fm, 'Retraining only, standard entropy weights recomputed$^{\\dagger b}$ & ' + std)
        s10 = rep(s10, 'Retraining only, standard entropy weights recomputed$^\\dagger$ & ' + std, 'Weights only, fixed means, uniform weights$^\\dagger$ & ' + fm)
    return t5, s10


def table8(s):
    o = "Amendments & Re-analysis of a published ranking & Published winner first in 85\\% (column sums) and 28\\% (vector)\\\\\\midrule"
    return rep(s, o, o.replace("\\\\\\midrule", "\\\\\n") + "Deviation & Primary analysis & Seven-criteria analysis, primary in the protocol, demoted after the runs; the five-criteria analysis, pre-specified as secondary, became the main result\\\\\\midrule")


if __name__ == '__main__':
    try:
        # applied once, to the versions of 4 December 2026 (local copies; also tag v1.5.0)
        src = sys.argv[1] if len(sys.argv) > 1 else J + 'bak_r14/tab_contrasts_before_trim2.tex'
        out = table4(open(src).read())
        print('Table 4 identical to jors/tab_contrasts.tex:', out == open(J + 'tab_contrasts.tex').read())
        t5, _ = table5_and_s10(open(J + 'bak_r14/tab_decomp_before_trim2.tex').read(), open(J + 'bak_r14/supp_body_before_trim2.tex').read())
        print('Table 5 rows as in jors/tab_decomp.tex:', all(r in open(J + 'tab_decomp.tex').read() for r in t5.split('\n') if 'standard entropy weights recomputed' in r))
        print('Table 8 identical:', table8(open(J + 'bak_r14/tab_status_before_trim2.tex').read()) == open(J + 'tab_status.tex').read())
    except FileNotFoundError:
        print('The tables before these changes are in the git history (tag v1.5.0); pass a file path to re-apply table4().')

"""Convert manuscript.md into a docx-friendly body file.

Replaces LaTeX display equations with unicode renderings, inline math with unicode,
and figure placeholders with [[FIG n]] markers. Markdown tables pass through and are
parsed by build_docx.js.
"""
import re

src = open('manuscript.md').read()
front = src.split('## Abstract', 1)[1].split('## 1. Introduction', 1)[0]
# drop the author action box (rendered separately) and the horizontal rules
front = '\n'.join(l for l in front.split('\n')
                  if not l.strip().startswith('>') and l.strip() != '---')
open('manuscript_front.txt', 'w').write('## Abstract\n' + front)

body = src.split('## 1. Introduction', 1)[1]
body = '## 1. Introduction' + body

EQ = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}  # marker numbers only now; real OMML is spliced in post-build

# ---- display equations -------------------------------------------------------
def repl_display(m):
    tex = m.group(1)
    tag = re.search(r'\\tag\{(\d+)\}', tex)
    if tag and int(tag.group(1)) == 7:
        return '\nEQ7TABLE\n'
    if tag:
        n = int(tag.group(1))
        return '\nDISPLAYEQ:%d\n' % n
    return '\n'


body = re.sub(r'\$\$(.*?)\$\$', repl_display, body, flags=re.S)

# ---- inline math -------------------------------------------------------------
# nomenclature symbols must be matched before the generic rules strip their markup
INL = [
 (r'\$g_\{i,t\}\$', '@@INLEQ:g_it@@'),
 (r'\$T_\{i,t\}\$', '@@INLEQ:T_it@@'),
 (r'\$\\bar\{T\}_i\$', '@@INLEQ:bar_T_i@@'),
 (r'\$\\Delta T_\{i,t\}\$', '@@INLEQ:Delta_T_it@@'),
 (r'\$\\tilde\{T\}_\{i,t\}\$', '@@INLEQ:tilde_T_it@@'),
 (r'\$\\tilde\{g\}_\{i,t\}\$', '@@INLEQ:tilde_g_it@@'),
 (r'\$\\beta_1,\\beta_2\$', '@@INLEQ:beta1_beta2@@'),
 (r'\$\\mu_i,\\pi_t,\\gamma_i t\$', '@@INLEQ:mu_pi_gamma@@'),
 (r'\$m\(\\bar\{T\}\)\$', '@@INLEQ:m_bar_T@@'),
 (r'\$D_i\(2\)\$', '@@INLEQ:D_i_2@@'),
 (r'\$\\phi_j\$', '@@INLEQ:phi_j@@'),
 (r'\$B\$', '@@INLEQ:B@@'),

 (r'\$\\beta_2\$', '@@INLEQ:beta2@@'), (r'\$\\beta_1\$', '@@INLEQ:beta1@@'),
 (r'\$\\beta_1,\\beta_2\$', '@@INLEQ:beta1_beta2@@'),
 (r'\$T\^\\ast\$', '@@INLEQ:T_star@@'), (r'\$T\^\\ast = -\\frac\{\\beta_1\}\{2\\beta_2\}\$', '@@INLEQ:T_star_eq@@'),
 (r'\$R\^2\$', '@@INLEQ:R2@@'), (r'\$\\Delta R\^2\$', '@@INLEQ:Delta_R2@@'),
 (r'\$T\^2\$', '@@INLEQ:T2@@'), (r'\$\\rho\$', '@@INLEQ:rho@@'),
 (r'\$\\bar\{T\}\^\{\\text\{area\}\}_i\$', '@@INLEQ:bar_T_area_i@@'),
 (r'\$\\bar\{T\}\^\{\\text\{city\}\}_i\$', '@@INLEQ:bar_T_city_i@@'),
 (r'\$\\bar\{T\}_i\$', '@@INLEQ:bar_T_i@@'), (r'\$\\bar\{T\}\$', '@@INLEQ:bar_T@@'),
 (r'\$\\tilde\{T\}\\bar\{T\}\$', '@@INLEQ:tilde_T_bar_T@@'),
 (r'\$\\tilde\{T\}\$', '@@INLEQ:tilde_T@@'), (r'\$\\tilde\{g\}\$', '@@INLEQ:tilde_g@@'),
 (r'\$\\text\{sd\}\(\\tilde\{g\}\) = 5\.88\$', '@@INLEQ:sd_tilde_g@@'),
 (r'\$\\text\{sd\}\(\\tilde\{T\}\) = 0\.354\$', '@@INLEQ:sd_tilde_T@@'),
 (r'\$\\mu_i\$', '@@INLEQ:mu_i@@'), (r'\$\\pi_t\$', '@@INLEQ:pi_t@@'), (r'\$\\gamma_i t\$', '@@INLEQ:gamma_i_t@@'),
 (r'\$\\theta_1\$', '@@INLEQ:theta1@@'), (r'\$\\theta_2\$', '@@INLEQ:theta2@@'), (r'\$\\theta_3\$', '@@INLEQ:theta3@@'),
 (r'\$\\sigma\$', '@@INLEQ:sigma@@'), (r'\$v_i\$', '@@INLEQ:v_i@@'), (r'\$C_i\$', '@@INLEQ:C_i@@'),
 (r'\$R_\{i,t\}\$', '@@INLEQ:R_it@@'), (r'\$\\phi_j\$', '@@INLEQ:phi_j@@'),
 (r'\$\|\\phi_j\|\$', '@@INLEQ:abs_phi_j@@'), (r'\$\|\\text\{lat\}\|\$', '@@INLEQ:abs_lat@@'),
 (r'\$n = 7\{,\}782\$', '@@INLEQ:n_7782@@'), (r'\$n = 8\{,\}852\$', '@@INLEQ:n_8852@@'),
 (r'\$b = 1,\\dots,500\$', '@@INLEQ:b_seq@@'),
 (r'\$B = 500\$', '@@INLEQ:B_500@@'), (r'\$h = 0\.5\$', '@@INLEQ:h_05@@'),
 (r'\$p < 0\.05\$', '@@INLEQ:p_lt_005@@'), (r'\$\|z\| > 4\$', '@@INLEQ:absz_gt_4@@'),
 (r'\$z = -5\.5\$', '@@INLEQ:z_neg55@@'),
 (r'\$\\beta_2 < 0\$', '@@INLEQ:beta2_lt_0@@'),
 (r'\$T_i\^\{\\text\{now\}\}\$', '@@INLEQ:T_i_now@@'),
 (r'\$m\(\\bar\{T\}\)\$', '@@INLEQ:m_bar_T@@'), (r'\$D_i\(2\)\$', '@@INLEQ:D_i_2@@'),
]
for pat, rep in INL:
    body = re.sub(pat, rep, body)

# generic fallback: strip any remaining $...$ delimiters and common LaTeX commands
def strip_tex(m):
    s = m.group(1)
    s = re.sub(r'\\(text|mathrm|bar|tilde|hat|ast|,)', '', s)
    s = s.replace('\\', '').replace('{', '').replace('}', '')
    return s


body = re.sub(r'\$([^$]+)\$', strip_tex, body)

# ---- protect the T* symbol from being read as italic markup in Word ----------
body = body.replace('T*', 'T\u2217')

# ---- figures -----------------------------------------------------------------
body = re.sub(r'\*\*\[Figure (\d+) here\]\*\*', lambda m: '[[FIG %s]]' % m.group(1), body)

# ---- tidy --------------------------------------------------------------------
body = body.replace('---', '')
body = re.sub(r'\n{3,}', '\n\n', body)
open('manuscript_body.txt', 'w').write(body)

# apply the same LaTeX/unicode cleanup to the front matter
fr = open('manuscript_front.txt').read()
fr = re.sub(r'\$\$(.*?)\$\$', repl_display, fr, flags=re.S)
for pat, rep in INL:
    fr = re.sub(pat, rep, fr)
fr = re.sub(r'\$([^$]+)\$', strip_tex, fr)
fr = fr.replace('T*', 'T\u2217')
fr = re.sub(r'\n{3,}', '\n\n', fr)
open('manuscript_front.txt', 'w').write(fr)
print('front matter written: %d words' % len(fr.split()))
print('body written: %d lines, %d words' % (len(body.split('\n')), len(body.split())))
print('remaining $ signs:', body.count('$'))
print('remaining backslashes:', body.count('\\'))

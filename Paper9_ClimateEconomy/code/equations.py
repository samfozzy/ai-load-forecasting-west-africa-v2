"""
Constructs the exact OMML XML for every equation in the manuscript. Each function
returns the full <m:oMathPara>...</m:oMathPara> (or, for inline items, the bare
<m:oMath>...</m:oMath>) ready to splice into document.xml in place of its marker.
"""
from omml import (r, runs, sub, sup, subsup, acc, frac, delim, nary_int, it,
                   wrap_para, wrap_inline)

IT = it  # shorthand

def eq1():
    # g_{i,t} = beta_1 T_{i,t} + beta_2 T_{i,t}^2 + mu_i + pi_t + gamma_i t + eps_{i,t}
    ij = r('i') + r(',', upright=True) + r('t')
    lhs = it('g', subscript=ij)
    T_it_sq = subsup(r('T'), ij, r('2'))
    parts = [
        lhs, runs('='),
        it('\u03b2', subscript=r('1')), it('T', subscript=ij), runs('+'),
        it('\u03b2', subscript=r('2')), T_it_sq, runs('+'),
        it('\u03bc', subscript=r('i')), runs('+'),
        it('\u03c0', subscript=r('t')), runs('+'),
        it('\u03b3', subscript=r('i')), r('t'), runs('+'),
        it('\u03b5', subscript=ij),
    ]
    return wrap_para(''.join(parts))

def eq2():
    # T* = -beta_1 / (2 beta_2)
    tstar = r('T') + sup('', r('\u2217'))
    rhs = frac(it('\u03b2', subscript=r('1')), r('2') + it('\u03b2', subscript=r('2')))
    return wrap_para(tstar + runs('=') + runs('\u2212') + rhs)

def eq3():
    # g-tilde_{i,t} = g_{i,t} - g-hat_{i,t}^{FE},   T-tilde_{i,t} = T_{i,t} - T-hat_{i,t}^{FE}
    ij = r('i') + r(',', upright=True) + r('t')
    FE = r('FE', upright=True)
    g_tilde = it('g', subscript=ij, accent='tilde')
    g_hat_fe = subsup(acc(r('g'), 'hat'), ij, FE)
    T_tilde = it('T', subscript=ij, accent='tilde')
    T_hat_fe = subsup(acc(r('T'), 'hat'), ij, FE)
    lhs1 = g_tilde + runs('=') + it('g', subscript=ij) + runs('\u2212') + g_hat_fe
    lhs2 = T_tilde + runs('=') + it('T', subscript=ij) + runs('\u2212') + T_hat_fe
    comma_space = r(',', upright=True) + r('\u2003', upright=True)
    return wrap_para(lhs1 + comma_space + lhs2)

def eq4():
    # g-tilde-hat = a0 + a1 T~ + a2 T~^2 + a3 T~ Tbar + f_GBM(T~, T~_-1, Tbar, |lat|, ln y_-1)
    g_tilde_hat = acc(it('g', accent='tilde'), 'hat')
    T_t = it('T', accent='tilde')
    T_tsq = sup(acc(r('T'), 'tilde'), r('2'))
    Tbar = it('T', accent='bar')
    args = [
        T_t, r(',', upright=True),
        it('T', accent='tilde', subscript=runs('\u22121')), r(',', upright=True),
        Tbar, r(',', upright=True),
        r('|lat|', upright=True), r(',', upright=True),
        r('ln', upright=True), it('y', subscript=runs('\u22121')),
    ]
    f_gbm = it('f', subscript=r('GBM', upright=True)) + delim(''.join(args))
    parts = [
        g_tilde_hat, runs('='),
        it('\u03b1', subscript=r('0')), runs('+'),
        it('\u03b1', subscript=r('1')), T_t, runs('+'),
        it('\u03b1', subscript=r('2')), T_tsq, runs('+'),
        it('\u03b1', subscript=r('3')), T_t, Tbar, runs('+'),
        f_gbm,
    ]
    return wrap_para(''.join(parts))

def eq5():
    # m(Tbar) = (1/2h) E[ f-hat(T~+h,Tbar,.) - f-hat(T~-h,Tbar,.) ],  h = 0.5
    Tbar = it('T', accent='bar')
    T_t = it('T', accent='tilde')
    f_hat = acc(r('f'), 'hat')
    dot = r('\u22c5', upright=True)
    inner1 = f_hat + delim(T_t + runs('+') + r('h') + r(',', upright=True) + Tbar + r(',', upright=True) + dot)
    inner2 = f_hat + delim(T_t + runs('\u2212') + r('h') + r(',', upright=True) + Tbar + r(',', upright=True) + dot)
    bracket = delim(inner1 + runs('\u2212') + inner2, open_ch='[', close_ch=']')
    E = r('E', upright=True, double_struck=True)
    lhs = it('m') + delim(Tbar) + runs('=') + frac(r('1'), r('2') + r('h')) + dot + E + bracket
    hcond = r(',', upright=True) + r('\u2003', upright=True) + r('h') + runs('=') + r('0.5')
    return wrap_para(lhs + hcond)

def eq6():
    # D_i(2) = INT[T_i^now, T_i^now+2] m(u) du
    Dlhs = it('D', subscript=r('i')) + delim(r('2')) + runs('=')
    now = r('now', upright=True)
    lower = subsup(r('T'), r('i'), now)  # T_i^{now}
    upper = lower + runs('+') + r('2')
    integrand = it('m') + delim(r('u')) + r('\u2009', upright=True) + it('d') + r('u')
    return wrap_para(Dlhs + nary_int(lower, upper, integrand))

def eq7_rows():
    """The DGP system (equation 7) is rendered as a table: one row per defining
    line, math in the left cell, description in the right. This is a standard,
    reliable typographic choice for a system of definitions - safer than
    gambling on an unconfirmed OMML eqArr/matrix construct for an 8-line
    aligned system, and it's how many published papers set this kind of
    content regardless of OMML risk. Returns (omml_xml, description) tuples.
    """
    i, t = r('i'), r('t')
    it_sub = i + r(',', upright=True) + t
    lat_i = sub(r('lat', upright=True), i)

    v_i = it('v', subscript=i)
    Tbar_i = it('T', accent='bar', subscript=i)
    Ttil_it = it('T', accent='tilde', subscript=it_sub)
    C_i = it('C', subscript=i)
    D_it = it('D', subscript=it_sub)
    H_it = it('H', subscript=it_sub)
    W_it = it('W', subscript=it_sub)
    R_it = it('R', subscript=it_sub)
    Y_it = it('Y', subscript=it_sub)

    N = lambda a, b: r('N', upright=True) + delim(r(a) + r(',', upright=True) + r(b))
    dot = r('\u22c5', upright=True)

    rows = []

    rows.append((
        v_i + runs('~') + N('0', '1'),
        'latent, time-invariant vulnerability'))

    rows.append((
        Tbar_i + runs('=') + r('27') + runs('\u2212') + r('0.30') + dot + lat_i + runs('+') + N('0', '1.5'),
        'baseline climate'))

    rows.append((
        Ttil_it + runs('~') + N('0', '0.40'),
        'weather deviation'))

    rows.append((
        C_i + runs('=') + r('0.9') + dot + v_i + runs('+') + N('0', '0.4'),
        'coastal risk (true, static)'))

    rows.append((
        D_it + runs('=') + r('0.7') + dot + v_i + runs('+') + r('0.5') + dot + Ttil_it + runs('+') + N('0', '0.6'),
        'drought (true, time-varying)'))

    rows.append((
        (H_it + runs('=') + r('1.2') + dot + Ttil_it + runs('+') + N('0', '0.7') + r(';', upright=True) + r('\u2003', upright=True)
         + W_it + runs('=') + r('0.8') + dot + Ttil_it + runs('+') + N('0', '0.9')),
        'partial drivers'))

    rows.append((
        R_it + runs('~') + r('AR', upright=True) + delim(r('1')) + r(',', upright=True) + r('\u2003', upright=True)
        + it('\u03c1') + runs('=') + r('0.8'),
        'placebo (time-varying)'))

    rows.append((
        (Y_it + runs('=') + it('\u03b8', subscript=r('1')) + dot + Ttil_it + dot
         + delim(Tbar_i + runs('\u2212') + r('13')) + runs('+')
         + it('\u03b8', subscript=r('2')) + dot + v_i + runs('+')
         + it('\u03b8', subscript=r('3')) + dot + D_it + runs('+')
         + N('0', '\u03c3')),
        'outcome'))

    return rows

def eq_inline(tex_key):
    """Small inline expressions - built directly, not via LaTeX parsing."""
    ij = r('i') + r(',', upright=True) + r('t')
    table = {
        'g_it': it('g', subscript=ij),
        'T_it': it('T', subscript=ij),
        'bar_T_i': it('T', accent='bar', subscript=r('i')),
        'bar_T': it('T', accent='bar'),
        'Delta_T_it': r('\u0394') + it('T', subscript=ij),
        'tilde_T_it': it('T', accent='tilde', subscript=ij),
        'tilde_g_it': it('g', accent='tilde', subscript=ij),
        'tilde_T': it('T', accent='tilde'),
        'tilde_g': it('g', accent='tilde'),
        'beta1_beta2': it('\u03b2', subscript=r('1')) + r(',', upright=True) + it('\u03b2', subscript=r('2')),
        'beta1': it('\u03b2', subscript=r('1')),
        'beta2': it('\u03b2', subscript=r('2')),
        'mu_pi_gamma': (it('\u03bc', subscript=r('i')) + r(',', upright=True)
                         + it('\u03c0', subscript=r('t')) + r(',', upright=True)
                         + it('\u03b3', subscript=r('i')) + r('t')),
        'mu_i': it('\u03bc', subscript=r('i')),
        'pi_t': it('\u03c0', subscript=r('t')),
        'gamma_i_t': it('\u03b3', subscript=r('i')) + r('t'),
        'm_bar_T': it('m') + delim(it('T', accent='bar')),
        'D_i_2': it('D', subscript=r('i')) + delim(r('2')),
        'phi_j': it('\u03c6', subscript=r('j')),
        'abs_phi_j': r('|', upright=True) + it('\u03c6', subscript=r('j')) + r('|', upright=True),
        'abs_lat': r('|lat|', upright=True),
        'B': r('B'),
        'T_star': r('T') + sup('', r('\u2217')),
        'T_star_eq': (r('T') + sup('', r('\u2217')) + runs('=') + runs('\u2212')
                      + frac(it('\u03b2', subscript=r('1')), r('2') + it('\u03b2', subscript=r('2')))),
        'R2': sup(r('R'), r('2')),
        'Delta_R2': r('\u0394') + sup(r('R'), r('2')),
        'T2': sup(r('T'), r('2')),
        'rho': r('\u03c1'),
        'sigma': r('\u03c3'),
        'bar_T_area_i': subsup(acc(r('T'), 'bar'), r('i'), r('area', upright=True)),
        'bar_T_city_i': subsup(acc(r('T'), 'bar'), r('i'), r('city', upright=True)),
        'tilde_T_bar_T': it('T', accent='tilde') + it('T', accent='bar'),
        'sd_tilde_g': r('sd', upright=True) + delim(it('g', accent='tilde')) + runs('=') + r('5.88'),
        'sd_tilde_T': r('sd', upright=True) + delim(it('T', accent='tilde')) + runs('=') + r('0.354'),
        'theta1': it('\u03b8', subscript=r('1')),
        'theta2': it('\u03b8', subscript=r('2')),
        'theta3': it('\u03b8', subscript=r('3')),
        'v_i': it('v', subscript=r('i')),
        'C_i': it('C', subscript=r('i')),
        'R_it': it('R', subscript=ij),
        'n_7782': r('n') + runs('=') + r('7,782'),
        'n_8852': r('n') + runs('=') + r('8,852'),
        'b_seq': r('b') + runs('=') + r('1') + r(',', upright=True) + r('\u2026') + r(',', upright=True) + r('500'),
        'B_500': r('B') + runs('=') + r('500'),
        'h_05': r('h') + runs('=') + r('0.5'),
        'p_lt_005': r('p') + runs('<') + r('0.05'),
        'absz_gt_4': r('|', upright=True) + r('z') + r('|', upright=True) + runs('>') + r('4'),
        'z_neg55': r('z') + runs('=') + runs('\u2212') + r('5.5'),
        'beta2_lt_0': it('\u03b2', subscript=r('2')) + runs('<') + r('0'),
        'T_i_now': subsup(r('T'), r('i'), r('now', upright=True)),
    }
    return wrap_inline(table[tex_key])

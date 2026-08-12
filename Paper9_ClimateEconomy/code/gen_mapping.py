import json
import os
import equations as eq

mapping = {}

# Display equations (whole-paragraph markers)
mapping['DISPLAYEQ:1'] = eq.eq1()
mapping['DISPLAYEQ:2'] = eq.eq2()
mapping['DISPLAYEQ:3'] = eq.eq3()
mapping['DISPLAYEQ:4'] = eq.eq4()
mapping['DISPLAYEQ:5'] = eq.eq5()
mapping['DISPLAYEQ:6'] = eq.eq6()

# Equation 7 is a table: store rows separately, handled specially in build_docx.js
eq7_rows = eq.eq7_rows()
mapping['EQ7_ROWS'] = [[omml, desc] for omml, desc in eq7_rows]

# Inline equations
inline_keys = ['g_it','T_it','bar_T_i','bar_T','Delta_T_it','tilde_T_it','tilde_g_it','tilde_T','tilde_g',
'beta1_beta2','beta1','beta2','mu_pi_gamma','mu_i','pi_t','gamma_i_t','m_bar_T','D_i_2','phi_j','abs_phi_j',
'abs_lat','B','T_star','T_star_eq','R2','Delta_R2','T2','rho','sigma','bar_T_area_i','bar_T_city_i',
'tilde_T_bar_T','sd_tilde_g','sd_tilde_T','theta1','theta2','theta3','v_i','C_i','R_it','n_7782','n_8852',
'b_seq','B_500','h_05','p_lt_005','absz_gt_4','z_neg55','beta2_lt_0','T_i_now']

for k in inline_keys:
    mapping[f'INLEQ:{k}'] = eq.eq_inline(k)

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'omml_mapping.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(mapping, f, ensure_ascii=False)

print(f'Wrote {len(mapping)} entries to {out_path}')

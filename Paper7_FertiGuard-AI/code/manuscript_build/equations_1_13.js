const { r, sub, sup, subsup, frac, rad, nsum, rbrk, sbrk, cbrk, V, VP, mz, eqnMath } = require('./mathHelpers.js');

// ===== Equation 1: feature vector =====
// x_{c,t} = [ y_{c,t-1}, y_{c,t-2}, y_{c,t-3}, P_{c,t-1}, E_{c,t-1}, U_{c,t-1}, V_{c,t-1}, h^P_c, h^E_c, h^U_c, ybar_c, s_c, tau_t ]
const eq1 = eqnMath([
  { math: [
    V('x','c,t'), r(' = '),
    sbrk([
      V('y','c,t\u22121'), r(', '), V('y','c,t\u22122'), r(', '), V('y','c,t\u22123'), r(', '),
      V('P','c,t\u22121'), r(', '), V('E','c,t\u22121'), r(', '), V('U','c,t\u22121'), r(', '), V('V','c,t\u22121'), r(', '),
      VP('h','c','P'), r(', '), VP('h','c','E'), r(', '), VP('h','c','U'), r(', '),
      V('\u0233','c'), r(', '), V('s','c'), r(', '), V('\u03c4','t'),
    ]),
  ]},
], 1);

// ===== Equation 2: log transform =====
const eq2 = eqnMath([
  { math: [ r('y\u2032 = ln(1 + y)') ] },
], 2);

// ===== Equation 3: persistence baseline =====
const eq3 = eqnMath([
  { math: [ V('\u0177','c,t'), r(' = '), V('y','c,t\u22121') ] },
], 3);

// ===== Equation 4: ARIMA(1,1,0) =====
const eq4 = eqnMath([
  { math: [ r('(1 \u2212 \u03c6B)(1 \u2212 B) '), V('y\u2032','c,\u03c4'), r(' = '), V('\u03b5','\u03c4') ] },
  { text: ',        ' },
  { math: [ V('\u0177\u2032','c,t'), r(' = \u03c6\u00b7'), V('y\u2032','c,t\u22121'), r(' + (1 \u2212 \u03c6)\u00b7'), V('y\u2032','c,t\u22122') ] },
], 4);

// ===== Equation 5: XGBoost objective =====
const eq5 = eqnMath([
  { math: [
    sup([r('L')], [r('(k)')]), r(' = '),
    nsum([r('i')], [ r('\u2113'), rbrk([ sub([r('y\u2032')],[r('i')]), r(', '), subsup([r('\u0177\u2032')],[r('i')],[r('(k\u22121)')]), r(' + '), sub([r('f')],[r('k')]), rbrk([sub([r('x')],[r('i')])]) ]) ]),
    r(' + '), rbrk([ sub([r('f')],[r('k')]) ]),
  ]},
  { text: ',      ' },
  { math: [ rbrk([r('f')]), r(' = \u03b3T + '), frac([r('1')],[r('2')]), r('\u03bb\u2016w\u2016'), sup([r('')],[r('2')]) ] },
], 5);

// ===== Equation 6: LSTM gates f,i,o =====
const eq6 = eqnMath([
  { math: [ V('f','\u03c4'), r(' = \u03c3(Wf'), sbrk([ V('x','\u03c4'), r(', '), V('h','\u03c4\u22121') ]), r(' + bf)') ] },
  { text: '   ' },
  { math: [ V('i','\u03c4'), r(' = \u03c3(Wi'), sbrk([ V('x','\u03c4'), r(', '), V('h','\u03c4\u22121') ]), r(' + bi)') ] },
  { text: '   ' },
  { math: [ V('o','\u03c4'), r(' = \u03c3(Wo'), sbrk([ V('x','\u03c4'), r(', '), V('h','\u03c4\u22121') ]), r(' + bo)') ] },
], 6);

// ===== Equation 7: LSTM cell/hidden state =====
const eq7 = eqnMath([
  { math: [ V('g','\u03c4'), r(' = tanh(Wg'), sbrk([ V('x','\u03c4'), r(', '), V('h','\u03c4\u22121') ]), r(' + bg)') ] },
  { text: '   ' },
  { math: [ V('c','\u03c4'), r(' = '), V('f','\u03c4'), r('\u2299'), V('c','\u03c4\u22121'), r(' + '), V('i','\u03c4'), r('\u2299'), V('g','\u03c4') ] },
  { text: '   ' },
  { math: [ V('h','\u03c4'), r(' = '), V('o','\u03c4'), r('\u2299tanh('), V('c','\u03c4'), r(')') ] },
], 7);

// ===== Equation 8: CNN 1-D convolution =====
const eq8 = eqnMath([
  { math: [
    V('z','k'), r(' = ReLU'),
    rbrk([ r('Wconv\u00b7'), sbrk([ sup([r('y')],[r('\u03c4=k')]), r(', '), sup([r('y')],[r('\u03c4=k+1')]) ]), r(' + bconv') ]),
  ]},
  { text: ',     k \u2208 ' },
  { math: [ cbrk([ r('1, 2') ]) ] },
], 8);

// ===== Equation 9: attention =====
const eq9 = eqnMath([
  { math: [
    V('\u03b1','k'), r(' = '),
    frac(
      [ r('exp('), V('H','k'), r('\u00b7v)') ],
      [ nsum([r('k\u2032')], [ r('exp('), sub([r('H')],[r('k\u2032')]), r('\u00b7v)') ]) ],
    ),
  ]},
  { text: ',        context = ' },
  { math: [ nsum([r('k')], [ V('\u03b1','k'), r('\u00b7'), V('H','k') ]) ] },
], 9);

// ===== Equation 10: Gaussian membership =====
const eq10 = eqnMath([
  { math: [
    sub([r('\u03bc')],[r('i')]), r('(u) = exp'),
    rbrk([ r('\u2212'), frac( [ rbrk([ r('u \u2212 '), sub([r('c')],[r('i')]) ]), sup([r('')],[r('2')]) ], [ r('2'), sub([r('\u03c3')],[r('i')]), sup([r('')],[r('2')]) ] ) ]),
  ]},
  { text: ',     i = 1,\u2026,M' },
], 10);

// ===== Equation 11: rule firing strength =====
const eq11 = eqnMath([
  { math: [ sub([r('w')],[r('i,j')]), r(' = '), sub([r('\u03bc')],[r('i')]), r('(u1)\u00b7'), sub([r('\u03bc')],[r('j')]), r('(u2)') ] },
  { text: ',       ' },
  { math: [
    sub([r('w\u0304')],[r('i,j')]), r(' = '),
    frac([ sub([r('w')],[r('i,j')]) ], [ nsum([r("i\u2032,j\u2032")], [ sub([r('w')],[r("i\u2032,j\u2032")]) ]), r(' + \u03b5') ]),
  ]},
], 11);

// ===== Equation 12: ANFIS output =====
const eq12 = eqnMath([
  { math: [
    r('\u0177\u2032'), r(' = '),
    nsum([r('i,j')], [ sub([r('w\u0304')],[r('i,j')]), r('\u00b7'), sub([r('f')],[r('i,j')]) ]),
  ]},
], 12);

// ===== Equation 13: evaluation metrics (4 sub-formulas) =====
const eq13 = eqnMath([
  { math: [
    r('RMSE = '),
    rad([ frac( [r('1')], [r('n')] ), nsum([r('i')], [ sup([ rbrk([ V('y','i'), r(' \u2212 '), V('\u0177','i') ]) ], [r('2')]) ]) ]),
  ]},
  { text: ',   ' },
  { math: [
    r('MAE = '), frac([r('1')],[r('n')]),
    nsum([r('i')], [ r('|'), V('y','i'), r(' \u2212 '), V('\u0177','i'), r('|') ]),
  ]},
  { text: ',   ' },
  { math: [
    r('MAPE = '), frac([r('100')],[r('n')]),
    nsum([r('i')], [ r('|'), frac( [ V('y','i'), r(' \u2212 '), V('\u0177','i') ], [ V('y','i') ] ), r('|') ]),
  ]},
  { text: ',   ' },
  { math: [
    sup([r('R')],[r('2')]), r(' = 1 \u2212 '),
    frac(
      [ nsum([r('i')], [ sup([ rbrk([ V('y','i'), r(' \u2212 '), V('\u0177','i') ]) ], [r('2')]) ]) ],
      [ nsum([r('i')], [ sup([ rbrk([ V('y','i'), r(' \u2212 '), r('\u0233') ]) ], [r('2')]) ]) ],
    ),
  ]},
], 13);

module.exports = { eq1, eq2, eq3, eq4, eq5, eq6, eq7, eq8, eq9, eq10, eq11, eq12, eq13 };

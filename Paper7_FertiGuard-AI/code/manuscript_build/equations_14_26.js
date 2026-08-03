const { r, sub, sup, subsup, frac, rad, nsum, rbrk, sbrk, cbrk, V, VP, mz, eqnMath } = require('./mathHelpers.js');

// ===== Equation 14: Diebold-Mariano test =====
const eq14 = eqnMath([
  { math: [
    r('DM = '),
    frac( [r('d\u0304')], [ rad([ r('Var\u0302(d\u0304)') ]) ] ),
    r('  ~  N(0,1)  under  '), sub([r('H')],[r('0')]), r(': E'), sbrk([ sub([r('d')],[r('i')]) ]), r(' = 0'),
  ]},
], 14);

// ===== Equation 15: IDR and SSR =====
const eq15 = eqnMath([
  { math: [ V('IDR','c,t'), r(' = '), frac([V('I','c,t')],[V('A','c,t')]) ] },
  { text: '   [Import Dependency Ratio]         ' },
  { math: [ V('SSR','c,t'), r(' = '), frac([V('P','c,t')],[V('A','c,t')]) ] },
  { text: '   [Self-Sufficiency Ratio]' },
], 15);

// ===== Equation 16: UVV =====
const eq16 = eqnMath([
  { math: [
    V('UVV','c,t'), r(' = '),
    frac( [ sup([r('std')],[r('3yr')]), r('(v)') ], [ sup([r('mean')],[r('3yr')]), r('(v)') ] ),
  ]},
  { text: ',   ' },
  { math: [ V('v','c,\u03c4'), r(' = '), frac([ V('ImportValue','c,\u03c4') ],[ V('ImportQuantity','c,\u03c4') ]) ] },
  { text: '   [rolling 3-yr Unit-Value Volatility]' },
], 16);

// ===== Equation 17: UGP and TBE =====
const eq17 = eqnMath([
  { math: [
    V('UGP','c,t'), r(' = '),
    frac( [ V('U','c,t'), r(' \u2212 '), V('U','c,t\u22121') ], [ V('U','c,t\u22121') ] ),
  ]},
  { text: '   [Use-Growth Pressure]      ' },
  { math: [
    V('TBE','c,t'), r(' = '),
    frac( [ VP('V','c,t','I'), r(' \u2212 '), VP('V','c,t','X') ], [ VP('V','c,t','I') ] ),
  ]},
  { text: '   [Trade Balance Exposure]' },
], 17);

// ===== Equation 18: min-max normalization =====
const eq18 = eqnMath([
  { math: [
    r('x\u0303 = '),
    frac( [ r('x \u2212 min(x)') ], [ r('max(x) \u2212 min(x) + \u03b5') ] ),
  ]},
], 18);

// ===== Equation 19: entropy weight =====
const eq19 = eqnMath([
  { math: [
    V('e','j'), r(' = \u2212'), frac([r('1')],[r('ln n')]),
    nsum([r('i')], [ sub([r('p')],[r('i,j')]), r('\u00b7ln '), sub([r('p')],[r('i,j')]) ]),
  ]},
  { text: ',    ' },
  { math: [ V('d','j'), r(' = 1 \u2212 '), V('e','j') ] },
  { text: ',    ' },
  { math: [ V('w','j'), r(' = '), frac( [V('d','j')], [ nsum([r("j\u2032")], [ sub([r('d')],[r("j\u2032")]) ]) ] ) ] },
], 19);

// ===== Equation 20: FIVI composite =====
const eq20 = eqnMath([
  { math: [
    V('FIVI','c,t'), r(' = '),
    nsum([r('j')], [ V('w','j'), r('\u00b7'), sub([r('x\u0303')],[r('j,c,t')]) ]),
  ]},
], 20);

// ===== Equation 21: Hampel Z-score =====
const eq21 = eqnMath([
  { math: [
    sub([r('Z')],[r('i')]), r(' = '),
    frac( [ r('0.6745\u00b7('), sub([r('x')],[r('i')]), r(' \u2212 m)') ], [ r('MAD + \u03b5') ] ),
  ]},
  { text: ',     flag if |' },
  { math: [ sub([r('Z')],[r('i')]) ] },
  { text: '| > 3.0' },
], 21);

// ===== Equation 22: Isolation Forest anomaly score =====
const eq22 = eqnMath([
  { math: [
    r('s(x,n) = '),
    sup([r('2')], [ frac( [ r('\u2212h\u0304(x)') ], [ r('c(n)') ] ) ]),
  ]},
], 22);

// ===== Equation 23: autoencoder reconstruction error =====
const eq23 = eqnMath([
  { math: [ r('AE(x) = \u2016x \u2212 x\u0302\u2016'), sup([r('')],[r('2')]) ] },
  { text: ',     ' },
  { math: [ r('x\u0302 = '), sub([r('g')],[r('\u03b8')]), rbrk([ sub([r('f')],[r('\u03b8')]), r('(x)') ]) ] },
], 23);

// ===== Equation 24: CUSUM =====
const eq24 = eqnMath([
  { math: [
    VP('C','t','+'), r(' = max'), rbrk([ r('0, '), VP('C','t\u22121','+'), r(' + '), V('z','t'), r(' \u2212 k') ]),
  ]},
  { text: ',     ' },
  { math: [
    VP('C','t','\u2212'), r(' = min'), rbrk([ r('0, '), VP('C','t\u22121','\u2212'), r(' + '), V('z','t'), r(' + k') ]),
  ]},
  { text: ',     flag if ' },
  { math: [ VP('C','t','+'), r(' > h  or  '), VP('C','t','\u2212'), r(' < \u2212h') ] },
], 24);

// ===== Equation 25: Nexus Scenario A (LP) =====
const eq25 = eqnMath([
  { math: [
    sub([r('min')],[r('P,I,E')]), r('  '),
    sub([r('c')],[r('P')]), r('\u00b7P + '), sub([r('c')],[r('I')]), r('\u00b7I \u2212 '), sub([r('r')],[r('E')]), r('\u00b7E'),
  ]},
  { text: '    s.t.   P+I\u2212E=D,  E\u2264P,  0\u2264P\u2264' },
  { math: [ sub([r('P')],[r('max')]) ] },
  { text: ',  I\u22650,  0\u2264E\u2264' },
  { math: [ sub([r('P')],[r('max')]) ] },
], 25);

// ===== Equation 26: Nexus Scenario B constraint =====
const eq26 = eqnMath([
  { math: [
    r('I \u2264 \u03c4\u00b7(P+I)   \u21d4   \u2212\u03c4\u00b7P + (1\u2212\u03c4)\u00b7I \u2264 0'),
  ]},
], 26);

module.exports = { eq14, eq15, eq16, eq17, eq18, eq19, eq20, eq21, eq22, eq23, eq24, eq25, eq26 };

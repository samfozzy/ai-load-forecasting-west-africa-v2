const {
  Math: M, MathRun, MathSubScript, MathSuperScript, MathSubSuperScript, MathFraction,
  MathRadical, MathSum, MathRoundBrackets, MathSquareBrackets, MathCurlyBrackets,
  Paragraph, TextRun, AlignmentType, TabStopType, TabStopPosition
} = require('docx');

const FONT = 'Times New Roman';
const SIZE = 22;

// ---- primitive builders ----
const r = (text) => new MathRun(text);
const sub = (baseChildren, subChildren) => new MathSubScript({ children: baseChildren, subScript: subChildren });
const sup = (baseChildren, supChildren) => new MathSuperScript({ children: baseChildren, superScript: supChildren });
const subsup = (baseChildren, subChildren, supChildren) => new MathSubSuperScript({ children: baseChildren, subScript: subChildren, superScript: supChildren });
const frac = (numChildren, denChildren) => new MathFraction({ numerator: numChildren, denominator: denChildren });
const rad = (contentChildren, degreeChildren) => {
  const opts = { children: contentChildren };
  if (degreeChildren && degreeChildren.length) opts.degree = degreeChildren;
  return new MathRadical(opts);
};
// summation: sub = lower limit children, supArr = upper limit children (optional), body = what follows the sigma (not nested inside nary in docx.js; nary's `children` is the operand)
const nsum = (subChildren, bodyChildren, supChildren) => new MathSum({ subScript: subChildren, superScript: supChildren, children: bodyChildren });
const rbrk = (children) => new MathRoundBrackets({ children });
const sbrk = (children) => new MathSquareBrackets({ children });
const cbrk = (children) => new MathCurlyBrackets({ children });

// shorthand: variable with a simple subscript, e.g. V('y', 'c,t\u22121') -> y_{c,t-1}
const V = (base, subscript) => sub([r(base)], [r(subscript)]);
// shorthand: variable with sub AND superscript, e.g. VP('h','c','P') -> h_c^P
const VP = (base, subscript, supscript) => subsup([r(base)], [r(subscript)], [r(supscript)]);

// Build one Math() zone from an array of mixed Math-children (MathRun / MathSubScript / etc.)
function mz(children) {
  return new M({ children });
}

// A full equation paragraph: one or more Math zones (mixed with plain connective text),
// right-aligned equation number via tab stop. `parts` is an array where each element is
// either {math: [...]} for a Math zone or {text: '...'} for plain connective text/spacing.
function eqnMath(parts, number) {
  const children = [];
  for (const part of parts) {
    if (part.math) children.push(mz(part.math));
    else children.push(new TextRun({ text: part.text, font: FONT, size: SIZE }));
  }
  return new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    spacing: { before: 160, after: 160 },
    alignment: AlignmentType.LEFT,
    children: [
      new TextRun({ text: '    ', font: FONT, size: SIZE }),
      ...children,
      new TextRun({ text: `\t(${number})`, font: FONT, size: SIZE }),
    ],
  });
}

module.exports = { r, sub, sup, subsup, frac, rad, nsum, rbrk, sbrk, cbrk, V, VP, mz, eqnMath };

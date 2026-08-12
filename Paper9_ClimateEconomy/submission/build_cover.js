const fs = require('fs');
const d = require('docx');
const {Document, Packer, Paragraph, TextRun, AlignmentType, LineRuleType,
       Footer, PageNumber} = d;
const FONT = 'Times New Roman';

function runs(text, o = {}) {
  const out = []; const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  const push = (t, b, i) => { if (t) out.push(new TextRun({text: t, bold: b || o.bold,
    italics: i || o.italics, size: o.size || 22, font: FONT})); };
  while ((m = re.exec(text)) !== null) {
    push(text.slice(last, m.index));
    if (m[0].startsWith('**')) push(m[0].slice(2, -2), true, false);
    else push(m[0].slice(1, -1), false, true);
    last = m.index + m[0].length;
  }
  push(text.slice(last)); return out;
}
const P = (t, o = {}) => new Paragraph({
  alignment: o.align || AlignmentType.JUSTIFIED,
  spacing: {after: o.after === undefined ? 160 : o.after, line: 300, lineRule: LineRuleType.AUTO},
  children: runs(t, o)});

const src = fs.readFileSync('SUBMISSION_PACK.md', 'utf8');
const letter = src.split('# 1. COVER LETTER')[1].split('# 2. HIGHLIGHTS')[0];

const body = [];
letter.split('\n').forEach(raw => {
  const t = raw.trim();
  if (!t || t === '---') return;
  if (t.startsWith('**Samiuel C. Atuahene** (corresponding author)')) {
    body.push(P(t, {after: 40})); return;
  }
  body.push(P(t));
});

const doc = new Document({
  creator: 'Samiuel C. Atuahene',
  title: 'Cover letter - PLOS Climate submission',
  styles: {default: {document: {run: {font: FONT, size: 22}}}},
  sections: [{
    properties: {page: {size: {width: 12240, height: 15840},
                        margin: {top: 1440, bottom: 1440, left: 1440, right: 1440}}},
    footers: {default: new Footer({children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({children: [PageNumber.CURRENT], size: 18, font: FONT})]})]})},
    children: body,
  }],
});
Packer.toBuffer(doc).then(b => {
  fs.writeFileSync('Cover_letter.docx', b);
  console.log('cover letter written,', b.length, 'bytes,', body.length, 'paragraphs');
});

const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  ImageRun, PageBreak, Header, Footer, PageNumber, LevelFormat,
  Tab, PositionalTab, PositionalTabAlignment, PositionalTabLeader, TabStopType, TabStopPosition
} = require('docx');

const FONT = 'Times New Roman';
const BODY_SIZE = 22; // 11pt
const TITLE_SIZE = 30; // 15pt

function heading1(text) {
  return new Paragraph({
    text, heading: HeadingLevel.HEADING_1,
    spacing: { before: 320, after: 160 },
  });
}
function heading2(text) {
  return new Paragraph({
    text, heading: HeadingLevel.HEADING_2,
    spacing: { before: 240, after: 120 },
  });
}
function para(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: BODY_SIZE, italics: !!opts.italics, bold: !!opts.bold })],
    spacing: { after: 160, line: 276 },
    alignment: opts.align || AlignmentType.JUSTIFIED,
  });
}
// Rich paragraph: array of {text, italics, bold, sub, sup}
function richPara(runs, opts = {}) {
  return new Paragraph({
    children: runs.map(r => new TextRun({
      text: r.text, font: FONT, size: BODY_SIZE,
      italics: !!r.italics, bold: !!r.bold,
      subScript: !!r.sub, superScript: !!r.sup,
    })),
    spacing: { after: 160, line: 276 },
    alignment: opts.align || AlignmentType.JUSTIFIED,
  });
}
function eqn(text, number) {
  return new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 120 },
    children: [
      new TextRun({ text: '\t', font: FONT, size: BODY_SIZE }),
    ],
    // we build centered equation text as a separate run set below via helper eqnBlock
  });
}
// Proper equation block: centered equation text, with number tab-aligned to right margin
function eqnBlock(eqText, number) {
  return new Paragraph({
    tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    spacing: { before: 140, after: 140 },
    alignment: AlignmentType.LEFT,
    children: [
      new TextRun({ text: '        ' + eqText, font: 'Cambria Math', size: BODY_SIZE }),
      new TextRun({ text: `\t(${number})`, font: FONT, size: BODY_SIZE }),
    ],
  });
}
function caption(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: 20, bold: true })],
    alignment: AlignmentType.CENTER,
    spacing: { before: 80, after: 240 },
  });
}
function imageParagraph(path, widthPx, heightPx) {
  const data = fs.readFileSync(path);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 200, after: 80 },
    children: [ new ImageRun({ data, transformation: { width: widthPx, height: heightPx }, type: 'png' }) ],
  });
}
function refItem(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: BODY_SIZE })],
    spacing: { after: 140, line: 264 },
    indent: { left: 360, hanging: 360 },
  });
}
function simpleTable(headerRow, rows, colWidths) {
  const totalWidth = 9350;
  const mkCell = (text, opts={}) => new TableCell({
    width: { size: opts.w || 1000, type: WidthType.DXA },
    shading: opts.header ? { type: ShadingType.CLEAR, fill: 'D9E2F3' } : undefined,
    children: [ new Paragraph({
      alignment: opts.header ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [ new TextRun({ text, font: FONT, size: 20, bold: !!opts.header }) ]
    }) ],
  });
  const header = new TableRow({
    children: headerRow.map((h,i) => mkCell(h, { header: true, w: colWidths[i] })),
    tableHeader: true,
  });
  const body = rows.map(r => new TableRow({
    children: r.map((c,i) => mkCell(String(c), { w: colWidths[i] })),
  }));
  return new Table({
    width: { size: totalWidth, type: WidthType.DXA },
    columnWidths: colWidths,
    rows: [header, ...body],
  });
}

module.exports = { heading1, heading2, para, richPara, eqnBlock, caption, imageParagraph, refItem, simpleTable, FONT, BODY_SIZE, TITLE_SIZE,
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, PageBreak };

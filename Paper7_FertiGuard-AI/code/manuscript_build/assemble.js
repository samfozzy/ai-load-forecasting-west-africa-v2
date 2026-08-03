const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, PageBreak } = require('./helpers.js');
const { titleBlock, highlightsBlock, abstractBlock, section1 } = require('./build_part1.js');
const { section2 } = require('./build_part2.js');
const { section3 } = require('./build_part3.js');
const { section4 } = require('./build_part4.js');
const { section5 } = require('./build_part5.js');
const { section678 } = require('./build_part6.js');
const { section_refs } = require('./build_part7.js');

const children = [
  ...titleBlock,
  ...highlightsBlock,
  ...abstractBlock,
  ...section1,
  ...section2,
  new Paragraph({ children: [new PageBreak()] }),
  ...section3,
  ...section4,
  new Paragraph({ children: [new PageBreak()] }),
  ...section5,
  new Paragraph({ children: [new PageBreak()] }),
  ...section678,
  new Paragraph({ children: [new PageBreak()] }),
  ...section_refs,
];

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: 'Times New Roman', size: 22 } },
    },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { size: 26, bold: true, font: 'Times New Roman', color: '1A2B4C' },
        paragraph: { spacing: { before: 320, after: 160 } } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { size: 24, bold: true, italics: true, font: 'Times New Roman', color: '2E5C8A' },
        paragraph: { spacing: { before: 240, after: 120 } } },
    ],
  },
  sections: [{
    properties: {
      page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } },
    },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/home/claude/work/manuscript/FertiGuard-AI_manuscript.docx', buf);
  console.log('Wrote FertiGuard-AI_manuscript.docx, size:', buf.length, 'bytes');
});

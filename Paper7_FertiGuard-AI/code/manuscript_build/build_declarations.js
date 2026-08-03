const { Document, Packer, Paragraph, TextRun, AlignmentType, HeadingLevel } = require('docx');
const fs = require('fs');

const FONT = 'Times New Roman';
const SIZE = 22;

function h(text) {
  return new Paragraph({
    text, heading: HeadingLevel.HEADING_1,
    spacing: { before: 320, after: 160 },
  });
}
function p(text, opts={}) {
  return new Paragraph({
    children: (Array.isArray(text) ? text : [{text}]).map(r => new TextRun({
      text: r.text, font: FONT, size: SIZE, bold: !!r.bold, italics: !!r.italics
    })),
    spacing: { after: opts.after ?? 200, line: 276 },
    alignment: opts.align || AlignmentType.LEFT,
  });
}
function bullet(text) {
  return new Paragraph({
    children: [new TextRun({ text: '\u2022 ' + text, font: FONT, size: SIZE })],
    spacing: { after: 120, line: 276 },
    indent: { left: 360, hanging: 360 },
  });
}

const highlights = [
  'FertiGuard-AI: a four-module hybrid AI framework for fertilizer trade forecasting',
  'Nine forecasting techniques benchmarked; hybrids match, not beat, gradient boosting',
  'Entropy-weighted Fertilizer Import Vulnerability Index validated on 2008 crisis',
  'Four-technique disruption early-warning ensemble applied to Ghana\u2019s import series',
  'Linear program quantifies capacity needed for African fertilizer self-sufficiency',
];

const children = [
  h('Highlights'),
  p('(For submission as a separate file per Elsevier requirements; 5 bullets, each \u2264 85 characters.)', {italics:true, after:200}),
  ...highlights.map(bullet),

  h('CRediT Authorship Contribution Statement'),
  p('Per the CRediT taxonomy. The roles below are a reasonable default based on standard institutional-project author ordering \u2014 please adjust to reflect what each author actually did before submission; this is not something I can determine on your behalf.', {italics:true, after:200}),
  p([{text:'Francis Boateng Agyenim: ', bold:true},{text:'Conceptualization, Methodology, Writing \u2013 Review & Editing, Supervision.'}]),
  p([{text:'Samiuel C. Atuahene: ', bold:true},{text:'Methodology, Software, Formal analysis, Data curation, Writing \u2013 Original draft, Visualization.'}]),
  p([{text:'Hilda Amarfio: ', bold:true},{text:'Investigation, Validation, Writing \u2013 Review & Editing.'}]),
  p([{text:'Ekow Quayson: ', bold:true},{text:'Resources, Writing \u2013 Review & Editing, Project administration.'}]),

  h('Declaration of Competing Interest'),
  p('The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.', {after:200}),
  p('[Please confirm this statement is accurate, or amend if any author has a relevant affiliation, funding relationship, or other interest to disclose.]', {italics:true}),

  h('Data Availability Statement'),
  p('The primary dataset (FAOSTAT Fertilizers by Product domain) is publicly available at https://www.fao.org/faostat/. The derived panel datasets, the custom automatic-differentiation and model code, and the analysis scripts generated during this study are available from the corresponding author on reasonable request.', {after:200}),
  p('[If you intend to deposit code/data in a public repository (e.g., GitHub, Zenodo) before submission \u2014 recommended, as several journals now require or strongly prefer this \u2014 replace this statement with the repository DOI/URL.]', {italics:true}),

  h('Funding'),
  p('[This research was supported by \u2014 please insert grant numbers, funding bodies, or state "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors" if applicable.]', {italics:true}),

  h('Author Declaration'),
  p('All authors have reviewed and approved the final version of the manuscript and agree to its submission to Computers and Electronics in Agriculture. The manuscript is original, has not been published previously, and is not under consideration for publication elsewhere, in whole or in part.', {after:200}),

  h('ORCID (placeholders \u2014 please insert)'),
  p('Francis Boateng Agyenim: 0000-0000-0000-0000'),
  p('Samiuel C. Atuahene: 0000-0000-0000-0000'),
  p('Hilda Amarfio: 0000-0000-0000-0000'),
  p('Ekow Quayson: 0000-0000-0000-0000'),
];

const doc = new Document({
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top:1440,bottom:1440,left:1440,right:1440 } } },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/home/claude/work/submission/Highlights_CRediT_Declarations.docx', buf);
  console.log('Wrote Highlights_CRediT_Declarations.docx', buf.length, 'bytes');
});

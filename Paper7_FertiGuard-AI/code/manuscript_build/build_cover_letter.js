const { Document, Packer, Paragraph, TextRun, AlignmentType, HeadingLevel } = require('docx');
const fs = require('fs');

const FONT = 'Times New Roman';
const SIZE = 22;

function p(text, opts={}) {
  return new Paragraph({
    children: (Array.isArray(text) ? text : [{text}]).map(r => new TextRun({
      text: r.text, font: FONT, size: SIZE, bold: !!r.bold, italics: !!r.italics
    })),
    spacing: { after: opts.after ?? 200, line: 276 },
    alignment: opts.align || AlignmentType.LEFT,
  });
}

const children = [
  p('Dr. Samiuel C. Atuahene', {after:20}),
  p('CSIR \u2013 Institute of Industrial Research', {after:20}),
  p('East Legon, Accra, Ghana', {after:20}),
  p('Corresponding author email: [insert email]', {after:300}),
  p('24 July 2026', {after:300}),
  p('Dear Editors-in-Chief,', {after:240}),
  p('Re: Submission of original research manuscript for consideration in Computers and Electronics in Agriculture', {after:0, align: AlignmentType.LEFT}),
  p([{text:'"FertiGuard-AI: A Unified Explainable Hybrid Artificial Intelligence Framework for Fertilizer Trade Forecasting, Food-Security Vulnerability Assessment, Early-Warning Disruption Detection, and Production\u2013Trade\u2013Use Optimization"', italics:true}], {after:240}),
  p('We are pleased to submit the above manuscript for consideration as an original research article in Computers and Electronics in Agriculture.', {after:200}),
  p('The manuscript presents FertiGuard-AI, a four-module hybrid artificial-intelligence framework applied to the FAOSTAT Fertilizers-by-Product panel (171 countries, 2002\u20132017), with a Ghana-centred Sub-Saharan African case study. The work benchmarks nine forecasting techniques \u2014 including two custom hybrid deep-learning architectures and a neuro-fuzzy ANFIS model built on a hand-verified automatic-differentiation engine \u2014 within a pooled global-forecasting-model formulation suited to short annual panels; constructs a novel entropy-weighted Fertilizer Import Vulnerability Index validated against an independent historical crisis signal; combines four anomaly-detection techniques into an early-warning disruption ensemble; and formulates a linear program that converts vulnerability into a concrete, tonnes-denominated capacity-investment target for under-producing economies.', {after:200}),
  p('We believe this manuscript is well suited to the scope of Computers and Electronics in Agriculture for three reasons. First, it applies and rigorously benchmarks multiple artificial-intelligence and machine-learning techniques \u2014 including original hybrid architectures \u2014 to a substantive agricultural-inputs problem, consistent with the journal\u2019s stated interest in AI applications to agricultural production and decision support. Second, the paper is methodologically transparent about a finding that runs against the grain of much hybrid-AI literature: the proposed deep architectures do not statistically outperform gradient-boosted baselines on this panel, a result we report in full rather than omit, and which we situate within the broader tabular-data machine-learning literature. Third, the work translates its computational results into decision-relevant outputs \u2014 a vulnerability index, an early-warning alert system, and a capacity-gap optimization \u2014 of direct interest to agricultural policymakers in import-dependent economies, an audience we understand the journal to value alongside its technical readership.', {after:200}),
  p('This manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the manuscript and agree to its submission. The authors declare no competing interests. All data used are drawn from the publicly available FAOSTAT Fertilizers-by-Product domain; derived datasets and code are available from the corresponding author on reasonable request.', {after:200}),
  p('We thank the editors for their consideration and look forward to the reviewers\u2019 feedback.', {after:300}),
  p('Sincerely,', {after:280}),
  p('Dr. Samiuel C. Atuahene', {after:20, bold:false}),
  p('on behalf of all co-authors:', {after:20, italics:true}),
  p('Francis Boateng Agyenim\u00b9, Samiuel C. Atuahene\u00b9, Hilda Amarfio\u00b2, Ekow Quayson\u00b9', {after:20}),
  p('\u00b9CSIR \u2013 Institute of Industrial Research, East Legon, Accra, Ghana', {after:10}),
  p('\u00b2University of Ghana, Legon, Accra, Ghana', {after:10}),
];

const doc = new Document({
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top:1440,bottom:1440,left:1440,right:1440 } } },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/home/claude/work/submission/Cover_Letter.docx', buf);
  console.log('Wrote Cover_Letter.docx', buf.length, 'bytes');
});

const fs = require('fs');
const cp = require('child_process');
const d = require('docx');
const {Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun,
       Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle, PageBreak,
       Footer, PageNumber, LineRuleType} = d;

const FIG = 'figs/';
const FONT = 'Times New Roman';
const OMML_MAP = JSON.parse(fs.readFileSync('code/omml_mapping.json', 'utf8'));
const EQ7_ROWS = OMML_MAP['EQ7_ROWS'];
const dims = JSON.parse(cp.execSync(
  `python3 -c "import os,json;from PIL import Image;print(json.dumps({f:Image.open('figs/'+f).size for f in os.listdir('figs')}))"`
).toString());

function runs(text, o = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  const push = (t, b, i) => {
    if (t) out.push(new TextRun({text: t, bold: b || o.bold, italics: i || o.italics,
                                 size: o.size || 22, font: FONT, color: o.color}));
  };
  while ((m = re.exec(text)) !== null) {
    push(text.slice(last, m.index));
    if (m[0].startsWith('**')) push(m[0].slice(2, -2), true, false);
    else push(m[0].slice(1, -1), false, true);
    last = m.index + m[0].length;
  }
  push(text.slice(last));
  return out;
}

const P = (text, o = {}) => new Paragraph({
  alignment: o.align || AlignmentType.JUSTIFIED,
  spacing: {after: o.after === undefined ? 130 : o.after, line: 300, lineRule: LineRuleType.AUTO},
  indent: o.indent,
  children: runs(text, o),
});

const H = (text, lvl, size) => new Paragraph({
  heading: lvl, spacing: {before: 280, after: 140},
  children: [new TextRun({text, bold: true, font: FONT, size, color: '000000'})],
});
const H1 = t => H(t, HeadingLevel.HEADING_1, 26);
const H2 = t => H(t, HeadingLevel.HEADING_2, 23);

function figure(n, file, caption) {
  const dim = dims[file];
  const w = 468, h = Math.round(w * dim[1] / dim[0]);
  return [
    new Paragraph({alignment: AlignmentType.CENTER, spacing: {before: 220, after: 90},
      children: [new ImageRun({type: 'png', data: fs.readFileSync(FIG + file),
                               transformation: {width: w, height: h}})]}),
    new Paragraph({alignment: AlignmentType.LEFT, spacing: {after: 240},
      children: [new TextRun({text: `Figure ${n}. `, bold: true, size: 19, font: FONT}),
                 ...runs(caption, {size: 19})]}),
  ];
}

function mkTable(rowsRaw) {
  const cells = rowsRaw.map(r => r.replace(/^\||\|$/g, '').split('|').map(s => s.trim()));
  const header = cells[0];
  const data = cells.slice(2);                       // skip the |---| separator
  const nc = header.length;
  const total = 9360;
  const w0 = nc <= 3 ? Math.round(total * 0.34) : Math.round(total * 0.22);
  const rest = Math.round((total - w0) / (nc - 1));
  const widths = [w0, ...Array(nc - 1).fill(rest)];
  const row = (arr, bold, shade) => new TableRow({
    children: arr.map((t, i) => new TableCell({
      width: {size: widths[i], type: WidthType.DXA},
      shading: shade ? {type: ShadingType.CLEAR, fill: shade, color: 'auto'} : undefined,
      margins: {top: 70, bottom: 70, left: 100, right: 100},
      children: [new Paragraph({spacing: {after: 0},
        alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.LEFT,
        children: runs(t || '\u2014', {size: 19, bold})})],
    })),
  });
  return new Table({columnWidths: widths, width: {size: total, type: WidthType.DXA},
                    rows: [row(header, true, 'E8EEF4'), ...data.map(r => row(r, false))]});
}

const body = [];
const add = x => Array.isArray(x) ? body.push(...x) : body.push(x);
const CTR = (t, o = {}) => new Paragraph({alignment: AlignmentType.CENTER,
  spacing: {after: o.after || 70}, children: runs(t, o)});

// ---------------------------------------------------------------- title block
add(new Paragraph({alignment: AlignmentType.CENTER, spacing: {after: 220},
  children: [new TextRun({text: 'Theory-guided machine learning for the temperature\u2013growth damage surface: a specification audit and ground-truth-validated attribution across 133 countries',
                          bold: true, size: 30, font: FONT})]}));
add(new Paragraph({alignment: AlignmentType.CENTER, spacing: {after: 140},
  children: [
    new TextRun({text: 'Samiuel C. Atuahene', size: 22, font: FONT}),
    new TextRun({text: '1,2,*', size: 15, superScript: true, font: FONT}),
    new TextRun({text: ', Hilda Amarfio', size: 22, font: FONT}),
    new TextRun({text: '3', size: 15, superScript: true, font: FONT}),
    new TextRun({text: ', Ekow Yaleh Quayson', size: 22, font: FONT}),
    new TextRun({text: '4', size: 15, superScript: true, font: FONT}),
    new TextRun({text: ', Adwoa Kwegyiriba', size: 22, font: FONT}),
    new TextRun({text: '5', size: 15, superScript: true, font: FONT}),
    new TextRun({text: ', Francis Boateng Agyenim', size: 22, font: FONT}),
    new TextRun({text: '1', size: 15, superScript: true, font: FONT})]}));
[' 1 Emerging Engineering Technologies Division, CSIR Institute of Industrial Research, Accra, Ghana',
 ' 2 Research and Development Department, Premium Intelligence Networks and Systems Co. Ltd., Accra, Ghana',
 ' 3 [affiliation to be confirmed]',
 ' 4 [affiliation to be confirmed]',
 ' 5 Takoradi Technical University, Takoradi, Ghana [to be confirmed]',
 '* Corresponding author: [insert institutional email]',
 'ORCID iDs: [insert for each author]'].forEach(t => add(CTR(t, {size: 18})));

// ---------------------------------------------------------------- action box
add(new Paragraph({
  border: {top: {style: BorderStyle.SINGLE, size: 10, color: 'C0392B'},
           bottom: {style: BorderStyle.SINGLE, size: 10, color: 'C0392B'},
           left: {style: BorderStyle.SINGLE, size: 10, color: 'C0392B'},
           right: {style: BorderStyle.SINGLE, size: 10, color: 'C0392B'}},
  spacing: {before: 320, after: 120},
  children: [new TextRun({text: '  AUTHOR ACTION REQUIRED \u2014 DELETE THIS BOX BEFORE SUBMISSION  ',
                          bold: true, size: 20, color: 'C0392B', font: FONT})]}));
['1. RESOLVED. Verified directly against Nature’s own Retraction Note (DOI 10.1038/s41586-025-09726-0, published 3 December 2025), PubMed, and Retraction Watch: Kotz, Levermann & Wenz (2024) was formally retracted, not merely challenged. The manuscript text and references [4]-[5] now state this and cite the actual retraction notice and the specific Matters Arising commentary on spatial correlation (Schötz, Nature 2025;644:E27–E30).',
 '2. RESOLVED. All 25 references checked directly against live sources (publisher pages, PubMed, DOI resolution). All 25 confirmed genuine; zero fabricated.',
 '3. Confirm the author list, all affiliations, ORCID iDs and the corresponding-author email. Earlier drafts existed in four-author and five-author versions.',
 '4. Data and code are now linked, not a placeholder: https://github.com/samfozzy/kg-damage-surface-reproducibility. Still open: this is a GitHub link, not yet a DOI-bearing deposit (Zenodo/OSF) - stronger for a permanent citation, since a GitHub repo can be renamed or moved in a way a DOI cannot.',
 '5. Insert the funding statement.',
 '6. Section 1.1 contains two knowledge claims — "we know of no study that reports this crossing complete" and "as far as we are aware, not previously drawn." These are claims about YOUR knowledge of the literature. Confirm you are comfortable asserting them, or soften them, before submission.'
].forEach(t => add(new Paragraph({spacing: {after: 80}, indent: {left: 300},
  children: runs(t, {size: 19, color: 'C0392B'})})));

// ---------------------------------------------------------------- graphical abstract
add(H1('Graphical abstract'));
{
  const dim = dims['GA_graphical_abstract.png'];
  const w = 468, h = Math.round(w * dim[1] / dim[0]);
  add(new Paragraph({alignment: AlignmentType.CENTER, spacing: {before: 120, after: 220},
    children: [new ImageRun({type: 'png',
      data: fs.readFileSync(FIG + 'GA_graphical_abstract.png'),
      transformation: {width: w, height: h}})]}));
}

// ---------------------------------------------------------------- highlights
add(H1('Highlights'));
['Trend controls, not exposure weighting, decide damage-function identification',
 'Complete 2\u00d73 specification map: the omitted cell settles the interpretation',
 'Latitude screen catches a \u221217.9 \u00b0C national climatology error before estimation',
 'Bootstrap: optimum unidentified [1.7, 18.3] \u00b0C, but sign stable in hot economies',
 'Pooled SHAP ranks placebos above true drivers in 100% of ground-truth replications'
].forEach(t => add(new Paragraph({indent: {left: 460, hanging: 220}, spacing: {after: 80},
  children: runs('\u2022  ' + t)})));

// -------------------------------- abstract + nomenclature, parsed from manuscript.md
{
  const fl = fs.readFileSync('manuscript_front.txt', 'utf8').split('\n');
  let j = 0;
  while (j < fl.length) {
    const t = fl[j].trim(); j++;
    if (!t) continue;
    if (t.startsWith('|')) {
      const blk = [t];
      while (j < fl.length && fl[j].trim().startsWith('|')) blk.push(fl[j++].trim());
      add(mkTable(blk));
      add(new Paragraph({spacing: {after: 200}, children: []}));
      continue;
    }
    if (t.startsWith('## ')) { add(H1(t.slice(3))); continue; }
    if (t.startsWith('### ')) { add(H2(t.slice(4))); continue; }
    add(P(t));
  }
}

add(new Paragraph({children: [new PageBreak()]}));

// ---------------------------------------------------------------- figure defs
const FD = {
 1: ['F01_panel.png', 'Panel overview. (a) Cross-country mean GDP per-capita growth. (b) Mean temperature anomaly relative to the 1951\u20131980 baseline. (c) Distribution of baseline climate across the 133 panel countries.'],
 2: ['F02_framework.png', 'Analytical framework. Data construction and quality screening feed a fixed-effect identification stage, which supplies both an econometric anchor and a theory-guided hybrid learner; all outputs pass through an honesty layer of bootstrap, out-of-sample and ground-truth diagnostics.'],
 3: ['F03_exposure.png', 'Exposure measurement. (a) City-centred against area-averaged baseline climate; 42 of 133 countries are adjusted and the gaps are large in both directions. (b) Plausibility screen: standardised residuals from a regression of the climatology on a quadratic in absolute latitude. Only Denmark exceeds the four-standard-deviation threshold, and it is excluded.'],
 4: ['F04_specmap.png', 'Specification map. Coefficient on T\u00b2 with 90% country-clustered confidence intervals across the full crossing of two exposure measures and three trend structures. Trend controls move the coefficient by an order of magnitude; the exposure measure barely moves it.'],
 5: ['F05_binned.png', 'Non-parametric within-country evidence. Binned residual growth against binned within-country temperature deviation, split by baseline-climate tercile.'],
 6: ['F06_surface.png', 'The temperature\u2013growth damage surface. Upper panel: marginal effect of a +1 \u00b0C shock against baseline climate, with the 500-replicate country-block bootstrap band, the locally supported evaluation, the unguided LightGBM curve and the econometric anchor. Lower panel: observations within 2 \u00b0C of each grid point. Departures from monotonicity near 18 and 22 \u00b0C coincide with thin support.'],
 7: ['F07_optimum.png', 'Bootstrap uncertainty. (a) Distribution of the interpolated zero crossing across the 471 of 500 replicates that produce one. (b) Share of replicates in which the marginal effect is negative, by baseline climate. The sign is unanimous at 29 \u00b0C and above and dips to 0.88 at 23 \u00b0C, in the same region where the partial-dependence construction produces steps in the point estimate. The crossing point itself is not identified.'],
 8: ['F08_cv.png', 'Out-of-sample performance under country-grouped 5-fold cross-validation. (a) R\u00b2 on residual growth: six of seven models fall below the sample mean, ridge alone edging above it at +0.0004. (b) Incremental R\u00b2 attributable to the weather features, in percentage points; the multilayer perceptron is off scale at \u22129.0.'],
 9: ['F09_damages.png', 'Curve-integrated growth impact of a uniform +2 \u00b0C warming, by country, with Ghana highlighted.'],
 10: ['F10_exposure_sensitivity.png', 'Sensitivity of incidence to the exposure measure. (a) Country impacts under area-averaged against city-centred exposure, using the identical damage curve. (b) The twelve largest shifts in damage rank.'],
 11: ['F11_ghana.png', 'Ghana. (a) Annual temperature. (b) GDP per-capita growth. (c) Ghana\u2019s position on the estimated damage surface, with the +2 \u00b0C integration interval shaded.'],
 12: ['F12_continent.png', 'Continental means of the curve-integrated +2 \u00b0C impact.'],
 13: ['F13_audit.png', 'Ground-truth attribution audit. (a) Mean |SHAP| in the pooled panel: both pure-geography placebos outrank the true temperature driver. (b) After within-transformation the placebos fall to the bottom. (c) Audit metrics averaged over 20 independent replications.'],
};

// ---------------------------------------------------------------- parse body
const lines = fs.readFileSync('manuscript_body.txt', 'utf8').split('\n');
let i = 0;
while (i < lines.length) {
  const t = lines[i].trim(); i++;
  if (!t) continue;

  if (t.startsWith('|')) {                                   // markdown table
    const blk = [t];
    while (i < lines.length && lines[i].trim().startsWith('|')) blk.push(lines[i++].trim());
    add(mkTable(blk));
    add(new Paragraph({spacing: {after: 220}, children: []}));
    continue;
  }
  if (/\[\[FIG \d+\]\]/.test(t)) {
    const ms = [...t.matchAll(/\[\[FIG (\d+)\]\]/g)];
    ms.forEach(m => {const n = +m[1]; add(figure(n, FD[n][0], FD[n][1]));});
    continue;
  }
  if (t.startsWith('## ')) { add(H1(t.slice(3))); continue; }
  if (t.startsWith('### ')) { add(H2(t.slice(4))); continue; }
  if (/^DISPLAYEQ:\d+$/.test(t)) {
    add(new Paragraph({alignment: AlignmentType.CENTER, spacing: {before: 120, after: 120},
      children: [new TextRun({text: '@@' + t + '@@'})]}));
    continue;
  }
  if (t === 'EQ7TABLE') {
    const rows = EQ7_ROWS.map((pair, idx) => new TableRow({children: [
      new TableCell({width: {size: 62, type: WidthType.PERCENTAGE},
        margins: {top: 60, bottom: 60, left: 120, right: 120},
        children: [new Paragraph({children: [new TextRun({text: '@@EQ7ROW:' + idx + '@@'})]})]}),
      new TableCell({width: {size: 38, type: WidthType.PERCENTAGE},
        margins: {top: 60, bottom: 60, left: 120, right: 220},
        children: [new Paragraph({children: runs(pair[1], {italics: true, size: 19})})]}),
    ]}));
    add(new Table({width: {size: 100, type: WidthType.PERCENTAGE},
      borders: {top: {style: BorderStyle.NONE}, bottom: {style: BorderStyle.NONE},
                left: {style: BorderStyle.NONE}, right: {style: BorderStyle.NONE},
                insideHorizontal: {style: BorderStyle.NONE}, insideVertical: {style: BorderStyle.NONE}},
      rows}));
    add(new Paragraph({spacing: {after: 160}, children: []}));
    continue;
  }
  if (t.startsWith('> ')) {
    add(new Paragraph({indent: {left: 340}, spacing: {after: 120},
      shading: {type: ShadingType.CLEAR, fill: 'FDF2E9', color: 'auto'},
      children: runs(t.slice(2), {size: 19, italics: true})}));
    continue;
  }
  if (t.startsWith('- ')) {
    add(new Paragraph({indent: {left: 460, hanging: 220}, spacing: {after: 80},
      children: runs('\u2022  ' + t.slice(2))}));
    continue;
  }
  if (/^\[\d+\]/.test(t)) {                                  // reference entry
    add(new Paragraph({indent: {left: 460, hanging: 460}, spacing: {after: 90},
      alignment: AlignmentType.LEFT, children: runs(t, {size: 20})}));
    continue;
  }
  add(P(t));
}

const doc = new Document({
  creator: 'Samiuel C. Atuahene',
  title: 'Theory-guided ML for the temperature-growth damage surface',
  styles: {default: {document: {run: {font: FONT, size: 22}}}},
  sections: [{
    properties: {page: {size: {width: 12240, height: 15840},
                        margin: {top: 1440, bottom: 1440, left: 1440, right: 1440}}},
    footers: {default: new Footer({children: [new Paragraph({alignment: AlignmentType.CENTER,
      children: [new TextRun({children: [PageNumber.CURRENT], size: 18, font: FONT})]})]})},
    children: body,
  }],
});

Packer.toBuffer(doc).then(b => {
  fs.writeFileSync('DamageSurface_manuscript_revised.docx', b);
  console.log('written', b.length, 'bytes;', body.length, 'block elements');
  // Splice real OMML equations in place of the @@DISPLAYEQ/INLEQ/EQ7ROW@@
  // markers above. This used to be a separate, easy-to-forget manual step -
  // now it always runs as part of the build itself.
  cp.execSync('python3 code/splice_equations.py DamageSurface_manuscript_revised.docx', {stdio: 'inherit'});
});

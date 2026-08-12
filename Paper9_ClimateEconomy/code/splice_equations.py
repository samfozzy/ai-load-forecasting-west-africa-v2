"""
Splice real OMML equations into a built docx, replacing the @@DISPLAYEQ:N@@,
@@EQ7ROW:idx@@, and @@INLEQ:xxx@@ markers that build_docx.js leaves behind.
This is the step referenced in prep_body.py's own comment ("real OMML is
spliced in post-build") that was never actually implemented anywhere in
this pipeline - omml_mapping.json already has every equation ready to go,
this script is what was missing to actually use it.
"""
import json
import re
import sys
import zipfile
import shutil

SRC = sys.argv[1] if len(sys.argv) > 1 else 'DamageSurface_manuscript_revised.docx'
DST = sys.argv[2] if len(sys.argv) > 2 else SRC

with open('code/omml_mapping.json', encoding='utf-8') as f:
    MAP = json.load(f)

EQ7_ROWS = MAP.pop('EQ7_ROWS')

with zipfile.ZipFile(SRC) as z:
    xml = z.read('word/document.xml').decode('utf-8')
    settings = z.read('word/settings.xml').decode('utf-8')
    names = z.namelist()
    parts = {n: z.read(n) for n in names}

# ---- 0. Ensure word/settings.xml declares math properties -------------------
# Real Word-authored documents with equations always carry an <m:mathPr> block
# in settings.xml (math font, display defaults, limit placement). Word can
# render without it, but its absence is a marker of a document that was never
# actually produced by Word's own equation editor - add it for completeness
# and maximum compatibility. Cambria Math is Word's own standard math font.
if '<m:mathPr>' not in settings:
    mathpr = ('<m:mathPr><m:mathFont m:val="Cambria Math"/><m:brkBin m:val="before"/>'
              '<m:brkBinSub m:val="--"/><m:smallFrac m:val="0"/><m:dispDef/>'
              '<m:lMargin m:val="0"/><m:rMargin m:val="0"/><m:defJc m:val="centerGroup"/>'
              '<m:wrapIndent m:val="1440"/><m:intLim m:val="subSup"/>'
              '<m:naryLim m:val="undOvr"/></m:mathPr>')
    idx = settings.find('</w:compat>') + len('</w:compat>')
    settings = settings[:idx] + mathpr + settings[idx:]
    parts['word/settings.xml'] = settings.encode('utf-8')

n_display = n_eq7 = n_inline = 0

# ---- 1. Whole-paragraph replacements: DISPLAYEQ:N ---------------------------
def repl_display(m):
    global n_display
    key = 'DISPLAYEQ:' + m.group(1)
    n_display += 1
    return MAP[key]

xml = re.sub(
    r'<w:p>(?:(?!</w:p>).)*?@@DISPLAYEQ:(\d+)@@(?:(?!</w:p>).)*?</w:p>',
    repl_display, xml, flags=re.S)

# ---- 2. Whole-paragraph replacements: EQ7ROW:idx (inside a table cell) -----
def repl_eq7row(m):
    global n_eq7
    idx = int(m.group(1))
    n_eq7 += 1
    return '<w:p><m:oMath>' + EQ7_ROWS[idx][0] + '</m:oMath></w:p>'

xml = re.sub(
    r'<w:p><w:r><w:t xml:space="preserve">@@EQ7ROW:(\d+)@@</w:t></w:r></w:p>',
    repl_eq7row, xml)

# ---- 3. Inline replacements: @@INLEQ:xxx@@ embedded inside a run's text ----
# A run may contain plain prose and one or more markers together. Split the
# run's text on marker boundaries, re-emit plain-text sub-runs with the same
# rPr, and splice in <m:oMath> for each marker.
INLEQ_RE = re.compile(r'@@INLEQ:([a-zA-Z0-9_]+)@@')

def repl_run(m):
    global n_inline
    full, rpr, text = m.group(0), m.group(1) or '', m.group(2)
    if '@@INLEQ:' not in text:
        return full
    pieces = INLEQ_RE.split(text)  # alternating: text, key, text, key, ..., text
    out = []
    for i, piece in enumerate(pieces):
        if i % 2 == 0:
            if piece:
                out.append('<w:r>' + rpr + '<w:t xml:space="preserve">' + piece + '</w:t></w:r>')
        else:
            key = 'INLEQ:' + piece
            out.append(MAP[key])
            n_inline += 1
    return ''.join(out)

xml = re.sub(
    r'<w:r>(<w:rPr>.*?</w:rPr>)?<w:t[^>]*>(.*?)</w:t></w:r>',
    repl_run, xml, flags=re.S)

remaining = len(re.findall(r'@@(DISPLAYEQ|INLEQ|EQ7ROW):[a-zA-Z0-9_]+@@', xml))

print(f'DISPLAYEQ replaced: {n_display}')
print(f'EQ7ROW replaced:    {n_eq7}')
print(f'INLEQ replaced:     {n_inline}')
print(f'Markers remaining:  {remaining}')

parts['word/document.xml'] = xml.encode('utf-8')

with zipfile.ZipFile(DST, 'w', zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.writestr(n, parts[n])

print(f'Written: {DST}')

"""
OMML (Office Math Markup Language) equation builder.

Every XML pattern here (m:sSub, m:sSup, m:sSubSup, m:acc, m:f, m:d, the m:sty="p"
style override for upright operators/punctuation) was extracted directly from
Paper 8's manuscript - a document already confirmed to open correctly in Word,
not invented from the OMML spec alone. This gives real, working templates rather
than a best guess at the schema.
"""
import re

def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

def r(text, upright=False, double_struck=False):
    """A single math run. upright=True suppresses the default italic (for
    operators, punctuation, multi-letter function names like 'sd', 'ln')."""
    if not text:
        return ''
    props = ''
    if upright or double_struck:
        props = '<m:rPr>'
        if upright:
            props += '<m:nor/><m:sty m:val="p"/>'
        if double_struck:
            props += '<m:scr m:val="double-struck"/>'
        props += '</m:rPr>'
    return f'<m:r>{props}<m:t>{esc(text)}</m:t></m:r>'

def runs(text, upright=False):
    """Split on operators/punctuation that must render upright even inside an
    otherwise-italic run of variable names, emitting one <m:r> per segment."""
    if upright:
        return r(text, upright=True)
    out = []
    for seg in re.split(r'([=+\-±×·,;()<>|])', text):
        if seg == '':
            continue
        if re.fullmatch(r'[=+\-±×·,;()<>|]', seg):
            out.append(r(seg, upright=True))
        else:
            out.append(r(seg))
    return ''.join(out)

def sub(base_xml, sub_xml):
    return f'<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>'

def sup(base_xml, sup_xml):
    return f'<m:sSup><m:e>{base_xml}</m:e><m:sup>{sup_xml}</m:sup></m:sSup>'

def subsup(base_xml, sub_xml, sup_xml):
    return f'<m:sSubSup><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup></m:sSubSup>'

ACCENTS = {'tilde': '\u0303', 'hat': '\u0302', 'bar': '\u0304'}

def acc(base_xml, kind):
    return f'<m:acc><m:accPr><m:chr m:val="{ACCENTS[kind]}"/></m:accPr><m:e>{base_xml}</m:e></m:acc>'

def frac(num_xml, den_xml):
    return f'<m:f><m:fPr><m:type m:val="bar"/></m:fPr><m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>'

def delim(inner_xml, open_ch='(', close_ch=')'):
    return (f'<m:d><m:dPr><m:begChr m:val="{open_ch}"/><m:endChr m:val="{close_ch}"/>'
            f'<m:sepChr m:val=""/><m:grow/></m:dPr><m:e>{inner_xml}</m:e></m:d>')

def nary_int(lower_xml, upper_xml, integrand_xml):
    """Definite integral with limits."""
    return (f'<m:nary><m:naryPr><m:chr m:val="\u222b"/><m:limLoc m:val="subSup"/>'
            f'<m:subHide m:val="0"/><m:supHide m:val="0"/></m:naryPr>'
            f'<m:sub>{lower_xml}</m:sub><m:sup>{upper_xml}</m:sup><m:e>{integrand_xml}</m:e></m:nary>')

def it(base_char, subscript=None, superscript=None, accent=None):
    """Convenience: an italic base letter with any combination of accent,
    subscript, and superscript - the single most common pattern in this paper
    (T_{i,t}, g-tilde_{i,t}, T-hat_{i,t}^{FE}, etc.)."""
    x = r(base_char)
    if accent:
        x = acc(x, accent)
    if subscript is not None and superscript is not None:
        return subsup(x, subscript, superscript)
    if subscript is not None:
        return sub(x, subscript)
    if superscript is not None:
        return sup(x, superscript)
    return x

def wrap_para(inner_xml):
    """A standalone, centered display-equation paragraph."""
    return (f'<m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
            f'<m:oMath>{inner_xml}</m:oMath></m:oMathPara>')

def wrap_inline(inner_xml):
    """Inline math within a run of ordinary prose."""
    return f'<m:oMath>{inner_xml}</m:oMath>'


if __name__ == '__main__':
    # Smoke test: build equation 2, T* = -beta_1 / (2 beta_2), and print it.
    beta1 = it('\u03b2', subscript=r('1'))
    beta2 = it('\u03b2', subscript=r('2'))
    tstar = r('T') + sup('', r('\u2217'))  # placeholder; real T* built in equations.py
    rhs = runs('=') + runs('\u2212') + frac(beta1, runs('2') + beta2)
    print(wrap_para(rhs))

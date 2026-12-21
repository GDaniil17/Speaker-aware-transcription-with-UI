"""Small, offline document exports. Only invoked on an explicit download."""

import re
from io import BytesIO
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile


def paragraphs(rows, speakers):
    previous = None
    for row in rows:
        if speakers and previous != row.speaker:
            yield True, row.speaker
            previous = row.speaker
        yield False, row.text


def markdown(rows, speakers=True):
    lines = []
    for heading, text in paragraphs(rows, speakers):
        plain = re.sub(r"([\\`*_{}\[\]()#+!<>|~-])", r"\\\1", text)
        plain = re.sub(r"^(\s*\d+)\.", r"\1\\.", plain, flags=re.MULTILINE)
        lines.append(("### " if heading else "") + plain)
    return "\n\n".join(lines) + "\n"


def docx(rows, speakers=True):
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as z:
        z.writestr(
            "[Content_Types].xml",
            """
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Override PartName="/word/document.xml"
 ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>""",
        )
        z.writestr(
            "_rels/.rels",
            """
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="word/document.xml"
 Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"/>
</Relationships>""",
        )
        body = []
        for heading, text in paragraphs(rows, speakers):
            style = '<w:b/><w:color w:val="3155A4"/>' if heading else ""
            clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", text)
            value = '</w:t><w:br/><w:t xml:space="preserve">'.join(
                escape(line) for line in clean.splitlines()
            )
            body.append(
                f'<w:p><w:r><w:rPr>{style}<w:sz w:val="23"/></w:rPr>'
                f'<w:t xml:space="preserve">{value}</w:t></w:r></w:p>'
            )
        z.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>" + "".join(body) + "</w:body></w:document>",
        )
    return output.getvalue()


DOCUMENTS = {"md": markdown, "docx": docx}

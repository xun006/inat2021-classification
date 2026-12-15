"""Read-only OOXML design inspection (development helper)."""
import sys
import zipfile
import xml.etree.ElementTree as ET

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    with zipfile.ZipFile(sys.argv[1]) as z:
        root = ET.fromstring(z.read('word/document.xml'))
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
        'm':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    for p in root.findall('.//w:body//w:p',ns):
        text=''.join(p.itertext())
        if text.strip(): print(text)

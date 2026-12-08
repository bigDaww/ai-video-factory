"""Scan publishable paths and source for common accidental disclosures. No values are printed."""
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FORBIDDEN_PARTS={'data','node_modules','upstream','weights','models','__pycache__','.pytest_cache','.cache','.git','monk'}
FORBIDDEN_SUFFIXES={'.db','.sqlite','.sqlite3','.log','.safetensors','.ckpt','.pth','.pt','.whl','.zip','.mp4','.mov','.wav','.mp3','.pem','.key','.pyc'}
PATTERNS={
    'provider credential':re.compile(r'\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}|as-[A-Za-z0-9]{20,}|ak-[A-Za-z0-9]{20,})\b'),
    'private key':re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'signed download URL':re.compile(r'(?i)(?:[?&]X-Amz-Signature=|[?&]Signature=)[A-Za-z0-9%~_-]{16,}'),
    'production absolute path':re.compile(r'(?i)[CD]:[/\\](?:Users[/\\]Owner|auto video gen|BIOGRAPHY|faceless)'),
}
def issues(path,text=None):
    rel=Path(path); found=[]
    if any(x in FORBIDDEN_PARTS or x.startswith('.venv') for x in rel.parts):found.append('runtime or downloaded directory')
    if rel.suffix.lower() in FORBIDDEN_SUFFIXES:found.append('private/generated/binary payload')
    if rel.name.startswith('.env') and rel.name!='.env.example':found.append('local environment file')
    if text is not None:
        for label,pattern in PATTERNS.items():
            if pattern.search(text):found.append(label)
        if rel.name=='.env.example':
            for line in text.splitlines():
                if re.match(r'^[A-Za-z_][A-Za-z0-9_]*\s*=\s*\S',line):
                    found.append('nonempty example setting');break
    return found
def candidates():
    if (ROOT/'.git').exists():
        result=subprocess.run(['git','ls-files','-z'],cwd=ROOT,capture_output=True,check=True)
        return [Path(p) for p in result.stdout.decode().split('\0') if p]
    return [p.relative_to(ROOT) for p in ROOT.rglob('*') if p.is_file()
            and not any(x in FORBIDDEN_PARTS or x.startswith('.venv') for x in p.relative_to(ROOT).parts)]
def main():
    failures=[];paths=candidates()
    if not paths:raise SystemExit('No publishable files found. Stage the intended source before scanning.')
    for rel in paths:
        path=ROOT/rel
        if not path.is_file():failures.append({'file':rel.as_posix(),'issues':['missing staged file']});continue
        if path.stat().st_size>5*1024*1024:failures.append({'file':rel.as_posix(),'issues':['file exceeds 5 MiB portfolio limit']})
        text=None
        if path.suffix.lower() not in {'.jpg','.jpeg','.png','.gif'}:
            try:text=path.read_text(encoding='utf-8-sig')
            except UnicodeDecodeError:failures.append({'file':rel.as_posix(),'issues':['unexpected binary file']})
        found=issues(rel,text)
        if found:failures.append({'file':rel.as_posix(),'issues':found})
    print(json.dumps({'files_checked':len(paths),'findings':failures},indent=2))
    return 1 if failures else 0
if __name__=='__main__':sys.exit(main())

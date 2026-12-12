import pathlib
p = pathlib.Path("src/processing/incremental.py")
lines = p.read_text(encoding="utf-8-sig").splitlines()
a = next(i for i, l in enumerate(lines) if l.strip() == "if n == 3:")
b = next(i for i in range(a + 1, len(lines)) if lines[i].strip() == "try:")
lines[a:b] = [
    "        if n == 3:",
    "            src = re.sub(r'WORKING = Path\\(\".*?\"\\)', lambda m: f'WORKING = Path(r\"{work_root}\")', src)",
    "            src = src.replace(\"from IPython.display import display, Markdown\",",
    "                              \"from IPython.display import Markdown\\ndef display(*a, **k): pass\")",
]
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("OK : lignes", a + 1, "a", b, "remplacees")

"""Compile the exact source archive. Intermediate files remain under work/."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
WORK = HERE.parent/"work"
NAMES = ("main", "numbers", "opening", "games", "translation", "training",
         "es", "evaluation", "results", "matched", "contrasts", "horizon",
         "length", "reproduction", "references")


def prepare():
    members = {name+".tex": (HERE/(name+".tex")).read_text() for name in NAMES}
    prose = "\n".join(s for name, s in members.items() if name != "numbers.tex")
    values = set(re.findall(r"\\rv\{([^}]+)\}", prose))
    defined = set(re.findall(r"\\csname cp([^\\]+)\\endcsname", members["numbers.tex"]))
    if values-defined:
        raise ValueError("Unknown data keys "+str(values-defined))
    refs = set(re.findall(r"\\bibitem\{(\w+)\}", prose))
    cited = set(re.findall(r"\\cite(?:\[[^\]]*\])?\{(\w+)\}", prose))
    if refs != cited:
        raise ValueError(f"Reference mismatch {refs ^ cited}")
    if any(re.search(r"/Users/|[A-Za-z]:\\\\|TODO|placeholder|\x00", x) for x in members.values()):
        raise ValueError("Unexpected source material")
    return members


def compile_source(archive, target, engine):
    target.mkdir(exist_ok=False)
    with ZipFile(archive) as z:
        wanted = {s+".tex" for s in NAMES}
        if set(z.namelist()) != wanted or len(z.namelist()) != len(wanted):
            raise ValueError("Archive member list changed")
        z.extractall(target)
    if engine == "pdflatex":
        cmd = [engine, "-halt-on-error", "-interaction=nonstopmode", "-no-shell-escape", "main.tex"]
        passes = 3
    else:
        cmd = [engine, "--only-cached", "--untrusted", "--keep-logs", "main.tex"]
        passes = 1
    print("Building", engine, "in", target.relative_to(HERE.parent), flush=True)
    for i in range(passes):
        with (target/f"run-{i}.txt").open("w") as output:
            subprocess.run(cmd, cwd=target, stdout=output, stderr=subprocess.STDOUT, check=True)
    log = (target/"main.log").read_text(errors="replace")
    warnings = [line for line in log.splitlines() if re.search(
        r"Overfull|undefined (?:references|citations)|Citation .* undefined|multiply defined|LaTeX Error|Missing character|Label\(s\) may have changed", line)]
    if warnings:
        raise ValueError("\n".join(warnings))
    return target/"main.pdf"


def bundle(both=False):
    WORK.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="paper-", dir=WORK))
    members = prepare()
    archive = folder/"source.zip"
    with ZipFile(archive, "w") as z:
        for name, source in members.items():
            file = ZipInfo(name)
            file.external_attr = 0o100644 << 16
            z.writestr(file, source.encode("utf-8"), compress_type=ZIP_DEFLATED)
    if both:
        compile_source(archive, folder/"crosscheck", "tectonic")
    pdf = compile_source(archive, folder/"release", "pdflatex")
    shutil.copyfile(pdf, HERE/"paper.pdf")
    shutil.copyfile(archive, HERE/"source.zip")
    print("Compiled archived sources", len(members), "members", pdf.stat().st_size, "PDF bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--both", action="store_true", help="Also check with a cached Tectonic bundle")
    bundle(parser.parse_args().both)

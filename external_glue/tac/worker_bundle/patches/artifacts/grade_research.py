"""Narrow command adapter for the pinned paper grader's three Poppler invocations."""
from pathlib import Path
import re
HERE=Path(__file__).resolve().parent

def paper_process(popen,workspace,*args,**kwargs):
    argv=args[0] if args else kwargs.get("args")
    if not isinstance(argv,(list,tuple)) or not argv or kwargs.get("shell"):
        return None
    if argv==["pdftoppm","-v"]:
        pass
    elif argv[0]=="pdfinfo" and len(argv)==2:
        path=Path(argv[1])
        if path.parent!=workspace or path.is_symlink() or not re.fullmatch(r"(?:figure|table)[0-9]+\.pdf",path.name): return None
    elif len(argv)==8 and argv[:3]==["pdftoppm","-r","200"] and argv[4:7]==["-f","1","-l"] and str(argv[7]).isdigit():
        path=Path(argv[3])
        if path.parent!=workspace or path.is_symlink() or not re.fullmatch(r"(?:figure|table)[0-9]+\.pdf",path.name): return None
    else: return None
    root=HERE/"paper-deps/poppler/usr"
    env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","LD_LIBRARY_PATH":str(root/"lib/x86_64-linux-gnu")}
    kwargs["env"]=env
    return popen([str(root/"bin"/argv[0]),*argv[1:]],*args[1:],**kwargs)


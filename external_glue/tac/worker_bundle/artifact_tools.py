"""Bounded DOCX and chart operations for the local TAC workspace."""
import json
import os
from pathlib import Path
import subprocess

from file_tools import FileTools, FILENAME, _tool

ROOT=Path(__file__).resolve().parent
PYTHON="/root/.local/bin/python3.12"
UPSTREAM="/tmp/tac-smoke.cLUdTb/chroot/bundle/rootfs/usr/local/lib/python3.12/site-packages"
EXTRA=ROOT.parent/"deepseek-v4-flash-npc-judge-validation"/".judge-extra"
JUDGE_PATH=f"{UPSTREAM}:{EXTRA}:{ROOT / '.eval-deps'}:{ROOT / '.pdf-eval-deps'}"
TEXT={"type":"string"}
STRINGS={"type":"array","items":TEXT}
NUMBERS={"type":"array","items":{"type":"number"}}


class ArtifactTools:
    def __init__(self,workspace,features):
        self.files=FileTools(workspace,None)
        self.specifications=[]
        if "word" in features:
            self.specifications.extend([
                _tool("write_docx","Write a Word document with the supplied paragraphs in order.",
                      {"filename":FILENAME,"paragraphs":STRINGS},["filename","paragraphs"]),
                _tool("read_docx","Read paragraphs from an existing Word document.",
                      {"filename":FILENAME},["filename"]),
            ])
        if "charts" in features:
            self.specifications.append(
                _tool("write_chart","Render a titled pie, bar, or line chart from data you supply and save a PNG.",
                      {"filename":FILENAME,"chart_type":{"type":"string","enum":["pie","bar","line"]},
                       "title":TEXT,"labels":STRINGS,"values":NUMBERS,"x_label":TEXT,"y_label":TEXT},
                      ["filename","chart_type","title","labels","values"]))
    def invoke(self,name,args):
        return getattr(self,name)(**args)

    def call(self,op,path,params):
        env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","PYTHONPATH":JUDGE_PATH,
             "MPLCONFIGDIR":str(path.parent/".matplotlib"),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
        resp=subprocess.run([PYTHON,"-B",str(ROOT/"render_artifact.py"),op,str(path)],
                            input=json.dumps(params,allow_nan=False),text=True,capture_output=True,
                            env=env,cwd=path.parent,timeout=65)
        if resp.returncode:
            raise RuntimeError(f"Local artifact tool failed ({resp.returncode}): {resp.stderr[-300:]}")
        return json.loads(resp.stdout)

    def write_docx(self,filename,paragraphs):
        path=self.files._path(filename,".docx")
        if not 1<=len(paragraphs)<=200 or any(not isinstance(x,str) or len(x)>6000 for x in paragraphs):
            raise ValueError("Supply 1–200 text paragraphs of at most 6000 characters each.")
        return self.call("write_docx",path,{"paragraphs":paragraphs})

    def read_docx(self,filename):
        return self.call("read_docx",self.files._readable(filename,".docx"),{})

    def write_chart(self,filename,chart_type,title,labels,values,x_label="",y_label=""):
        path=self.files._path(filename,".png")
        if len(labels)!=len(values) or not 2<=len(labels)<=40 or len(title)>250:
            raise ValueError("Supply the same number of labels and values, between two and 40.")
        if any(not isinstance(label,str) or len(label)>100 for label in labels):
            raise ValueError("Limit chart label length to 100 characters.")
        return self.call("write_chart",path,dict(chart_type=chart_type,title=title,labels=labels,
                                                  values=values,x_label=x_label,y_label=y_label))
